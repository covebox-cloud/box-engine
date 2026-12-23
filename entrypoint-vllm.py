#!/usr/bin/env python3
"""
Covebox vLLM Engine entrypoint.
Wraps `vllm serve` for safetensors repositories (BF16, FP8, AWQ, GPTQ, NVFP4) with:
1. Optional pre-warmed model cache (/workspace/models)
2. 16-connection parallel safetensors downloads via aria2c
3. Live /boot-status JSON telemetry on port 8080 until vLLM takes over
4. Dynamic GPU tensor-parallelism, VRAM-aware headroom tuning, and config.json clamping
5. Autonomous COVEBOX_DURATION_SECONDS / COVEBOX_MAX_BOOT_SECONDS & crash self-termination
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BOOT_STATE = {
    "phase": "resolving",
    "percent": 0,
    "downloadedBytes": 0,
    "totalBytes": 0,
    "speedMBps": 0.0,
}
STATE_LOCK = threading.Lock()


def update_state(**kwargs):
    with STATE_LOCK:
        BOOT_STATE.update(kwargs)


class BootStatusHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/boot-status":
            with STATE_LOCK:
                payload = json.dumps(BOOT_STATE).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        payload = json.dumps(
            {
                "error": {
                    "message": "Loading model",
                    "type": "unavailable_error",
                    "code": 503,
                }
            }
        ).encode("utf-8")
        self.send_response(503)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def parse_args(argv):
    repo = None
    alias = None
    api_key = None
    port = 8080
    ctx_tokens = 32768
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--repo", "-hf", "--model") and i + 1 < len(argv):
            repo = argv[i + 1]
            i += 2
            continue
        if arg in ("--alias", "--served-model-name") and i + 1 < len(argv):
            alias = argv[i + 1]
            i += 2
            continue
        if arg == "--api-key" and i + 1 < len(argv):
            api_key = argv[i + 1]
            i += 2
            continue
        if arg in ("--port", "-p") and i + 1 < len(argv):
            try:
                port = int(argv[i + 1])
            except ValueError:
                pass
            i += 2
            continue
        if arg in ("-c", "--max-model-len") and i + 1 < len(argv):
            try:
                ctx_tokens = int(argv[i + 1])
            except ValueError:
                pass
            i += 2
            continue
        i += 1
    return repo, alias, api_key, port, ctx_tokens


def detect_gpu_inventory() -> tuple[int, float]:
    """Returns (gpu_count, total_vram_gb)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).decode("utf-8")
        mibs = []
        for line in out.splitlines():
            s = line.strip()
            if s:
                try:
                    mibs.append(float(s))
                except ValueError:
                    pass
        if mibs:
            return len(mibs), sum(mibs) / 1024.0
    except Exception:
        pass
    return 1, 0.0


def should_download_file(rfilename: str, has_safetensors: bool) -> bool:
    lower = rfilename.lower()
    if lower.startswith(".") or "/." in lower:
        return False
    if lower.startswith("original/") or lower.startswith("onnx/") or lower.startswith("flax/"):
        return False
    if lower.endswith(".gguf") or lower.endswith(".onnx") or lower.endswith(".msgpack") or lower.endswith(".h5"):
        return False
    if lower.endswith(".md") or lower.endswith(".png") or lower.endswith(".jpg") or lower.endswith(".jpeg") or lower.endswith(".webp"):
        return False
    if has_safetensors and (lower.endswith(".bin") or lower.endswith(".pt") or lower.endswith(".pth")):
        return False
    allowed_exts = (
        ".safetensors",
        ".json",
        ".py",
        ".txt",
        ".model",
        ".tiktoken",
        ".jinja",
        ".vocab",
        ".merges",
        ".spm",
    )
    return lower.endswith(allowed_exts)


def fetch_hf_repo_files(repo: str, hf_token: str | None):
    url = f"https://huggingface.co/api/models/{repo}?blobs=true"
    headers = {"User-Agent": "covebox-vllm-engine/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    siblings = data.get("siblings") or []
    has_safetensors = any((s.get("rfilename") or "").lower().endswith(".safetensors") for s in siblings)
    files = []
    for item in siblings:
        name = item.get("rfilename") or ""
        if not should_download_file(name, has_safetensors):
            continue
        size = int(item.get("size") or (item.get("lfs") or {}).get("size") or 0)
        files.append({"rfilename": name, "size": size})
    files.sort(key=lambda f: (1 if f["rfilename"].lower().endswith(".safetensors") else 0, f["rfilename"]))
    return files


def check_cached_repo(base_dir: str, repo_slug: str, files) -> str | None:
    root = os.path.join(base_dir, repo_slug)
    if not os.path.isdir(root):
        return None
    for item in files:
        local_path = os.path.join(root, item["rfilename"])
        if not os.path.isfile(local_path):
            return None
        expected = item["size"]
        if expected > 0 and os.path.getsize(local_path) != expected:
            return None
    return root


def download_repo_with_aria2(repo: str, files, target_root: str, hf_token: str | None) -> str:
    total_bytes = sum(max(0, item["size"]) for item in files)
    update_state(phase="downloading", percent=0, downloadedBytes=0, totalBytes=total_bytes, speedMBps=0.0)

    os.makedirs(target_root, exist_ok=True)
    local_paths = []
    for item in files:
        dest_path = os.path.join(target_root, item["rfilename"])
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        local_paths.append(dest_path)

    stop_watch = threading.Event()

    def watch_progress():
        prev_bytes = 0
        prev_time = time.monotonic()
        while not stop_watch.is_set():
            current_bytes = 0
            for p in local_paths:
                try:
                    st = os.stat(p)
                    allocated = getattr(st, "st_blocks", 0) * 512
                    actual = min(st.st_size, allocated) if allocated > 0 else st.st_size
                    current_bytes += actual
                except OSError:
                    pass
            now = time.monotonic()
            dt = max(0.1, now - prev_time)
            delta = max(0, current_bytes - prev_bytes)
            speed_mbps = round((delta / (1024 * 1024)) / dt, 1)
            pct = int(min(99, (current_bytes * 100) // total_bytes)) if total_bytes > 0 else 0
            update_state(
                phase="downloading",
                percent=pct,
                downloadedBytes=current_bytes,
                totalBytes=total_bytes,
                speedMBps=speed_mbps,
            )
            prev_bytes = current_bytes
            prev_time = now
            stop_watch.wait(0.5)

    watcher = threading.Thread(target=watch_progress, daemon=True)
    watcher.start()

    try:
        input_lines = []
        pending_count = 0
        for item, dest_path in zip(files, local_paths):
            if item["size"] > 0 and os.path.isfile(dest_path) and os.path.getsize(dest_path) == item["size"]:
                continue
            encoded_file = urllib.parse.quote(item["rfilename"], safe="/")
            url = f"https://huggingface.co/{repo}/resolve/main/{encoded_file}"
            input_lines.append(url)
            input_lines.append(f"  dir={os.path.dirname(dest_path)}")
            input_lines.append(f"  out={os.path.basename(dest_path)}")
            if hf_token:
                input_lines.append(f"  header=Authorization: Bearer {hf_token}")
            pending_count += 1

        if pending_count > 0:
            list_path = os.path.join(target_root, ".covebox-aria2-list.txt")
            with open(list_path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(input_lines) + "\n")

            cmd = [
                "aria2c",
                "--input-file",
                list_path,
                "--max-concurrent-downloads=4",
                "--max-connection-per-server=16",
                "--split=16",
                "--min-split-size=4M",
                "--file-allocation=none",
                "--continue=true",
                "--auto-file-renaming=false",
                "--allow-overwrite=true",
                "--max-tries=6",
                "--retry-wait=2",
                "--connect-timeout=15",
                "--timeout=30",
                "--console-log-level=warn",
                "--summary-interval=0",
            ]
            print(
                f"[covebox-vllm] Downloading {pending_count} files ({total_bytes / 1e9:.2f} GB) with parallel aria2c...",
                flush=True,
            )
            proc = subprocess.run(cmd)
            try:
                os.remove(list_path)
            except OSError:
                pass
            if proc.returncode != 0:
                raise RuntimeError(f"aria2c exited with code {proc.returncode}")
    finally:
        stop_watch.set()
        watcher.join(timeout=2)

    update_state(
        phase="starting_engine",
        percent=100,
        downloadedBytes=total_bytes,
        totalBytes=total_bytes,
        speedMBps=0.0,
    )
    return target_root


def inspect_local_config(model_dir: str) -> dict:
    cfg_path = os.path.join(model_dir, "config.json")
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def resolve_max_model_len(cfg: dict, requested_ctx: int, headroom_gb: float) -> int:
    candidates = []
    for obj in (
        cfg,
        cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {},
        cfg.get("llm_config") if isinstance(cfg.get("llm_config"), dict) else {},
    ):
        for key in ("max_position_embeddings", "model_max_length", "seq_length", "n_positions"):
            val = obj.get(key)
            if isinstance(val, int) and val >= 1024:
                candidates.append(val)

    target = min(requested_ctx, min(candidates)) if candidates else requested_ctx

    # When weights occupy most of VRAM, cap context cleanly so KV + Mamba states fit
    if headroom_gb > 0:
        if headroom_gb < 18:
            target = min(target, 24576)
        elif headroom_gb < 28:
            target = min(target, 32768)
        elif headroom_gb < 42:
            target = min(target, 65536)

    return max(4096, target)


def build_vllm_command(
    vllm_bin: str,
    model_target: str,
    port: int,
    gpu_count: int,
    total_vram_gb: float,
    weight_gb: float,
    cfg: dict,
    requested_ctx: int,
    alias: str | None,
    api_key: str | None,
    safe_fallback: bool = False,
) -> list[str]:
    headroom_gb = max(0.0, total_vram_gb - weight_gb) if total_vram_gb > 0 and weight_gb > 0 else 48.0
    tight_vram = safe_fallback or headroom_gb < 28.0
    max_len = (
        min(16384, resolve_max_model_len(cfg, requested_ctx, headroom_gb))
        if safe_fallback
        else resolve_max_model_len(cfg, requested_ctx, headroom_gb)
    )
    max_seqs = 2 if safe_fallback else (4 if tight_vram else 16)
    gpu_util = "0.94" if tight_vram else "0.92"

    cmd = [
        vllm_bin,
        "serve",
        model_target,
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(gpu_count),
        "--gpu-memory-utilization",
        gpu_util,
        "--max-model-len",
        str(max_len),
        "--max-num-seqs",
        str(max_seqs),
        "--max-num-batched-tokens",
        "8192",
        "--trust-remote-code",
    ]

    if alias:
        cmd.extend(["--served-model-name", alias])
    if api_key:
        cmd.extend(["--api-key", api_key])

    # Tight VRAM: skip multi-GB CUDA graph capture peak and cut startup time
    if tight_vram:
        cmd.append("--enforce-eager")

    # Respect calibrated FP8 KV cache when present in config.json (cuts KV VRAM in half)
    quant_cfg = cfg.get("quantization_config")
    if isinstance(quant_cfg, dict):
        kv_scheme = quant_cfg.get("kv_cache_scheme")
        if isinstance(kv_scheme, dict) and kv_scheme.get("num_bits") == 8:
            cmd.extend(["--kv-cache-dtype", "fp8"])

    # Hybrid Mamba / Nemotron / VL models: trim SSM cache + multimodal dummy video buffers
    model_type = str(cfg.get("model_type") or "").lower()
    archs = " ".join(str(a).lower() for a in (cfg.get("architectures") or []))
    is_mamba = "nemotron" in model_type or "mamba" in model_type or "nemotron" in archs
    is_vl = (
        "vl" in model_type
        or "omni" in model_type
        or "vision" in model_type
        or "vl" in archs
        or "omni" in archs
        or isinstance(cfg.get("vision_config"), dict)
    )

    if is_mamba:
        cmd.extend(["--mamba-ssm-cache-dtype", "float16"])

    if is_vl and tight_vram:
        # Prevent vLLM multimodal profiler from allocating 10+ GB of dummy video frames
        cmd.extend(["--limit-mm-per-prompt", '{"image": 2, "video": 0}'])

    return cmd


def _parse_positive_int(raw: str | None) -> int | None:
    if not raw:
        return None
    try:
        val = int(raw.strip())
        return val if val > 0 else None
    except ValueError:
        return None


def _is_local_health_ok(port: int) -> bool:
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/health")
        with urllib.request.urlopen(req, timeout=2) as resp:
            return resp.status == 200
    except Exception:
        return False


def self_terminate_pod(reason: str):
    pod_id = (os.environ.get("RUNPOD_POD_ID") or "").strip()
    api_key = (os.environ.get("RUNPOD_API_KEY") or "").strip()
    print(f"[covebox-vllm] Triggering self-termination ({reason}) for pod {pod_id or 'unknown'}", flush=True)

    if pod_id and api_key:
        try:
            body = json.dumps(
                {
                    "query": "mutation Terminate($input: PodTerminateInput!) { podTerminate(input: $input) }",
                    "variables": {"input": {"podId": pod_id}},
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.runpod.io/graphql",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                print(f"[covebox-vllm] podTerminate response: {resp.status}", flush=True)
        except Exception as exc:
            print(f"[covebox-vllm] GraphQL podTerminate error: {exc}", flush=True)

    if pod_id and shutil.which("runpodctl"):
        try:
            subprocess.run(["runpodctl", "remove", "pod", pod_id], timeout=15)
        except Exception as exc:
            print(f"[covebox-vllm] runpodctl remove error: {exc}", flush=True)


def run_self_terminate_watchdog(
    get_proc,
    port: int,
    duration_sec: int | None,
    max_boot_sec: int,
    ever_ready_event: threading.Event,
    stop_event: threading.Event,
):
    boot_start = time.monotonic()
    ready_at: float | None = None

    while not stop_event.is_set():
        now = time.monotonic()
        if ready_at is None:
            if _is_local_health_ok(port):
                ready_at = now
                ever_ready_event.set()
                print(
                    f"[covebox-vllm] Model online; failsafe timer armed ({duration_sec or 'auto-renew'}s).",
                    flush=True,
                )
            elif now - boot_start >= max_boot_sec:
                print(
                    f"[covebox-vllm] Boot exceeded {max_boot_sec}s without becoming healthy; self-terminating.",
                    flush=True,
                )
                proc = get_proc()
                if proc is not None:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                self_terminate_pod("boot_timeout")
                return
        elif duration_sec is not None:
            if now - ready_at >= duration_sec + 90:
                print(
                    f"[covebox-vllm] Pass duration ({duration_sec}s) elapsed; self-terminating pod.",
                    flush=True,
                )
                proc = get_proc()
                if proc is not None:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                self_terminate_pod("duration_expired")
                return

        stop_event.wait(5)


def main():
    argv = sys.argv[1:]
    repo, alias, api_key, port, ctx_tokens = parse_args(argv)

    if not repo:
        print("[covebox-vllm] Missing --repo argument; self-terminating.", flush=True)
        self_terminate_pod("missing_repo")
        sys.exit(2)

    repo = repo.split(":", 1)[0]
    hf_token = (os.environ.get("HF_TOKEN") or "").strip() or None
    repo_slug = repo.replace("/", "__")

    server = ThreadingHTTPServer(("0.0.0.0", port), BootStatusHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    model_target = repo
    cfg = {}
    weight_gb = 0.0
    try:
        files = fetch_hf_repo_files(repo, hf_token)
        weight_gb = sum(
            max(0, item["size"])
            for item in files
            if item["rfilename"].lower().endswith(".safetensors")
        ) / 1e9
        if files:
            cached = check_cached_repo("/workspace/models", repo_slug, files)
            if cached:
                print(f"[covebox-vllm] Cache hit on /workspace/models for {repo}", flush=True)
                model_target = cached
            else:
                hf_root = os.environ.get("HF_HOME", "/workspace/hf")
                existing = check_cached_repo(hf_root, repo_slug, files)
                if existing:
                    print(f"[covebox-vllm] Cache hit on local disk for {repo}", flush=True)
                    model_target = existing
                else:
                    t0 = time.monotonic()
                    target_dir = os.path.join(hf_root, repo_slug)
                    model_target = download_repo_with_aria2(repo, files, target_dir, hf_token)
                    elapsed = time.monotonic() - t0
                    total_gb = sum(item["size"] for item in files) / 1e9
                    print(
                        f"[covebox-vllm] Downloaded {total_gb:.2f} GB in {elapsed:.1f}s "
                        f"({(total_gb * 1000 / max(elapsed, 0.1)):.0f} MB/s)",
                        flush=True,
                    )
            cfg = inspect_local_config(model_target)
    except Exception as exc:
        print(f"[covebox-vllm] Parallel download fallback to vLLM HF pull: {exc}", flush=True)
        model_target = repo
    finally:
        server.shutdown()
        server.server_close()

    gpu_count, total_vram_gb = detect_gpu_inventory()
    vllm_bin = shutil.which("vllm") or "vllm"

    duration_sec = _parse_positive_int(os.environ.get("COVEBOX_DURATION_SECONDS"))
    max_boot_sec = _parse_positive_int(os.environ.get("COVEBOX_MAX_BOOT_SECONDS")) or 1500

    current_proc = {"proc": None}
    ever_ready = threading.Event()
    stop_watchdog = threading.Event()

    def forward_sig(signum, _frame):
        p = current_proc["proc"]
        if p is not None:
            try:
                p.terminate()
            except Exception:
                pass

    signal.signal(signal.SIGTERM, forward_sig)
    signal.signal(signal.SIGINT, forward_sig)

    watchdog = threading.Thread(
        target=run_self_terminate_watchdog,
        args=(lambda: current_proc["proc"], port, duration_sec, max_boot_sec, ever_ready, stop_watchdog),
        daemon=True,
    )
    watchdog.start()

    exit_code = 1
    for attempt in (0, 1):
        safe_fallback = attempt == 1
        cmd = build_vllm_command(
            vllm_bin=vllm_bin,
            model_target=model_target,
            port=port,
            gpu_count=gpu_count,
            total_vram_gb=total_vram_gb,
            weight_gb=weight_gb,
            cfg=cfg,
            requested_ctx=ctx_tokens,
            alias=alias,
            api_key=api_key,
            safe_fallback=safe_fallback,
        )
        print(
            f"[covebox-vllm] Launching vLLM attempt {attempt + 1} "
            f"(gpus={gpu_count}, vram={total_vram_gb:.1f}GB, weights={weight_gb:.1f}GB, fallback={safe_fallback}): "
            + " ".join(c for c in cmd if c != api_key),
            flush=True,
        )
        proc = subprocess.Popen(cmd)
        current_proc["proc"] = proc
        exit_code = proc.wait()

        if exit_code == 0 or ever_ready.is_set():
            break
        if attempt == 0:
            print(
                f"[covebox-vllm] Attempt 1 exited with code {exit_code} before becoming healthy; "
                "retrying with reduced memory profile...",
                flush=True,
            )

    stop_watchdog.set()

    if exit_code != 0:
        print(
            f"[covebox-vllm] vLLM exited unexpectedly ({exit_code}); self-terminating pod to stop billing.",
            flush=True,
        )
        self_terminate_pod("vllm_exit")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
