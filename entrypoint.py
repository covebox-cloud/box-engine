#!/usr/bin/env python3
"""
Covebox Box Engine entrypoint.
Wraps llama-server with:
1. Optional read-only pre-warmed model cache (/workspace/models)
2. 16-connection parallel GGUF downloads via aria2c (5-15x faster than single-stream curl)
3. Live /boot-status JSON telemetry on the serving port until llama-server takes over
"""

import json
import os
import re
import shutil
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


def find_llama_server() -> str:
    found = shutil.which("llama-server")
    if found:
        return found
    for candidate in ("/app/llama-server", "/llama-server", "/usr/local/bin/llama-server"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return "llama-server"


def parse_args(argv):
    hf_spec = None
    port = 8080
    passthrough = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("-hf", "--hf-repo") and i + 1 < len(argv):
            hf_spec = argv[i + 1]
            i += 2
            continue
        if arg in ("--port", "-p") and i + 1 < len(argv):
            try:
                port = int(argv[i + 1])
            except ValueError:
                pass
            passthrough.extend([arg, argv[i + 1]])
            i += 2
            continue
        passthrough.append(arg)
        i += 1
    return hf_spec, port, passthrough


def fetch_hf_ggufs(repo: str, hf_token: str | None):
    url = f"https://huggingface.co/api/models/{repo}?blobs=true"
    headers = {"User-Agent": "covebox-engine/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    siblings = data.get("siblings") or []
    files = []
    for item in siblings:
        name = item.get("rfilename") or ""
        lower = name.lower()
        if not lower.endswith(".gguf"):
            continue
        if "mmproj" in lower or "/patch-" in lower or lower.startswith("patch-"):
            continue
        size = int(item.get("size") or (item.get("lfs") or {}).get("size") or 0)
        files.append({"rfilename": name, "size": size})
    return files


def matches_exact_quant(rfilename: str, quant: str) -> bool:
    q = re.escape(quant.upper())
    upper = rfilename.upper()
    # Match quant as a delimited token in filename or directory segment:
    # e.g. -UD-IQ4_NL_XL.gguf, -Q4_K.gguf, -Q6_K-00001-of-00003.gguf, /Q6_K/
    pattern = rf"(?:^|[/._-]){q}(?:\.GGUF|-\d{{5}}-OF-\d{{5}}\.GGUF|/)"
    return re.search(pattern, upper) is not None


def select_gguf_files(files, quant: str | None):
    if not files:
        return []

    matched = []
    if quant:
        matched = [f for f in files if matches_exact_quant(f["rfilename"], quant)]
        if not matched:
            q_upper = quant.upper()
            matched = [f for f in files if q_upper in f["rfilename"].upper()]
    else:
        for pref in ("UD-IQ4_NL_XL", "UD-Q4_K_M", "Q4_K_M", "Q4_K", "IQ4_XS", "Q5_K_M", "Q8_0"):
            matched = [f for f in files if matches_exact_quant(f["rfilename"], pref)]
            if matched:
                break
        if not matched:
            matched = [files[0]]

    if not matched:
        return []

    # Sort deterministically so shard 00001 comes first
    matched.sort(key=lambda f: f["rfilename"])

    # If the first match is part of a split GGUF (e.g. -00001-of-00003.gguf),
    # group only shards belonging to that same split prefix.
    first_name = matched[0]["rfilename"]
    split_match = re.match(r"^(.*)-\d{5}-of-(\d{5})\.gguf$", first_name, re.IGNORECASE)
    if split_match:
        prefix = split_match.group(1).lower()
        shards = [
            f
            for f in files
            if f["rfilename"].lower().startswith(prefix + "-")
            and re.search(r"-\d{5}-of-\d{5}\.gguf$", f["rfilename"], re.IGNORECASE)
        ]
        shards.sort(key=lambda f: f["rfilename"])
        return shards

    return [matched[0]]


def check_cached_files(base_dir: str, repo_slug: str, selected):
    paths = []
    for item in selected:
        local_path = os.path.join(base_dir, repo_slug, item["rfilename"])
        if not os.path.isfile(local_path):
            return None
        expected_size = item["size"]
        if expected_size > 0 and os.path.getsize(local_path) != expected_size:
            return None
        paths.append(local_path)
    return paths


def download_with_aria2(repo: str, selected, target_root: str, hf_token: str | None):
    total_bytes = sum(max(0, item["size"]) for item in selected)
    update_state(phase="downloading", percent=0, downloadedBytes=0, totalBytes=total_bytes, speedMBps=0.0)

    local_paths = []
    for item in selected:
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
                    # aria2c writes chunks sparsely across the file; st_blocks * 512
                    # gives the true physical bytes written so far instead of the
                    # sparse logical file length.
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
        for item, dest_path in zip(selected, local_paths):
            if item["size"] > 0 and os.path.isfile(dest_path) and os.path.getsize(dest_path) == item["size"]:
                continue
            encoded_file = urllib.parse.quote(item["rfilename"], safe="/")
            url = f"https://huggingface.co/{repo}/resolve/main/{encoded_file}"
            cmd = [
                "aria2c",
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
                "-d",
                os.path.dirname(dest_path),
                "-o",
                os.path.basename(dest_path),
            ]
            if hf_token:
                cmd.append(f"--header=Authorization: Bearer {hf_token}")
            cmd.append(url)

            print(f"[covebox-engine] Downloading {item['rfilename']} with 16 parallel streams...", flush=True)
            proc = subprocess.run(cmd)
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
    return local_paths


def main():
    llama_bin = find_llama_server()
    argv = sys.argv[1:]
    hf_spec, port, passthrough = parse_args(argv)

    if not hf_spec:
        os.execv(llama_bin, [llama_bin, *argv])

    repo, quant = (hf_spec.split(":", 1) + [None])[:2]
    hf_token = (os.environ.get("HF_TOKEN") or "").strip() or None
    repo_slug = repo.replace("/", "__")

    server = ThreadingHTTPServer(("0.0.0.0", port), BootStatusHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    local_model_path = None
    try:
        files = fetch_hf_ggufs(repo, hf_token)
        selected = select_gguf_files(files, quant)
        if selected:
            # 1. Check pre-warmed read-only Network Volume cache first (0s download!)
            cached = check_cached_files("/workspace/models", repo_slug, selected)
            if cached:
                print(f"[covebox-engine] Cache hit on /workspace/models for {hf_spec}", flush=True)
                local_model_path = cached[0]
            else:
                # 2. Check pod disk cache (/workspace/cache)
                cache_root = os.path.join(os.environ.get("LLAMA_CACHE", "/workspace/cache"), repo_slug)
                existing = check_cached_files(os.environ.get("LLAMA_CACHE", "/workspace/cache"), repo_slug, selected)
                if existing:
                    print(f"[covebox-engine] Cache hit on local disk for {hf_spec}", flush=True)
                    local_model_path = existing[0]
                else:
                    t0 = time.monotonic()
                    downloaded = download_with_aria2(repo, selected, cache_root, hf_token)
                    elapsed = time.monotonic() - t0
                    total_gb = sum(item["size"] for item in selected) / 1e9
                    print(
                        f"[covebox-engine] Downloaded {total_gb:.2f} GB in {elapsed:.1f}s "
                        f"({(total_gb * 1000 / max(elapsed, 0.1)):.0f} MB/s)",
                        flush=True,
                    )
                    local_model_path = downloaded[0]
    except Exception as exc:
        print(f"[covebox-engine] Parallel downloader fallback to llama-server -hf: {exc}", flush=True)
        local_model_path = None
    finally:
        server.shutdown()
        server.server_close()

    if local_model_path:
        exec_args = [llama_bin, "-m", local_model_path, *passthrough]
    else:
        exec_args = [llama_bin, *argv]

    print(f"[covebox-engine] Launching llama-server...", flush=True)
    os.execv(llama_bin, exec_args)


if __name__ == "__main__":
    main()
