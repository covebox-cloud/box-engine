"""
Startup log capture shared by both engine entrypoints.

A pod's logs disappear when it self-terminates, so when an engine never comes online the
pod stays up briefly, reports phase "failed" on /boot-status and serves the captured log on
/boot-log (box API key required) for Covebox to collect before it stops the pod.
"""

import collections
import hmac
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FAILURE_HOLD_SECONDS = 150
MAX_LINE_CHARS = 400
ERROR_MARKERS = ("error", "exception", "out of memory", "failed", "unsupported")


class BootLog:
    """Keeps the first error lines and the last output lines until the model is online."""

    def __init__(self, secrets=()):
        self._secrets = [s for s in secrets if s]
        self._errors = []
        self._tail = collections.deque(maxlen=120)
        self._lock = threading.Lock()
        self._active = True

    def add(self, line: str):
        line = line.rstrip()
        if not line:
            return
        for secret in self._secrets:
            line = line.replace(secret, "***")
        line = line[:MAX_LINE_CHARS]
        with self._lock:
            if not self._active:
                return
            self._tail.append(line)
            lower = line.lower()
            if len(self._errors) < 40 and any(m in lower for m in ERROR_MARKERS):
                self._errors.append(line)

    def discard(self):
        """Stop recording once the model serves customers, so no usage is ever retained."""
        with self._lock:
            self._active = False
            self._errors.clear()
            self._tail.clear()

    def snapshot(self) -> dict:
        with self._lock:
            return {"errors": list(self._errors), "tail": list(self._tail)}

    def run(self, cmd) -> tuple[subprocess.Popen, threading.Thread]:
        """Starts cmd, copying its output to the pod log and to this capture."""
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )

        def pump():
            for line in proc.stdout:
                print(line, end="", flush=True)
                self.add(line)

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        return proc, reader


def _make_handler(boot_log: BootLog, api_key: str | None):
    class FailureHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send(self, status: int, body: dict):
            payload = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/boot-status":
                self._send(200, {"phase": "failed", "percent": 100, "speedMBps": 0})
                return
            if path == "/boot-log":
                sent = (self.headers.get("Authorization") or "").encode("utf-8")
                if not api_key or not hmac.compare_digest(sent, f"Bearer {api_key}".encode("utf-8")):
                    self._send(401, {"error": "Unauthorized"})
                    return
                self._send(200, boot_log.snapshot())
                return
            self._send(503, {"error": {"message": "Model failed to start", "code": 503}})

    return FailureHandler


def hold_for_collection(
    boot_log: BootLog,
    port: int,
    api_key: str | None,
    stopping: threading.Event,
    hold_seconds: float = FAILURE_HOLD_SECONDS,
):
    """Serves the failure report until Covebox stops the pod or hold_seconds pass."""
    try:
        server = ThreadingHTTPServer(("0.0.0.0", port), _make_handler(boot_log, api_key))
    except OSError as exc:
        print(f"[covebox] Could not serve startup failure report: {exc}", flush=True)
        return
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"[covebox] Startup failed; keeping the log available for {hold_seconds:.0f}s.", flush=True)
    stopping.wait(hold_seconds)
    server.shutdown()
    server.server_close()


def stop_process(proc: subprocess.Popen, grace_seconds: float = 15):
    try:
        proc.terminate()
        proc.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        proc.kill()
    except OSError:
        pass
