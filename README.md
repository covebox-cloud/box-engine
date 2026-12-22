# Covebox Box Engine

Lightweight CUDA inference wrapper over `ghcr.io/ggml-org/llama.cpp:server-cuda` adding:

- **16-stream parallel HuggingFace GGUF downloads** via `aria2c` (single & multi-shard GGUFs)
- **Zero-download Network Volume cache detection** at `/workspace/models`
- **Live `/boot-status` JSON telemetry** (exact downloaded bytes, total bytes, `%`, and `MB/s`) before `llama-server` takes over port `8080`
