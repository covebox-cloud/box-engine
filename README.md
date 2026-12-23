# Covebox Box Engine

Lightweight CUDA inference wrapper over `ghcr.io/ggml-org/llama.cpp:server-cuda` adding:

- **16-stream parallel HuggingFace GGUF downloads** via `aria2c` (single & multi-shard GGUFs)
- **Zero-download Network Volume cache detection** at `/workspace/models`
- **Live `/boot-status` JSON telemetry** (exact downloaded bytes, total bytes, `%`, and `MB/s`) before `llama-server` takes over port `8080`
- **Startup failure reports**: if the engine never comes online, the pod stays up for 150 s with `/boot-status` phase `failed` and the redacted startup log on `/boot-log` (box API key required), then self-terminates

`Dockerfile.vllm` wraps `vllm serve` for safetensors models the same way, and picks context size, tool-call parser and reasoning parser from the model's files. The vLLM version is pinned because the parser names and flags depend on it.
