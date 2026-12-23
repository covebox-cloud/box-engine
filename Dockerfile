FROM ghcr.io/ggml-org/llama.cpp:server-cuda

USER root

RUN apt-get update && \
    apt-get install -y --no-install-recommends aria2 python3 ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY boot_failure.py /usr/local/bin/boot_failure.py
COPY entrypoint.py /usr/local/bin/covebox-entrypoint.py
RUN chmod +x /usr/local/bin/covebox-entrypoint.py

ENTRYPOINT ["python3", "/usr/local/bin/covebox-entrypoint.py"]
