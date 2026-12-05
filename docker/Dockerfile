# Thin runtime for SkyRL megatron on a glibc-2.31 host: provides glibc 2.39.
# CUDA comes from pip wheels; the forward-compat libcuda (580) is bind-mounted from the host.
FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git curl ca-certificates build-essential libnuma1 libibverbs1 procps less tmux \
    && rm -rf /var/lib/apt/lists/*
COPY uv uvx /usr/local/bin/
RUN userdel -r ubuntu 2>/dev/null; groupadd -g 1004 dev && useradd -u 1003 -g 1004 -m -s /bin/bash dev
USER dev
