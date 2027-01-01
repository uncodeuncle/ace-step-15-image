FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    UV_NO_CACHE=1 \
    HF_HUB_DISABLE_XET=1 \
    TOKENIZERS_PARALLELISM=false \
    ACESTEP_MODE=api \
    ACESTEP_API_HOST=0.0.0.0 \
    ACESTEP_INIT_SERVICE=true \
    ACESTEP_CONFIG_PATH=acestep-v15-turbo \
    ACESTEP_INIT_LLM=true \
    ACESTEP_LM_MODEL_PATH=acestep-5Hz-lm-1.7B \
    ACESTEP_LLM_BACKEND=pt \
    ACESTEP_OFFLOAD_TO_CPU=false

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common build-essential git curl ca-certificates \
        libsndfile1 libsndfile1-dev ffmpeg libffi-dev libssl-dev \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.11 python3.11-dev python3.11-venv \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
RUN git clone --depth 1 https://github.com/ACE-Step/ACE-Step-1.5.git /app \
    && uv sync --frozen --no-dev --no-cache --python python3.11 \
    && mkdir -p /app/checkpoints /app/output \
    && uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('ACE-Step/Ace-Step1.5', local_dir='/app/checkpoints')" \
    && rm -rf /root/.cache /tmp/*

EXPOSE 8001
CMD ["sh", "-c", "exec uv run python -m acestep.api_server --host 0.0.0.0 --port ${PORT:-8001}"]
