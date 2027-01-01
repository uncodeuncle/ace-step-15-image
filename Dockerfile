FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    UV_NO_CACHE=1 \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_DISABLE_SYMLINKS=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    TOKENIZERS_PARALLELISM=false \
    ACESTEP_MODE=api \
    ACESTEP_API_HOST=0.0.0.0 \
    ACESTEP_NO_INIT=true \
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
    && mkdir -p /app/checkpoints /app/output

RUN uv sync --frozen --no-dev --no-cache --python python3.11 \
    && rm -rf /root/.cache /tmp/*

COPY patch_gcs_safe_download.py /app/patch_gcs_safe_download.py
RUN python3 /app/patch_gcs_safe_download.py \
    && uv run python -c "import acestep.api.model_download as md; assert hasattr(md, '_stage_and_copy_to_gcs'); print('GCS-SAFE PATCH VERIFIED')"

EXPOSE 8001
CMD ["sh", "-c", "exec uv run python -m acestep.api_server --host 0.0.0.0 --port ${PORT:-8001}"]
