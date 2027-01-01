FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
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
        ffmpeg git libsndfile1 libsndfile1-dev ca-certificates curl build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN git clone --depth 1 https://github.com/ACE-Step/ACE-Step-1.5.git /app \
    && mkdir -p /app/checkpoints /app/output

# Lock preinstalled PyTorch/CUDA 12.4 wheels so pip NEVER downloads a 4GB duplicate torch layer
RUN python -c "import torch, torchvision, torchaudio; p=chr(43); print('\n'.join([f'torch=={torch.__version__.split(p)[0]}', f'torchvision=={torchvision.__version__.split(p)[0]}', f'torchaudio=={torchaudio.__version__.split(p)[0]}']))" > /tmp/torch-constraints.txt \
    && pip install --no-cache-dir -c /tmp/torch-constraints.txt \
        "transformers>=4.51.0,<4.58.0" \
        "diffusers>=0.37.0" \
        "accelerate>=1.12.0" \
        "fastapi>=0.110.0" \
        "uvicorn[standard]>=0.27.0" \
        "python-multipart>=0.0.18" \
        "huggingface-hub>=0.28.1" \
        "scipy>=1.10.1" \
        "soundfile>=0.13.1" \
        "loguru>=0.7.3" \
        "einops>=0.8.1" \
        "diskcache" \
        "python-dotenv" \
        "toml" \
        "numba>=0.60.0" \
        "vector-quantize-pytorch>=1.27.15" \
        "pytorch-wavelets>=1.3.0" \
        "pywavelets>=1.9.0" \
        "matplotlib>=3.7.5" \
        "typer-slim>=0.21.1" \
        "peft>=0.18.0" \
        "lycoris-lora==3.2.0.post2" \
        "gradio==6.2.0" \
        "lightning>=2.0.0" \
        "tensorboard>=2.0.0" \
    && pip install --no-cache-dir --no-deps -e /app \
    && rm -rf /tmp/torch-constraints.txt /root/.cache

COPY patch_gcs_safe_download.py /app/patch_gcs_safe_download.py
RUN python /app/patch_gcs_safe_download.py \
    && python -c "import torch, torchaudio, acestep.api_server, acestep.api.model_download as md; assert hasattr(md, '_stage_and_copy_to_gcs'); print('V4 IMPORT OK', torch.__version__, torchaudio.__version__)"

EXPOSE 8001
CMD ["sh", "-c", "exec python -m acestep.api_server --host 0.0.0.0 --port ${PORT:-8001}"]
