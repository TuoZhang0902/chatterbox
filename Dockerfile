FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    HUGGINGFACE_HUB_CACHE=/app/.cache/huggingface/hub \
    TRANSFORMERS_CACHE=/app/.cache/huggingface/transformers \
    TORCH_HOME=/app/.cache/torch \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        ffmpeg \
        git \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt

RUN python3 -m pip install --upgrade pip \
    && python3 -m pip install \
        torch==2.5.1 \
        torchaudio==2.5.1 \
        --index-url https://download.pytorch.org/whl/cu121 \
    && python3 -m pip install --no-cache-dir -r /app/requirements.txt

# Download and cache the model during the Docker build.
RUN mkdir -p "$HF_HOME" "$TORCH_HOME" \
    && python3 - <<'PY'
import gc
from chatterbox.tts_turbo import ChatterboxTurboTTS

print(
    "Pre-downloading Chatterbox Turbo model into the Docker image...",
    flush=True,
)

model = ChatterboxTurboTTS.from_pretrained(device="cpu")

print(
    "Chatterbox Turbo model cache completed.",
    flush=True,
)

del model
gc.collect()
PY

# Application files are copied after the model layer,
# so code changes can reuse the cached model layer.
COPY config.py gcs_utils.py tts_service.py handler.py /app/

# Force runtime loading from the model cached in the image.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

CMD ["python3", "-u", "handler.py"]