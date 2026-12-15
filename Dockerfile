# VozAtiva AI Karaokê — backend FastAPI + UVR MDX-Net (ONNX) + faster-whisper.
# Used for cloud hosting (e.g. Render) with ffmpeg and yt-dlp available.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    VOZATIVA_STORAGE_DIR=/var/data \
    PORT=8000

# ffmpeg is required by the audio separator / scoring pipeline.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend ./backend

# Pre-built catalog database + import metadata so a fresh host starts with the full
# catalog already loaded and does not kick off a costly re-import on every boot.
COPY storage/karaoke.db /app/seed/karaoke.db
COPY storage/catalog_import.json /app/seed/catalog_import.json

RUN mkdir -p /var/data

EXPOSE 8000

# Seed the persistent storage on first boot, then start the API.
CMD mkdir -p "$VOZATIVA_STORAGE_DIR" \
    && { [ -f "$VOZATIVA_STORAGE_DIR/karaoke.db" ] || cp /app/seed/karaoke.db "$VOZATIVA_STORAGE_DIR/karaoke.db"; } \
    && { [ -f "$VOZATIVA_STORAGE_DIR/catalog_import.json" ] || cp /app/seed/catalog_import.json "$VOZATIVA_STORAGE_DIR/catalog_import.json"; } \
    && exec uvicorn backend.main:app --host 0.0.0.0 --port "${PORT:-8000}"
