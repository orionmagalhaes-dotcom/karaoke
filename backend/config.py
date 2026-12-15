"""Centralized configuration and local storage paths for VozAtiva AI Karaokê."""

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 8))

BASE_DIR = Path(__file__).resolve().parent.parent
# Allow the persistent storage root to be redirected (e.g. a mounted disk on a cloud host).
STORAGE_DIR = Path(os.getenv("VOZATIVA_STORAGE_DIR") or (BASE_DIR / "storage"))
MODELS_DIR = STORAGE_DIR / "models"
MDX_DIR = MODELS_DIR / "mdx"
WHISPER_DIR = MODELS_DIR / "whisper"
ML_DIR = MODELS_DIR / "ml"
SONGS_DIR = STORAGE_DIR / "songs"
RECORDINGS_DIR = STORAGE_DIR / "recordings"
AVATARS_DIR = STORAGE_DIR / "avatars"
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"
DB_PATH = STORAGE_DIR / "karaoke.db"
JWT_SECRET_PATH = STORAGE_DIR / ".jwt_secret"

CPU_THREADS = os.cpu_count() or 8
USER_AGENT = "VozAtivaKaraokePWA/1.0 (local-self-hosted)"


def ensure_storage_dirs() -> None:
    """Create all local persistent storage directories if missing."""
    for directory in (
        STORAGE_DIR,
        MODELS_DIR,
        MDX_DIR,
        WHISPER_DIR,
        ML_DIR,
        SONGS_DIR,
        RECORDINGS_DIR,
        AVATARS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


ensure_storage_dirs()
