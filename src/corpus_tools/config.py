"""Пути, настройки окружения и версия формата выгрузки."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Версия формата транскрипта. Повышать при несовместимых изменениях выгрузки,
# чтобы уже обработанные записи можно было отличить от новых.
SCHEMA_VERSION = "1.0"
TOOL_VERSION = "0.1.0"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Каталог с очередью и результатами можно увести в сторону через AITUTOR_DATA_DIR —
# это позволяет прогнать пробный кусок, не смешивая его с основной очередью.
DATA_DIR = Path(os.environ.get("AITUTOR_DATA_DIR") or PROJECT_ROOT / "data")
WORK_DIR = DATA_DIR / "work"
OUT_DIR = DATA_DIR / "out"
STATE_DB = DATA_DIR / "state.db"
TEACHER_REF_PATH = DATA_DIR / "teacher_reference.json"

AUDIO_EXTENSIONS = {".m4a", ".mp3", ".wav", ".aac", ".flac", ".ogg", ".opus", ".wma", ".m4b"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".flv"}
MEDIA_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS

# Записи короче этого порога — почти всегда случайно начатые встречи, а не уроки.
MIN_DURATION_SEC = 120.0


@dataclass(frozen=True)
class Settings:
    hf_token: str | None
    asr_backend: str
    asr_model: str
    diarization_model: str
    min_speakers: int | None
    max_speakers: int | None

    @property
    def diarization_enabled(self) -> bool:
        return bool(self.hf_token)


def _int_or_none(raw: str | None) -> int | None:
    raw = (raw or "").strip()
    return int(raw) if raw else None


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    from .diarize import MODEL_ID as DEFAULT_DIARIZATION_MODEL

    token = (os.getenv("HF_TOKEN") or "").strip()
    return Settings(
        hf_token=token or None,
        asr_backend=(os.getenv("ASR_BACKEND") or "faster-whisper").strip(),
        asr_model=(os.getenv("ASR_MODEL") or "large-v3").strip(),
        diarization_model=(os.getenv("DIARIZATION_MODEL") or DEFAULT_DIARIZATION_MODEL).strip(),
        min_speakers=_int_or_none(os.getenv("MIN_SPEAKERS")),
        max_speakers=_int_or_none(os.getenv("MAX_SPEAKERS")),
    )
