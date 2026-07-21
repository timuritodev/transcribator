"""Работа с медиафайлами через ffmpeg.

Из видео и из аудио дорожка извлекается одним и тем же способом, поэтому папки,
где Zoom сохранил только mp4, обрабатываются наравне с папками, где есть m4a.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

TARGET_SAMPLE_RATE = 16_000  # то, что ожидают и whisper, и pyannote


class MediaError(RuntimeError):
    pass


def ensure_ffmpeg() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise MediaError(
            "ffmpeg не найден. Установите его командой: brew install ffmpeg\n"
            "(или запустите ./setup.sh, который сделает это сам)"
        )


def probe_duration(path: Path) -> float:
    """Длительность записи в секундах."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise MediaError(f"ffprobe не смог прочитать файл {path.name}: {result.stderr.strip()}")
    try:
        return float(json.loads(result.stdout)["format"]["duration"])
    except (KeyError, ValueError, json.JSONDecodeError) as exc:
        raise MediaError(f"Не удалось определить длительность {path.name}: {exc}") from exc


def extract_audio(source: Path, target_wav: Path) -> Path:
    """Готовит моно-WAV 16 кГц. Видео при этом не перекодируется — берётся только дорожка.

    Файл сначала пишется во временный путь и переименовывается только после успеха,
    чтобы прерванная конвертация не осталась на диске как якобы готовая.
    """
    if target_wav.exists():
        return target_wav

    target_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp = target_wav.with_name("audio.part.wav")
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
            "-i", str(source),
            "-vn",                              # видеопоток отбрасываем
            "-ac", "1",                         # моно
            "-ar", str(TARGET_SAMPLE_RATE),
            "-c:a", "pcm_s16le",
            "-f", "wav",                        # формат задаём явно, не по расширению
            str(tmp),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        raise MediaError(f"Не удалось извлечь аудио из {source.name}: {result.stderr.strip()[:500]}")

    tmp.rename(target_wav)
    return target_wav
