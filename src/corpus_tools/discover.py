"""Обход папок с записями: поиск медиафайлов, дедупликация и разбор метаданных из имён."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .config import AUDIO_EXTENSIONS, MEDIA_EXTENSIONS, VIDEO_EXTENSIONS

# Zoom кладёт в папку урока audio1381909768.m4a и video1381909768.mp4 — одну и ту же
# запись в двух видах. Числовой хвост совпадает, по нему и связываем.
_ZOOM_ID = re.compile(r"(\d{6,})")

# Типичное имя папки Zoom: "2025-05-24 16.00.24 Zoom Meeting Alina"
_FOLDER_META = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})[ _]+(?P<time>\d{2}[.\-:]\d{2}[.\-:]\d{2})[ _]*(?P<title>.*)$"
)

_SKIP_DIRS = {"__pycache__", ".git", "node_modules", ".Trash"}


@dataclass(frozen=True)
class Candidate:
    """Одна найденная запись урока, ещё не обработанная."""

    path: Path
    source_kind: str  # audio | video
    folder_name: str
    recorded_at: str | None  # ISO-8601, если удалось вытащить из имени папки
    title_hint: str | None
    size_bytes: int
    content_key: str

    @property
    def recording_id(self) -> str:
        return self.content_key[:16]


def content_key(path: Path) -> str:
    """Быстрый отпечаток файла: размер + начало + конец.

    Полный sha256 на сотнях гигабайт занял бы часы, а нам нужна только устойчивая
    идентичность — чтобы при повторном запуске узнать уже обработанный файл, даже
    если его переместили или переименовали.
    """
    size = path.stat().st_size
    chunk = 1024 * 1024
    digest = hashlib.sha256(str(size).encode())
    with path.open("rb") as fh:
        digest.update(fh.read(chunk))
        if size > chunk * 2:
            fh.seek(-chunk, 2)
            digest.update(fh.read(chunk))
    return digest.hexdigest()


def parse_folder_meta(folder_name: str) -> tuple[str | None, str | None]:
    """Вытаскивает дату проведения и название урока из имени папки Zoom."""
    match = _FOLDER_META.match(folder_name.strip())
    if not match:
        return None, folder_name.strip() or None
    time_part = re.sub(r"[.\-:]", ":", match.group("time"))
    recorded_at = f"{match.group('date')}T{time_part}"
    title = match.group("title").strip(" _-") or None
    return recorded_at, title


def _dedupe_folder(files: list[Path]) -> list[Path]:
    """Из пары audio+video одного урока оставляет только аудио."""
    audio = [f for f in files if f.suffix.lower() in AUDIO_EXTENSIONS]
    video = [f for f in files if f.suffix.lower() in VIDEO_EXTENSIONS]
    if not audio:
        return video

    audio_ids = {m.group(1) for f in audio if (m := _ZOOM_ID.search(f.stem))}
    kept_video = []
    for f in video:
        match = _ZOOM_ID.search(f.stem)
        # Видео без аудио-двойника оставляем — дорожку вытащим на этапе конвертации.
        if match and match.group(1) in audio_ids:
            continue
        if not match and audio:
            # Числового идентификатора нет, но аудио в папке есть — считаем это той же
            # записью в другом контейнере и берём аудио как более лёгкий источник.
            continue
        kept_video.append(f)
    return audio + kept_video


def scan(root: Path) -> list[Candidate]:
    """Рекурсивно обходит каталог и возвращает записи, пригодные для обработки."""
    if not root.exists():
        raise FileNotFoundError(f"Каталог не найден: {root}")

    by_folder: dict[Path, list[Path]] = {}
    for path in root.rglob("*"):
        if path.is_dir() or path.name.startswith("."):
            continue
        if any(part in _SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() not in MEDIA_EXTENSIONS:
            continue
        by_folder.setdefault(path.parent, []).append(path)

    candidates: list[Candidate] = []
    seen: set[str] = set()
    for folder, files in sorted(by_folder.items()):
        folder_name = folder.name
        recorded_at, title = parse_folder_meta(folder_name)
        for path in sorted(_dedupe_folder(files)):
            key = content_key(path)
            if key in seen:  # один и тот же файл, лежащий в двух местах
                continue
            seen.add(key)
            candidates.append(
                Candidate(
                    path=path,
                    source_kind="audio" if path.suffix.lower() in AUDIO_EXTENSIONS else "video",
                    folder_name=folder_name,
                    recorded_at=recorded_at,
                    title_hint=title,
                    size_bytes=path.stat().st_size,
                    content_key=key,
                )
            )
    return candidates
