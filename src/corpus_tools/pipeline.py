"""Конвейер обработки одной записи, разбитый на возобновляемые стадии.

Промежуточный результат каждой стадии сохраняется в data/work/<recording_id>/.
Если скрипт остановили на середине часовой записи, при следующем запуске заново
переделывается только незавершённая стадия: уже извлечённое аудио и уже готовое
распознавание не пересчитываются.
"""

from __future__ import annotations

import json
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

from . import asr as asr_mod
from . import clean as clean_mod
from . import diarize as diarize_mod
from . import merge as merge_mod
from . import speaker_id
from .config import (
    MIN_DURATION_SEC,
    OUT_DIR,
    SCHEMA_VERSION,
    TEACHER_REF_PATH,
    TOOL_VERSION,
    WORK_DIR,
    Settings,
)
from .media import extract_audio, probe_duration
from .state import Store

_stop_requested = False


def install_signal_handlers(log) -> None:
    """Ctrl+C не рвёт работу на полуслове, а доводит текущую стадию до конца."""

    def handler(signum, frame):
        global _stop_requested
        if _stop_requested:
            log("Повторный сигнал — выходим немедленно.")
            raise KeyboardInterrupt
        _stop_requested = True
        log("Остановка запрошена. Доводим текущую стадию до конца и сохраняем прогресс…")

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


def stop_requested() -> bool:
    return _stop_requested


def _write_json(path: Path, data) -> None:
    """Запись через временный файл: оборванный процесс не оставит битый JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.rename(path)


def process(row, store: Store, settings: Settings, log) -> str:
    """Проводит одну запись через все стадии. Возвращает итоговый статус."""
    recording_id = row["recording_id"]
    source = Path(row["source_path"])
    work = WORK_DIR / recording_id
    out = OUT_DIR / recording_id
    stage = row["stage"]

    if not source.exists():
        # Файл перенесли или удалили. Это не сбой обработки: помечаем пропуском,
        # чтобы запись не висела в ошибках и не мешала видеть настоящие проблемы.
        store.update(
            recording_id, status="skipped", error=f"Исходный файл больше не существует: {source}"
        )
        log("  пропуск: исходный файл больше не существует")
        return "skipped"

    store.mark_running(recording_id)
    started = time.monotonic()

    # --- Стадия 1: аудио ---
    wav = work / "audio.wav"
    duration = row["duration_sec"]
    if stage in ("discovered",) or not wav.exists():
        log(f"  [1/4] Извлекаю аудио из {source.name} ({row['source_kind']})")
        duration = probe_duration(source)
        if duration < MIN_DURATION_SEC:
            store.update(
                recording_id,
                status="skipped",
                duration_sec=duration,
                error=f"Запись короче {MIN_DURATION_SEC:.0f} с — вероятно, не урок",
            )
            log(f"  пропуск: длительность {duration:.0f} с")
            return "skipped"
        extract_audio(source, wav)
        store.update(recording_id, stage="audio_ready", duration_sec=duration)
        stage = "audio_ready"
    else:
        log("  [1/4] Аудио уже извлечено — пропускаю")

    if stop_requested():
        return "paused"

    # --- Стадия 2: распознавание речи ---
    # Кэш распознавания привязан к движку и модели: при смене модели запись
    # распознаётся заново, иначе в корпусе смешались бы куски разного качества.
    asr_path = work / f"asr.{settings.asr_backend}.{settings.asr_model.replace('/', '_')}.json"
    if stage == "audio_ready" or not asr_path.exists():
        minutes = (duration or 0) / 60
        log(f"  [2/4] Распознаю речь ({settings.asr_backend}/{settings.asr_model}, ~{minutes:.0f} мин записи)")
        result = asr_mod.transcribe(wav, settings.asr_backend, settings.asr_model)
        _write_json(asr_path, result.to_dict())
        store.update(recording_id, stage="asr_done")
        stage = "asr_done"
    else:
        log("  [2/4] Распознавание уже готово — пропускаю")
    asr_result = asr_mod.AsrResult.from_dict(json.loads(asr_path.read_text(encoding="utf-8")))

    # Чистим галлюцинации-петли модели (asr.json остаётся сырым, чистим только копию,
    # что идёт в транскрипт). Считаем, сколько слов выброшено — для метаданных.
    hallucination_words = 0
    for seg in asr_result.segments:
        if seg.words:
            seg.words, dropped = clean_mod.collapse_repetitions(seg.words)
            if dropped:
                seg.text = " ".join(w.text for w in seg.words).strip()
                hallucination_words += dropped
        else:
            seg.text, dropped = clean_mod.clean_text(seg.text)
            hallucination_words += dropped
    if hallucination_words:
        log(f"  вычищено зациклившихся повторов модели: {hallucination_words} слов")

    if stop_requested():
        return "paused"

    # --- Стадия 3: диаризация ---
    diar_path = work / "diarization.json"
    diarization_note = None
    # Разметка говорящих зависит только от звука, поэтому при смене модели
    # распознавания её пересчитывать не нужно.
    if not diar_path.exists():
        if settings.diarization_enabled:
            log("  [3/4] Определяю говорящих")
            try:
                turns, embeddings = diarize_mod.diarize(
                    wav,
                    settings.hf_token,
                    settings.min_speakers,
                    settings.max_speakers,
                    settings.diarization_model,
                )
                _write_json(
                    diar_path,
                    {"turns": diarize_mod.to_dicts(turns), "embeddings": embeddings},
                )
            except diarize_mod.DiarizationUnavailable as exc:
                diarization_note = str(exc)
                log(f"  [3/4] Диаризация недоступна: {exc}")
                _write_json(diar_path, {"turns": [], "embeddings": {}})
        else:
            diarization_note = "HF_TOKEN не задан — реплики не разделены по говорящим"
            log("  [3/4] Пропускаю диаризацию (нет HF_TOKEN)")
            _write_json(diar_path, {"turns": [], "embeddings": {}})
        store.update(recording_id, stage="diarized")
    else:
        log("  [3/4] Разметка говорящих уже готова — пропускаю")
    diar_data = json.loads(diar_path.read_text(encoding="utf-8"))
    turns = diarize_mod.from_dicts(diar_data)
    embeddings = diarize_mod.embeddings_from(diar_data)

    # Роль по голосу: сравниваем каждого участника с эталоном преподавателя.
    role_map: dict[str, str] = {}
    role_source = "talk_time"
    role_note = None
    reference = speaker_id.TeacherReference.load(TEACHER_REF_PATH)
    if reference and embeddings:
        verdict = speaker_id.assign_roles(embeddings, reference)
        if verdict["confident"]:
            role_map = verdict["roles"]
            role_source = "voice"
        else:
            role_note = verdict["reason"]
            log(f"  роль по голосу не определена ({verdict['reason']}) — нужна ручная проверка")
    elif not reference:
        role_note = "эталон голоса преподавателя не задан (команда enroll) — роль по числу реплик"

    # --- Стадия 4: сборка транскрипта ---
    log("  [4/4] Собираю транскрипт")
    segments = merge_mod.build_segments(asr_result, turns)
    speakers = merge_mod.speaker_stats(segments, role_map)

    transcript = {
        "schema_version": SCHEMA_VERSION,
        "recording": {
            "recording_id": recording_id,
            "content_key": row["content_key"],
            "source_path": str(source),
            "source_kind": row["source_kind"],
            "folder_name": row["folder_name"],
            "recorded_at": row["recorded_at"],
            "title_hint": row["title_hint"],
            "duration_sec": round(duration or 0.0, 2),
            "size_bytes": row["size_bytes"],
        },
        "run": {
            "tool_version": TOOL_VERSION,
            "asr_backend": asr_result.backend,
            "asr_model": asr_result.model,
            "detected_language": asr_result.language,
            "diarization_model": settings.diarization_model if turns else None,
            "diarization_note": diarization_note,
            "role_source": role_source,  # voice | talk_time
            "role_note": role_note,
            "hallucination_words_removed": hallucination_words,
            "needs_manual_review": role_source != "voice",
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "speakers": speakers,
        "segments": [s.to_dict() for s in segments],
    }

    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "transcript.json", transcript)
    (out / "transcript.txt").write_text(
        merge_mod.to_plain_text(segments, speakers), encoding="utf-8"
    )
    # Построчный JSONL — удобный формат для загрузки в corpus.transcript_segments.
    with (out / "segments.jsonl").open("w", encoding="utf-8") as fh:
        for seg in segments:
            payload = {"recording_id": recording_id, **seg.to_dict()}
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    store.update(recording_id, stage="done", status="done", out_dir=str(out), error=None)
    elapsed = time.monotonic() - started
    ratio = f", это {elapsed / duration:.2f} от длительности записи" if duration else ""
    log(
        f"  готово за {elapsed / 60:.0f} мин{ratio}: "
        f"{len(segments)} реплик, говорящих — {len(speakers)}"
    )
    return "done"
