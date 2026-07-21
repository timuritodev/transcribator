"""Командный интерфейс: scan / run / status / retry / doctor."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import json

from . import diarize as diarize_mod
from . import pipeline
from . import speaker_id
from .config import DATA_DIR, OUT_DIR, STATE_DB, TEACHER_REF_PATH, WORK_DIR, load_settings
from .discover import scan
from .media import MediaError, ensure_ffmpeg
from .state import Store


# Специальные коды возврата для команды run — по ним обёртка ./run.sh loop
# понимает, продолжать перезапуски или остановиться.
EXIT_QUEUE_EMPTY = 10   # обрабатывать больше нечего
EXIT_INTERRUPTED = 130  # пользователь нажал Ctrl+C


def log(message: str) -> None:
    print(message, flush=True)


def _release_memory() -> None:
    """Отдаёт память, которую ML-модели держат между записями.

    torch (MPS) и mlx кэшируют выделения на GPU и не освобождают их сами, из-за
    чего за длинный прогон процесс раздувается и уходит в своп.
    """
    import gc

    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass
    try:
        import mlx.core as mx

        # API менялся между версиями mlx.
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass


def cmd_doctor(_args) -> int:
    """Проверка, что всё нужное на месте, до запуска долгой обработки."""
    settings = load_settings()
    ok = True

    try:
        ensure_ffmpeg()
        log("  ffmpeg: есть")
    except MediaError as exc:
        ok = False
        log(f"  ffmpeg: НЕТ — {exc}")

    try:
        if settings.asr_backend == "mlx":
            import mlx_whisper  # noqa: F401
        else:
            import faster_whisper  # noqa: F401
        log(f"  движок распознавания ({settings.asr_backend}): есть")
    except ImportError as exc:
        ok = False
        log(f"  движок распознавания: НЕТ — {exc}. Запустите ./setup.sh")

    try:
        import pyannote.audio  # noqa: F401
        log("  библиотека диаризации: есть")
    except ImportError:
        log("  библиотека диаризации: НЕТ — реплики не будут разделены по говорящим")

    if settings.diarization_enabled:
        # Проверяем не только наличие токена, но и реальный доступ к моделям:
        # чаще всего токен верный, а условия использования просто не приняты.
        # Проверяем именно скачиванием файла: сведения о репозитории отдаются и без
        # доступа, поэтому по ним закрытость модели не определить.
        gated_repos = {
            "pyannote/speaker-diarization-3.1": "config.yaml",
            "pyannote/segmentation-3.0": "config.yaml",
            # Свежие версии pyannote тянут веса ещё и отсюда.
            "pyannote/speaker-diarization-community-1": "plda/xvec_transform.npz",
        }
        for repo, probe_file in gated_repos.items():
            try:
                from huggingface_hub import HfApi

                HfApi().hf_hub_download(
                    repo_id=repo, filename=probe_file, token=settings.hf_token
                )
                log(f"  доступ к {repo}: есть")
            except Exception as exc:
                ok = False
                log(
                    f"  доступ к {repo}: НЕТ ({type(exc).__name__})\n"
                    f"    Откройте https://hf.co/{repo} и примите условия использования.\n"
                    "    Если токен типа fineGrained — включите ему право\n"
                    "    'Read access to contents of all public gated repos you can access'."
                )
    else:
        ok = False
        log(
            "  HF_TOKEN: НЕ задан — говорящие не будут разделены на учителя и ученика.\n"
            "    Как получить токен, описано в .env.example"
        )

    log(f"  модель: {settings.asr_model}")
    log(f"  модель диаризации: {settings.diarization_model}")
    if settings.min_speakers is None and settings.max_speakers is None:
        speakers_line = "определяется автоматически (уроки 1-на-1 и группы)"
    else:
        speakers_line = f"{settings.min_speakers}–{settings.max_speakers}"
    log(f"  ожидаемое число говорящих: {speakers_line}")
    ref_exists = TEACHER_REF_PATH.exists()
    log(
        "  эталон голоса преподавателя: задан (роли по голосу)"
        if ref_exists
        else "  эталон голоса преподавателя: НЕ задан — роли по числу реплик; сделайте enroll"
    )
    log("\nВсё готово к запуску." if ok else "\nЕсть незакрытые пункты — смотрите выше.")
    return 0 if ok else 1


def cmd_scan(args) -> int:
    ensure_ffmpeg()
    store = Store(STATE_DB)
    total_added = 0
    total_seen = 0
    for raw_root in args.roots:
        root = Path(raw_root).expanduser().resolve()
        log(f"Сканирую {root}")
        candidates = scan(root)
        added = sum(1 for c in candidates if store.add_candidate(c))
        total_seen += len(candidates)
        total_added += added
        log(f"  найдено записей: {len(candidates)}, новых: {added}")

    stats = store.stats()
    log(f"\nВсего в очереди: {stats.get('pending', 0)} | готово: {stats.get('done', 0)}")
    log(f"Найдено файлов: {total_seen}, добавлено новых: {total_added}")
    store.close()
    return 0


def cmd_run(args) -> int:
    ensure_ffmpeg()
    settings = load_settings()
    store = Store(STATE_DB)
    pipeline.install_signal_handlers(log)

    if not settings.diarization_enabled and not args.allow_no_diarization:
        log(
            "HF_TOKEN не задан — транскрипты получатся без разделения на учителя и ученика,\n"
            "а для обучения бота это разделение и нужно.\n"
            "Задайте токен в .env (инструкция в .env.example) либо запустите с флагом\n"
            "--allow-no-diarization, если сейчас нужен только черновой текст."
        )
        store.close()
        return 2

    queue = store.pending(limit=args.limit)
    if not queue:
        log("Очередь пуста. Сначала выполните scan, либо всё уже обработано.")
        store.close()
        return EXIT_QUEUE_EMPTY

    log(f"К обработке: {len(queue)} записей\n")
    done = failed = skipped = 0
    interrupted = False
    for position, row in enumerate(queue, start=1):
        name = row["folder_name"] or Path(row["source_path"]).name
        log(f"[{position}/{len(queue)}] {name}")
        try:
            result = pipeline.process(row, store, settings, log)
        except KeyboardInterrupt:
            log("\nПрервано. Прогресс сохранён — повторный запуск продолжит с этого места.")
            interrupted = True
            break
        except Exception as exc:  # одна битая запись не должна останавливать весь архив
            failed += 1
            store.mark_failed(row["recording_id"], f"{type(exc).__name__}: {exc}")
            log(f"  ОШИБКА: {type(exc).__name__}: {exc}")
        else:
            if result == "done":
                done += 1
            elif result == "skipped":
                skipped += 1
            elif result == "paused":
                log("\nОстановлено по запросу. Прогресс сохранён.")
                interrupted = True
                break
        # Освобождаем память моделей между записями, иначе за длинный прогон
        # процесс раздувается и уходит в своп.
        _release_memory()

    log(f"\nИтог: обработано {done}, пропущено {skipped}, с ошибками {failed}")
    log(f"Транскрипты: {OUT_DIR}")
    if failed:
        log("Повторить упавшие: transcribator retry && transcribator run")
    store.close()
    return EXIT_INTERRUPTED if interrupted else 0


def cmd_status(_args) -> int:
    store = Store(STATE_DB)
    stats = store.stats()
    if not stats:
        log("Журнал пуст — ещё ничего не сканировалось.")
        store.close()
        return 0

    labels = {
        "pending": "в очереди",
        "running": "не завершено (продолжится при следующем запуске)",
        "done": "готово",
        "failed": "с ошибкой",
        "skipped": "пропущено",
    }
    log("Состояние обработки:")
    for status, count in sorted(stats.items()):
        log(f"  {labels.get(status, status):<50} {count}")

    failures = [r for r in store.all_rows() if r["status"] == "failed"]
    if failures:
        log("\nОшибки:")
        for row in failures[:20]:
            log(f"  {row['folder_name'] or row['source_path']}\n    {row['error']}")
    store.close()
    return 0


def _collect_speaker_voices() -> list[dict]:
    """Голосовые отпечатки всех говорящих из уже обработанных записей."""
    store = Store(STATE_DB)
    rows = {r["recording_id"]: r for r in store.all_rows()}
    store.close()

    voices = []
    for work in sorted(WORK_DIR.glob("*/diarization.json")):
        rec_id = work.parent.name
        data = json.loads(work.read_text(encoding="utf-8"))
        embeddings = diarize_mod.embeddings_from(data)
        if not embeddings:
            continue
        row = rows.get(rec_id)
        name = row["folder_name"] if row else rec_id
        # Длительность речи каждого — чтобы показать при подтверждении.
        durations: dict[str, float] = {}
        for turn in data.get("turns", []):
            durations[turn["speaker"]] = durations.get(turn["speaker"], 0.0) + (
                turn["end"] - turn["start"]
            )
        for label, vec in embeddings.items():
            voices.append(
                {
                    "recording_id": rec_id,
                    "name": name,
                    "label": label,
                    "vector": vec,
                    "talk_sec": durations.get(label, 0.0),
                }
            )
    return voices


def cmd_enroll(_args) -> int:
    """Создаёт эталон голоса преподавателя из уже обработанных записей.

    Преподаватель — единственный голос, повторяющийся на разных уроках, поэтому
    ищем говорящего, похожего на говорящих из других записей.
    """
    voices = _collect_speaker_voices()
    recordings = {v["recording_id"] for v in voices}
    if len(recordings) < 2:
        log(
            "Для надёжного эталона нужно минимум две обработанные записи с одним и тем же\n"
            "преподавателем. Сейчас доступно записей: "
            f"{len(recordings)}. Сначала выполните run на нескольких уроках."
        )
        return 2

    # Для каждого голоса считаем, со сколькими ДРУГИМИ записями он перекликается.
    for v in voices:
        matches = []
        for other in voices:
            if other["recording_id"] == v["recording_id"]:
                continue
            sim = speaker_id._cosine(v["vector"], other["vector"])
            matches.append((sim, other))
        best_by_recording: dict[str, tuple] = {}
        for sim, other in matches:
            rec = other["recording_id"]
            if rec not in best_by_recording or sim > best_by_recording[rec][0]:
                best_by_recording[rec] = (sim, other)
        strong = [m for m in best_by_recording.values() if m[0] >= speaker_id.TEACHER_MATCH_THRESHOLD]
        v["cross_matches"] = len(strong)
        v["avg_sim"] = sum(m[0] for m in strong) / len(strong) if strong else 0.0

    teacher_seed = max(voices, key=lambda v: (v["cross_matches"], v["avg_sim"]))
    if teacher_seed["cross_matches"] == 0:
        log(
            "Не нашёл голос, повторяющийся на разных записях. Возможно, преподаватели\n"
            "разные или записей слишком мало. Эталон не создан."
        )
        return 2

    # Собираем эталон из самого голоса-затравки и его совпадений в других записях.
    members = [teacher_seed]
    for other in voices:
        if other["recording_id"] == teacher_seed["recording_id"]:
            continue
        if speaker_id._cosine(teacher_seed["vector"], other["vector"]) >= speaker_id.TEACHER_MATCH_THRESHOLD:
            members.append(other)

    reference = speaker_id.TeacherReference.build(
        [m["vector"] for m in members],
        sources=[f"{m['name']} / {m['label']}" for m in members],
    )
    reference.save(TEACHER_REF_PATH)

    log("Эталон голоса преподавателя создан из следующих записей:")
    for m in members:
        log(f"  {m['name']} — говорящий {m['label']} ({m['talk_sec'] / 60:.0f} мин речи)")
    log(f"\nСохранён в {TEACHER_REF_PATH}")
    log(
        "\nПРОВЕРЬТЕ УШАМИ: откройте transcript.txt любой из этих записей и послушайте\n"
        "исходное аудио в момент реплики, помеченной как teacher, — убедитесь, что это\n"
        "действительно преподаватель. Если нет — удалите файл эталона и создайте заново.\n"
        "После этого повторный run проставит роли по голосу (role_confirmed: true)."
    )
    return 0


def cmd_retry(_args) -> int:
    store = Store(STATE_DB)
    count = store.reset_failed()
    log(f"Возвращено в очередь: {count}. Уже пройденные стадии сохранены.")
    store.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="transcribator",
        description="Транскрибация архива записей уроков в корпус для обучения AI Tutor",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doctor = sub.add_parser("doctor", help="проверить, что всё установлено и настроено")
    p_doctor.set_defaults(func=cmd_doctor)

    p_scan = sub.add_parser("scan", help="обойти папки и добавить найденные записи в очередь")
    p_scan.add_argument("roots", nargs="+", help="каталоги с записями (можно несколько)")
    p_scan.set_defaults(func=cmd_scan)

    p_run = sub.add_parser("run", help="обработать очередь (можно прерывать и продолжать)")
    p_run.add_argument("--limit", type=int, default=None, help="обработать не больше N записей")
    p_run.add_argument(
        "--allow-no-diarization",
        action="store_true",
        help="разрешить работу без разделения по говорящим",
    )
    p_run.set_defaults(func=cmd_run)

    p_enroll = sub.add_parser(
        "enroll", help="создать эталон голоса преподавателя из обработанных записей"
    )
    p_enroll.set_defaults(func=cmd_enroll)

    p_status = sub.add_parser("status", help="показать состояние очереди")
    p_status.set_defaults(func=cmd_status)

    p_retry = sub.add_parser("retry", help="вернуть упавшие записи в очередь")
    p_retry.set_defaults(func=cmd_retry)

    args = parser.parse_args(argv)
    for directory in (DATA_DIR, WORK_DIR, OUT_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    try:
        return args.func(args)
    except MediaError as exc:
        log(f"Ошибка: {exc}")
        return 1
    except FileNotFoundError as exc:
        log(f"Ошибка: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
