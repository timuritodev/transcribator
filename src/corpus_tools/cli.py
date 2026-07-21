"""Командный интерфейс: scan / run / status / retry / doctor."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import pipeline
from .config import DATA_DIR, OUT_DIR, STATE_DB, WORK_DIR, load_settings
from .discover import scan
from .media import MediaError, ensure_ffmpeg
from .state import Store


def log(message: str) -> None:
    print(message, flush=True)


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
    log(f"  ожидаемое число говорящих: {settings.min_speakers}–{settings.max_speakers}")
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
        return 0

    log(f"К обработке: {len(queue)} записей\n")
    done = failed = skipped = 0
    for position, row in enumerate(queue, start=1):
        name = row["folder_name"] or Path(row["source_path"]).name
        log(f"[{position}/{len(queue)}] {name}")
        try:
            result = pipeline.process(row, store, settings, log)
        except KeyboardInterrupt:
            log("\nПрервано. Прогресс сохранён — повторный запуск продолжит с этого места.")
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
                break

    log(f"\nИтог: обработано {done}, пропущено {skipped}, с ошибками {failed}")
    log(f"Транскрипты: {OUT_DIR}")
    if failed:
        log("Повторить упавшие: transcribator retry && transcribator run")
    store.close()
    return 0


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
