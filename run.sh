#!/usr/bin/env bash
# Обёртка, чтобы не думать про окружение: ./run.sh scan ... | ./run.sh run | ./run.sh status
#
# Отдельный режим ./run.sh loop [N] — для больших архивов: обрабатывает по N записей
# в отдельном процессе, затем перезапускается начисто. Так память ML-моделей полностью
# освобождается между пачками и процесс не уходит в своп. Прогресс сохраняется, поэтому
# перезапуск ничего не теряет; по Ctrl+C цикл целиком останавливается.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "Окружение не настроено. Сначала запустите: ./setup.sh" >&2
  exit 1
fi

if [ "${1:-}" = "loop" ]; then
  batch="${2:-5}"
  echo "Режим loop: по $batch записей на процесс, перезапуск для сброса памяти."
  while true; do
    set +e
    uv run transcribator run --limit "$batch"
    code=$?
    set -e
    case $code in
      10) echo "Очередь пуста — весь архив обработан."; exit 0 ;;
      130) echo "Остановлено пользователем."; exit 0 ;;
      0) echo "— перезапуск для сброса памяти —" ;;
      *) echo "Прервано с ошибкой (код $code)."; exit $code ;;
    esac
  done
fi

exec uv run transcribator "$@"
