#!/usr/bin/env bash
# Обёртка, чтобы не думать про окружение: ./run.sh scan ... | ./run.sh run | ./run.sh status
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "Окружение не настроено. Сначала запустите: ./setup.sh" >&2
  exit 1
fi

exec uv run transcribator "$@"
