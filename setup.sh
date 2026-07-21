#!/usr/bin/env bash
# Установка всего необходимого для транскрибации. Скрипт можно запускать повторно —
# то, что уже стоит, он не трогает.
set -euo pipefail

cd "$(dirname "$0")"

say()  { printf '\n\033[1m%s\033[0m\n' "$*"; }
ok()   { printf '  \033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '  \033[33m!\033[0m %s\n' "$*"; }
die()  { printf '  \033[31m✗\033[0m %s\n' "$*" >&2; exit 1; }

say "1/5  Проверяю систему"
[[ "$(uname -s)" == "Darwin" ]] || warn "Скрипт рассчитан на macOS; на других системах ставьте зависимости вручную"
ARCH="$(uname -m)"
ok "macOS $(sw_vers -productVersion), архитектура $ARCH"

say "2/5  Homebrew и ffmpeg"
if ! command -v brew >/dev/null 2>&1; then
  warn "Homebrew не найден, устанавливаю (потребуется пароль от компьютера)"
  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
  # Свежая установка ещё не в PATH текущей сессии.
  if [[ -x /opt/homebrew/bin/brew ]]; then eval "$(/opt/homebrew/bin/brew shellenv)"
  elif [[ -x /usr/local/bin/brew ]]; then eval "$(/usr/local/bin/brew shellenv)"
  fi
fi
command -v brew >/dev/null 2>&1 || die "Homebrew так и не установился — установите вручную с https://brew.sh"
ok "Homebrew: $(brew --version | head -1)"

if command -v ffmpeg >/dev/null 2>&1; then
  ok "ffmpeg уже установлен"
else
  warn "Устанавливаю ffmpeg (нужен, чтобы доставать аудиодорожку из видео)"
  brew install ffmpeg
  ok "ffmpeg установлен"
fi

say "3/5  Python и окружение проекта"
if ! command -v uv >/dev/null 2>&1; then
  warn "Устанавливаю uv (менеджер Python-окружений)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || die "uv не установился — попробуйте: brew install uv"
ok "uv: $(uv --version)"

# uv сам скачает нужную версию Python, если её нет в системе.
uv python install 3.12 >/dev/null 2>&1 || true

say "4/5  Библиотеки распознавания речи"
warn "Первый запуск качает около 3 ГБ и может занять 10–20 минут"
if [[ "$ARCH" == "arm64" ]]; then
  uv sync --extra mlx
  ok "Установлены faster-whisper, pyannote и mlx (ускорение под Apple Silicon)"
else
  uv sync
  ok "Установлены faster-whisper и pyannote"
fi

if [[ ! -f .env ]]; then
  cp .env.example .env
  ok "Создан файл .env — впишите в него HF_TOKEN"
else
  ok ".env уже есть"
fi

say "5/5  Проверка готовности"
set +e
uv run transcribator doctor
DOCTOR_STATUS=$?
set -e

say "Что дальше"
if [[ $DOCTOR_STATUS -ne 0 ]]; then
  cat <<'TXT'
  Осталось вписать HF_TOKEN в файл .env — без него скрипт не сможет отличить
  реплики преподавателя от реплик ученика. Как получить токен (бесплатно,
  занимает пару минут) — написано в самом файле .env.

TXT
fi
cat <<'TXT'
  Запуск на архиве записей:

    ./run.sh scan "/Users/имя/Desktop/Zoom 2025" "/Users/имя/Desktop/Zoom 24-25"
    ./run.sh run

  Работу можно в любой момент прервать по Ctrl+C и продолжить той же командой
  ./run.sh run — обработка возобновится с места остановки.

  Посмотреть, что уже сделано:  ./run.sh status
TXT
