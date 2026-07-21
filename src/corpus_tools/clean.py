"""Чистка галлюцинаций Whisper — зациклившихся повторов.

Модель распознавания иногда «залипает» и повторяет слово или короткую фразу
десятки-сотни раз (классический сбой на паузах, смехе, музыке или когда в аудио
реально было несколько повторов). Такой фрагмент — мусор, и опаснее всего то, что
модель бывает в нём «уверена» (высокий logprob), поэтому обычные пороги качества
его не отсекают. Чистка работает по структуре текста, а не по уверенности модели.

Настоящая отработка произношения (препод повторяет слово 3-5 раз) сохраняется:
сворачиваются только прогоны длиннее порога.
"""

from __future__ import annotations

import re

from .asr import Word

# Сколько одинаковых повторов подряд оставить. Реальная отработка укладывается в
# несколько повторов; всё, что длиннее, — это петля модели.
MAX_REPEAT = 3

# Максимальная длина повторяющегося блока (в словах), который считаем петлёй:
# ловит и «would would would…», и «you know you know you know…».
MAX_CYCLE = 4


def _norm(text: str) -> str:
    return re.sub(r"[^\w]", "", text.lower())


def collapse_repetitions(words: list[Word]) -> tuple[list[Word], int]:
    """Сворачивает зациклившиеся повторы в списке слов.

    Возвращает очищенный список и число выброшенных слов. Слово-повтор ищется как
    блок длиной 1..MAX_CYCLE, идущий подряд больше MAX_REPEAT раз.
    """
    if not words:
        return words, 0

    norms = [_norm(w.text) for w in words]
    keep = [True] * len(words)

    for cycle in range(1, MAX_CYCLE + 1):
        i = 0
        while i < len(words):
            if not keep[i]:
                i += 1
                continue
            block = norms[i : i + cycle]
            if not all(block) or len(block) < cycle:
                i += 1
                continue
            # Сколько раз блок повторяется подряд начиная с i.
            reps = 1
            j = i + cycle
            while j + cycle <= len(words) and norms[j : j + cycle] == block:
                reps += 1
                j += cycle
            if reps > MAX_REPEAT:
                # Оставляем первые MAX_REPEAT повторов блока, остальные выкидываем.
                drop_from = i + cycle * MAX_REPEAT
                for k in range(drop_from, j):
                    keep[k] = False
                i = j
            else:
                i += 1

    cleaned = [w for w, k in zip(words, keep) if k]
    return cleaned, len(words) - len(cleaned)


def clean_text(text: str) -> tuple[str, int]:
    """Сворачивает повторы в готовой строке (для сегментов без пословных таймкодов)."""
    tokens = text.split()
    fake = [Word(start=0.0, end=0.0, text=t) for t in tokens]
    cleaned, dropped = collapse_repetitions(fake)
    return " ".join(w.text for w in cleaned), dropped
