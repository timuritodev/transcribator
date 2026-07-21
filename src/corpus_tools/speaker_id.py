"""Определение роли говорящего по голосу.

Преподаватель на всех уроках один и тот же, поэтому его голос — самый надёжный
признак роли, куда надёжнее эвристики «кто больше говорит»: даже если на уроке
ученик разговорчивее, по голосу преподаватель определится верно.

Работает так: один раз собирается эталонный отпечаток голоса преподавателя
(команда `enroll`), а дальше на каждой записи роль ставится по близости голоса
каждого участника к эталону.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

# Порог косинусной близости, выше которого голос считается голосом преподавателя.
# На реальных данных отпечаток преподавателя совпадал с эталоном на ~0.75, а чужие
# голоса давали 0.2–0.4, так что 0.5 разделяет их с большим запасом.
TEACHER_MATCH_THRESHOLD = 0.5

# Если оба участника похожи на эталон почти одинаково — определять роль по голосу
# нельзя (запись пойдёт на ручную проверку).
AMBIGUITY_MARGIN = 0.08


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _average(vectors: list[list[float]]) -> list[float]:
    n = len(vectors)
    dim = len(vectors[0])
    return [sum(v[i] for v in vectors) / n for i in range(dim)]


class TeacherReference:
    """Эталонный отпечаток голоса преподавателя, сохранённый на диск."""

    def __init__(self, vector: list[float], sources: list[str]) -> None:
        self.vector = vector
        self.sources = sources

    @classmethod
    def build(cls, vectors: list[list[float]], sources: list[str]) -> "TeacherReference":
        return cls(_average(vectors), sources)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"vector": self.vector, "sources": self.sources}, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "TeacherReference | None":
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["vector"], data.get("sources", []))


def assign_roles(
    speaker_embeddings: dict[str, list[float]], reference: TeacherReference
) -> dict:
    """Определяет, кто из говорящих преподаватель, сравнивая голоса с эталоном.

    Возвращает: карту роль-по-говорящему, флаг уверенности и оценки близости —
    чтобы конвейер мог пометить сомнительные записи на ручную проверку.
    """
    scores = {
        label: _cosine(vec, reference.vector) for label, vec in speaker_embeddings.items()
    }
    if not scores:
        return {"roles": {}, "confident": False, "reason": "нет отпечатков голоса", "scores": {}}

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_label, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else -1.0

    roles: dict[str, str] = {}
    confident = True
    reason = ""

    if best_score < TEACHER_MATCH_THRESHOLD:
        # Ни один голос не похож на преподавателя — возможно, его нет на записи.
        confident = False
        reason = f"голос преподавателя не опознан (максимум {best_score:.2f} < {TEACHER_MATCH_THRESHOLD})"
    elif best_score - second_score < AMBIGUITY_MARGIN and len(ranked) > 1:
        # Два голоса почти одинаково похожи на эталон — уверенно не разделить.
        confident = False
        reason = f"голоса неразличимы по эталону ({best_score:.2f} и {second_score:.2f})"

    for label, _ in ranked:
        roles[label] = "teacher" if label == best_label and confident else "student"

    return {
        "roles": roles,
        "confident": confident,
        "reason": reason,
        "scores": {k: round(v, 3) for k, v in scores.items()},
    }
