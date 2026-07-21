"""Диаризация: кто и когда говорит.

Без этого шага транскрипт для обучения почти бесполезен — реплики ученика и
ответы преподавателя сливаются в один поток, а обучающие пары строятся именно
из их чередования.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

# community-1 надёжнее разделяет двух говорящих на длинных записях: на часовых
# уроках прежняя 3.1 схлопывала оба голоса в один. Переопределяется через .env.
MODEL_ID = "pyannote/speaker-diarization-community-1"


@dataclass
class SpeakerTurn:
    start: float
    end: float
    speaker: str


class DiarizationUnavailable(RuntimeError):
    """Диаризация невозможна (нет токена или нет доступа к модели)."""


def diarize(
    wav_path: Path,
    hf_token: str,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    model_id: str = MODEL_ID,
) -> list[SpeakerTurn]:
    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise DiarizationUnavailable(f"Библиотеки диаризации не установлены: {exc}") from exc

    try:
        # В pyannote 4 параметр переименовали с use_auth_token на token.
        try:
            pipeline = Pipeline.from_pretrained(model_id, token=hf_token)
        except TypeError:
            pipeline = Pipeline.from_pretrained(model_id, use_auth_token=hf_token)
    except Exception as exc:
        raise DiarizationUnavailable(
            f"Не удалось загрузить модель {model_id}: {exc}\n"
            f"Проверьте, что токен HF_TOKEN верный и что на странице\n"
            f"  https://hf.co/{model_id}\n"
            "нажата кнопка принятия условий."
        ) from exc

    if pipeline is None:
        raise DiarizationUnavailable(
            f"Модель {model_id} недоступна для этого токена — вероятно, не приняты условия использования."
        )

    # На Apple Silicon диаризация идёт на GPU. MPS иногда падает на отдельных
    # операциях, поэтому при ошибке молча повторяем на CPU — медленнее, но надёжно.
    if torch.backends.mps.is_available():
        try:
            pipeline.to(torch.device("mps"))
        except Exception:
            pass

    kwargs = {}
    if min_speakers is not None:
        kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        kwargs["max_speakers"] = max_speakers

    try:
        result = pipeline(str(wav_path), **kwargs)
    except Exception:
        pipeline.to(torch.device("cpu"))
        result = pipeline(str(wav_path), **kwargs)

    # pyannote 4 возвращает объект-обёртку, pyannote 3 — саму разметку.
    # Из двух вариантов берём тот, где перекрытия речи уже разведены по одному
    # говорящему: каждое слово всё равно достаётся ровно одному участнику.
    annotation = getattr(result, "exclusive_speaker_diarization", None)
    if annotation is None:
        annotation = getattr(result, "speaker_diarization", result)

    turns = [
        SpeakerTurn(start=float(segment.start), end=float(segment.end), speaker=str(label))
        for segment, _, label in annotation.itertracks(yield_label=True)
    ]

    # Голосовой отпечаток каждого говорящего (256 чисел) — по нему потом
    # определяется, кто из участников преподаватель. Считается бесплатно как
    # побочный продукт диаризации.
    embeddings = _extract_embeddings(result, annotation)
    return turns, embeddings


def _extract_embeddings(result, annotation) -> dict[str, list[float]]:
    raw = getattr(result, "speaker_embeddings", None)
    if raw is None:
        return {}
    labels = list(annotation.labels())
    out: dict[str, list[float]] = {}
    for idx, label in enumerate(labels):
        if idx < len(raw):
            vec = raw[idx]
            out[str(label)] = [float(x) for x in (vec.tolist() if hasattr(vec, "tolist") else vec)]
    return out


def to_dicts(turns: list[SpeakerTurn]) -> list[dict]:
    return [asdict(t) for t in turns]


def from_dicts(data) -> list[SpeakerTurn]:
    # Совместимость: старый формат — голый список ходов, новый — {turns, embeddings}.
    rows = data["turns"] if isinstance(data, dict) else data
    return [SpeakerTurn(**d) for d in rows]


def embeddings_from(data) -> dict[str, list[float]]:
    return data.get("embeddings", {}) if isinstance(data, dict) else {}
