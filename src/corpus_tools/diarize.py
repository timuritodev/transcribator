"""Диаризация: кто и когда говорит.

Без этого шага транскрипт для обучения почти бесполезен — реплики ученика и
ответы преподавателя сливаются в один поток, а обучающие пары строятся именно
из их чередования.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

MODEL_ID = "pyannote/speaker-diarization-3.1"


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
) -> list[SpeakerTurn]:
    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise DiarizationUnavailable(f"Библиотеки диаризации не установлены: {exc}") from exc

    try:
        # В pyannote 4 параметр переименовали с use_auth_token на token.
        try:
            pipeline = Pipeline.from_pretrained(MODEL_ID, token=hf_token)
        except TypeError:
            pipeline = Pipeline.from_pretrained(MODEL_ID, use_auth_token=hf_token)
    except Exception as exc:
        raise DiarizationUnavailable(
            f"Не удалось загрузить модель {MODEL_ID}: {exc}\n"
            "Проверьте, что токен HF_TOKEN верный и что на страницах\n"
            "  https://hf.co/pyannote/speaker-diarization-3.1\n"
            "  https://hf.co/pyannote/segmentation-3.0\n"
            "нажата кнопка принятия условий."
        ) from exc

    if pipeline is None:
        raise DiarizationUnavailable(
            f"Модель {MODEL_ID} недоступна для этого токена — вероятно, не приняты условия использования."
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

    return [
        SpeakerTurn(start=float(segment.start), end=float(segment.end), speaker=str(label))
        for segment, _, label in annotation.itertracks(yield_label=True)
    ]


def to_dicts(turns: list[SpeakerTurn]) -> list[dict]:
    return [asdict(t) for t in turns]


def from_dicts(data: list[dict]) -> list[SpeakerTurn]:
    return [SpeakerTurn(**d) for d in data]
