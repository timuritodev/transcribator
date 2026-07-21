"""Распознавание речи. Два движка с одинаковым выходом — списком слов с таймкодами.

Слова, а не целые фразы, нужны потому, что дальше их надо будет разложить по
говорящим: реплики учителя и ученика часто накладываются, и граница между ними
проходит внутри фразы, распознанной whisper как одно целое.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class AsrSegment:
    start: float
    end: float
    text: str
    language: str | None
    words: list[Word]
    no_speech_prob: float = 0.0
    avg_logprob: float = 0.0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["words"] = [asdict(w) for w in self.words]
        return data


@dataclass
class AsrResult:
    backend: str
    model: str
    language: str | None
    segments: list[AsrSegment]

    def to_dict(self) -> dict:
        return {
            "backend": self.backend,
            "model": self.model,
            "language": self.language,
            "segments": [s.to_dict() for s in self.segments],
        }

    @staticmethod
    def from_dict(data: dict) -> "AsrResult":
        return AsrResult(
            backend=data["backend"],
            model=data["model"],
            language=data.get("language"),
            segments=[
                AsrSegment(
                    start=s["start"],
                    end=s["end"],
                    text=s["text"],
                    language=s.get("language"),
                    words=[Word(**w) for w in s.get("words", [])],
                    no_speech_prob=s.get("no_speech_prob", 0.0),
                    avg_logprob=s.get("avg_logprob", 0.0),
                )
                for s in data["segments"]
            ],
        )


def resolve_backend(requested: str) -> str:
    if requested == "mlx" and platform.machine() != "arm64":
        raise RuntimeError("Движок mlx работает только на Apple Silicon. Укажите ASR_BACKEND=faster-whisper")
    return requested


def transcribe(wav_path: Path, backend: str, model: str, progress=None) -> AsrResult:
    backend = resolve_backend(backend)
    if backend == "mlx":
        return _transcribe_mlx(wav_path, model, progress)
    return _transcribe_faster_whisper(wav_path, model, progress)


def _transcribe_faster_whisper(wav_path: Path, model_name: str, progress=None) -> AsrResult:
    import os

    from faster_whisper import WhisperModel

    model = WhisperModel(
        model_name,
        device="cpu",
        compute_type="int8",
        cpu_threads=max(1, (os.cpu_count() or 4) - 1),
    )

    kwargs = dict(
        word_timestamps=True,
        vad_filter=True,          # выкидывает тишину и паузы между репликами
        beam_size=5,
        condition_on_previous_text=False,  # иначе whisper зацикливается на длинных записях
    )
    try:
        # Определение языка для каждого фрагмента отдельно — то, ради чего этот движок
        # и выбран: на уроках преподаватель переключается между русским и английским.
        segments_iter, info = model.transcribe(str(wav_path), multilingual=True, **kwargs)
    except TypeError:
        # Старая версия faster-whisper без поддержки посегментного определения языка.
        segments_iter, info = model.transcribe(str(wav_path), **kwargs)

    segments: list[AsrSegment] = []
    for seg in segments_iter:
        words = [
            Word(start=float(w.start), end=float(w.end), text=w.word)
            for w in (seg.words or [])
            if w.start is not None and w.end is not None
        ]
        segments.append(
            AsrSegment(
                start=float(seg.start),
                end=float(seg.end),
                text=seg.text.strip(),
                language=getattr(seg, "language", None) or info.language,
                words=words,
                no_speech_prob=float(getattr(seg, "no_speech_prob", 0.0) or 0.0),
                avg_logprob=float(getattr(seg, "avg_logprob", 0.0) or 0.0),
            )
        )
        if progress:
            progress(seg.end)

    return AsrResult(
        backend="faster-whisper", model=model_name, language=info.language, segments=segments
    )


_MLX_REPOS = {
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "medium": "mlx-community/whisper-medium-mlx",
    "small": "mlx-community/whisper-small-mlx",
}


def _transcribe_mlx(wav_path: Path, model_name: str, progress=None) -> AsrResult:
    import mlx_whisper

    repo = _MLX_REPOS.get(model_name, model_name)
    result = mlx_whisper.transcribe(
        str(wav_path),
        path_or_hf_repo=repo,
        word_timestamps=True,
        condition_on_previous_text=False,
    )

    segments: list[AsrSegment] = []
    for seg in result.get("segments", []):
        words = [
            Word(start=float(w["start"]), end=float(w["end"]), text=w["word"])
            for w in seg.get("words", [])
            if w.get("start") is not None and w.get("end") is not None
        ]
        segments.append(
            AsrSegment(
                start=float(seg["start"]),
                end=float(seg["end"]),
                text=str(seg.get("text", "")).strip(),
                language=result.get("language"),
                words=words,
                no_speech_prob=float(seg.get("no_speech_prob", 0.0) or 0.0),
                avg_logprob=float(seg.get("avg_logprob", 0.0) or 0.0),
            )
        )
        if progress:
            progress(seg["end"])

    return AsrResult(
        backend="mlx", model=repo, language=result.get("language"), segments=segments
    )
