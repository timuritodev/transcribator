"""Сборка итогового транскрипта: слова из ASR раскладываются по говорящим.

Формат выгрузки повторяет запланированную схему corpus.transcript_segments,
чтобы транскрипты можно было залить в базу без пересборки данных.
"""

from __future__ import annotations

from dataclasses import dataclass

from .asr import AsrResult, Word
from .diarize import SpeakerTurn

# Пауза внутри речи одного человека, после которой начинается новая реплика.
TURN_GAP_SEC = 0.8
UNKNOWN_SPEAKER = "UNKNOWN"


@dataclass
class Segment:
    idx: int
    start_sec: float
    end_sec: float
    speaker_key: str
    text: str
    language: str | None
    avg_logprob: float
    no_speech_prob: float

    def to_dict(self) -> dict:
        return {
            "idx": self.idx,
            "start_sec": round(self.start_sec, 3),
            "end_sec": round(self.end_sec, 3),
            "speaker_key": self.speaker_key,
            "text": self.text,
            "language": self.language,
            "avg_logprob": round(self.avg_logprob, 4),
            "no_speech_prob": round(self.no_speech_prob, 4),
        }


def _speaker_for(word: Word, turns: list[SpeakerTurn]) -> str:
    """Говорящий, чей интервал сильнее всего пересекается со словом.

    Разметка говорящих не покрывает запись сплошь: между интервалами остаются
    зазоры, и попавшие в них слова иначе оказались бы «ничьими», разрывая фразу
    на отдельные слова. Поэтому для таких слов берётся ближайший по времени
    говорящий — это заметно вернее, чем плодить пустые реплики.
    """
    best_label, best_overlap = None, 0.0
    nearest_label, nearest_distance = UNKNOWN_SPEAKER, float("inf")

    for turn in turns:
        if turn.end <= word.start:
            distance = word.start - turn.end
        elif turn.start >= word.end:
            distance = turn.start - word.end
        else:
            overlap = min(turn.end, word.end) - max(turn.start, word.start)
            if overlap > best_overlap:
                best_label, best_overlap = turn.speaker, overlap
            continue
        if distance < nearest_distance:
            nearest_label, nearest_distance = turn.speaker, distance

    return best_label if best_label is not None else nearest_label


def build_segments(asr: AsrResult, turns: list[SpeakerTurn]) -> list[Segment]:
    turns = sorted(turns, key=lambda t: t.start)
    segments: list[Segment] = []

    for seg in asr.segments:
        if not seg.text:
            continue

        # Без диаризации или без пословных таймкодов оставляем сегмент whisper как есть.
        if not turns or not seg.words:
            segments.append(
                Segment(
                    idx=len(segments),
                    start_sec=seg.start,
                    end_sec=seg.end,
                    speaker_key=UNKNOWN_SPEAKER if not turns else _fallback_speaker(seg, turns),
                    text=seg.text,
                    language=seg.language,
                    avg_logprob=seg.avg_logprob,
                    no_speech_prob=seg.no_speech_prob,
                )
            )
            continue

        # Внутри одного сегмента whisper говорящий может смениться — режем по словам.
        current: list[Word] = []
        current_speaker: str | None = None

        def flush() -> None:
            nonlocal current, current_speaker
            if not current or current_speaker is None:
                return
            text = "".join(w.text for w in current).strip()
            if text:
                segments.append(
                    Segment(
                        idx=len(segments),
                        start_sec=current[0].start,
                        end_sec=current[-1].end,
                        speaker_key=current_speaker,
                        text=text,
                        language=seg.language,
                        avg_logprob=seg.avg_logprob,
                        no_speech_prob=seg.no_speech_prob,
                    )
                )
            current = []

        for word in seg.words:
            speaker = _speaker_for(word, turns)
            gap = word.start - current[-1].end if current else 0.0
            if current_speaker is not None and (speaker != current_speaker or gap > TURN_GAP_SEC):
                flush()
            current_speaker = speaker
            current.append(word)
        flush()

    return _merge_adjacent(segments)


def _fallback_speaker(seg, turns: list[SpeakerTurn]) -> str:
    """Говорящий для сегмента без пословных таймкодов — по пересечению целиком."""
    pseudo = Word(start=seg.start, end=seg.end, text=seg.text)
    return _speaker_for(pseudo, turns)


def _merge_adjacent(segments: list[Segment]) -> list[Segment]:
    """Склеивает подряд идущие куски одного говорящего в цельную реплику."""
    merged: list[Segment] = []
    for seg in segments:
        prev = merged[-1] if merged else None
        if (
            prev
            and prev.speaker_key == seg.speaker_key
            and seg.start_sec - prev.end_sec <= TURN_GAP_SEC
        ):
            prev.text = f"{prev.text} {seg.text}".strip()
            prev.end_sec = seg.end_sec
            continue
        seg.idx = len(merged)
        merged.append(seg)
    return merged


def speaker_stats(segments: list[Segment], role_map: dict[str, str] | None = None) -> list[dict]:
    """Сводка по говорящим с ролью каждого.

    Если передана карта ролей по голосу (`role_map`), роль берётся из неё и
    считается подтверждённой. Иначе используется запасная эвристика «в уроке один
    на один преподаватель обычно говорит больше», и роль помечается неподтверждённой —
    перед обучением её нужно проверить, иначе есть риск учить бота на репликах ученика.
    """
    role_map = role_map or {}
    totals: dict[str, dict] = {}
    for seg in segments:
        entry = totals.setdefault(seg.speaker_key, {"talk_time_sec": 0.0, "segments": 0, "chars": 0})
        entry["talk_time_sec"] += seg.end_sec - seg.start_sec
        entry["segments"] += 1
        entry["chars"] += len(seg.text)

    ranked = sorted(totals.items(), key=lambda kv: kv[1]["talk_time_sec"], reverse=True)
    # Нераспознанные обрывки не должны мешать понять, что участников двое.
    real_speakers = sum(1 for key in totals if key != UNKNOWN_SPEAKER)
    result = []
    for position, (speaker_key, data) in enumerate(ranked):
        if speaker_key in role_map:
            role, confirmed = role_map[speaker_key], True
        elif real_speakers == 2 and speaker_key != UNKNOWN_SPEAKER:
            role, confirmed = ("teacher" if position == 0 else "student"), False
        else:
            role, confirmed = "unknown", False
        result.append(
            {
                "speaker_key": speaker_key,
                "role_guess": role,
                "role_confirmed": confirmed,
                "talk_time_sec": round(data["talk_time_sec"], 1),
                "segments": data["segments"],
                "chars": data["chars"],
            }
        )
    return result


def to_plain_text(segments: list[Segment], speakers: list[dict]) -> str:
    """Читаемая версия для быстрой проверки глазами."""
    roles = {s["speaker_key"]: s["role_guess"] for s in speakers}
    lines = []
    for seg in segments:
        minutes, seconds = divmod(int(seg.start_sec), 60)
        role = roles.get(seg.speaker_key, "unknown")
        label = f"{seg.speaker_key}/{role}" if role != "unknown" else seg.speaker_key
        lines.append(f"[{minutes:02d}:{seconds:02d}] {label}: {seg.text}")
    return "\n".join(lines)
