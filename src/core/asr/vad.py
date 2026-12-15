"""VAD-driven segmentation helpers (общие части long-form распознавания)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol


class VadSegmenter(Protocol):
    def segment_file(
        self,
        audio_path: str,
        *,
        audio_duration: float,
    ) -> list[tuple[float, float]]: ...


class VadUnavailableError(RuntimeError):
    """The VAD model could not be initialized in the current runtime."""


def merge_speech_regions(
    regions: Iterable[tuple[float, float]],
    *,
    audio_duration: float,
    max_duration: float = 22.0,
    min_duration: float = 15.0,
    strict_limit_duration: float = 30.0,
    new_chunk_threshold: float = 0.2,
) -> list[tuple[float, float]]:
    """Merge detected speech regions without inventing cuts inside speech.

    ``strict_limit_duration`` остаётся в сигнатуре для совместимости. Ограничение
    конкретного декодера применяется позже общим overlap-планировщиком, которому
    доступен сам waveform и поэтому можно выбрать тихую точку разреза.

    Выданные области никогда не перекрываются: VAD может отдавать куски с
    паддингом (onnx-asr расширяет каждый кусок на ``speech_pad`` в обе стороны),
    и такое перекрытие, пройдя дальше, ломает монотонность таймлайна ASR.
    """

    valid = sorted(
        (
            max(0.0, float(start)),
            min(float(audio_duration), float(end)),
        )
        for start, end in regions
        if float(end) > float(start)
    )
    valid = [(start, end) for start, end in valid if end > start]
    if not valid:
        return []

    boundaries: list[tuple[float, float]] = []

    _ = strict_limit_duration

    def append_boundary(start: float, end: float) -> None:
        boundaries.append((start, end))

    current_start = valid[0][0]
    current_end = valid[0][1]

    for start, end in valid[1:]:
        if end <= current_end:
            continue
        current_duration = current_end - current_start
        should_flush = current_duration > new_chunk_threshold and (
            current_duration + (end - current_end) > max_duration
            or current_duration > min_duration
        )
        if should_flush:
            append_boundary(current_start, current_end)
            # Речь из перекрытия уже отдана предыдущей областью: начинать новую
            # раньше её конца — значит выдать один и тот же кусок звука дважды.
            current_start = max(start, current_end)
        current_end = end

    if current_end - current_start > new_chunk_threshold:
        append_boundary(current_start, current_end)
    return boundaries
