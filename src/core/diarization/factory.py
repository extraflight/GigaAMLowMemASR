"""Lazy diarization backend selection — ONNX only."""

from __future__ import annotations

from typing import Any


def create_diarization_backend(
    backend: str,
    *,
    provider: str = "auto",
    model_dir: str | None = None,
) -> Any:
    """Создать ONNX backend диаризации; тяжёлые зависимости импортируются лениво.

    Поддерживается только ONNX-пайплайн (pyannote-segmentation-3.0 + WeSpeaker).
    Не требует PyTorch и HF-токена.
    """
    if backend != "onnx":
        raise ValueError(f"Диаризация '{backend}' недоступна: поддерживается только 'onnx'")

    from .onnx_backend import OnnxDiarizationBackend  # noqa: PLC0415

    kwargs: dict[str, Any] = {"provider": provider}
    if model_dir is not None:
        kwargs["model_dir"] = model_dir
    return OnnxDiarizationBackend(**kwargs)