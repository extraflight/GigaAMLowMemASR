"""Фабрика ONNX-backend'а распознавания."""

from __future__ import annotations

from typing import Any

from ..runtime_options import validate_backend_name
from .onnx_backend import OnnxBackend


def create_backend(
    requested_backend: str,
    *,
    model_revision: str,
    onnx_provider: str = "auto",
    onnx_quantization: str | None = None,
    onnx_model_dir: str | None = None,
    onnx_vad_model: str = "silero",
) -> tuple[Any, str | None]:
    """Создаёт backend для указанного имени ("auto" → "onnx").

    Возвращает ``(backend, None)``; fallback в проекте не поддерживается.
    """
    validate_backend_name(requested_backend)  # бросает ValueError для неизвестных

    return (
        OnnxBackend(
            model=model_revision,
            provider=onnx_provider,
            quantization=onnx_quantization,
            model_dir=onnx_model_dir,
            vad_model=onnx_vad_model,
        ),
        None,
    )