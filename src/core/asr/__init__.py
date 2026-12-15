"""Публичные экспорты ASR-пакета."""

from .factory import create_backend
from .types import BackendCapabilities, TranscriptionSegment

__all__ = [
    "BackendCapabilities",
    "TranscriptionSegment",
    "create_backend",
]