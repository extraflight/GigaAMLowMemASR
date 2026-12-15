"""Контракты отмены и статусов подготовки моделей перед обработкой файлов."""

from __future__ import annotations

from enum import Enum


class PreparationState(str, Enum):
    DOWNLOADING = "downloading"
    LOADING = "loading"
    READY = "ready"
    CANCELLED = "cancelled"


class PreparationCancelled(RuntimeError):
    """Пользователь отменил подготовку до обработки первого файла."""