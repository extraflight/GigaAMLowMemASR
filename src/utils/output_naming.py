"""
Единый источник правды для имён выходных файлов транскрибации.

И процессор (который пишет файлы), и API (который их читает/отдаёт) должны
использовать эти функции, чтобы соглашение об именах не дублировалось и не
рассинхронизировалось (раньше суффикс _timecodes и срез [:-10] хардкодились
в 4+ местах).
"""

import os
import unicodedata
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

# Ключ формата -> (суффикс имени, расширение)
FORMAT_SUFFIX = {
    "txt": ("", "txt"),
    "txt_timecodes": ("_timecodes", "txt"),
    "txt_diarize": ("_diarize", "txt"),
    "txt_diarize_timecodes": ("_diarize_timecodes", "txt"),
    "md": ("", "md"),
    "srt": ("", "srt"),
    "vtt": ("", "vtt"),
}


def output_filename(stem: str, fmt: str) -> str:
    """Имя выходного файла для базового имени stem и формата fmt."""
    if fmt not in FORMAT_SUFFIX:
        raise ValueError(f"Неизвестный формат вывода: {fmt}")
    suffix, ext = FORMAT_SUFFIX[fmt]
    return f"{stem}{suffix}.{ext}"


def output_path(output_dir, stem: str, fmt: str) -> str:
    """Полный путь к выходному файлу."""
    return os.path.join(str(output_dir), output_filename(stem, fmt))


def next_available_output_stem(
    output_dir: str | os.PathLike[str], stem: str, formats: list[str]
) -> str:
    """Return a stem whose selected output files do not overwrite prior results."""
    candidate = stem
    suffix = 1
    while any(
        Path(output_path(output_dir, candidate, fmt)).exists() for fmt in formats
    ):
        candidate = f"{stem}_{suffix}"
        suffix += 1
    return candidate


def normalized_output_stem(path: str | os.PathLike[str]) -> str:
    """Normalize a media stem for collision checks across filesystems/locales."""
    stem = Path(path).stem
    decomposed = unicodedata.normalize("NFKD", stem)
    without_marks = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    return unicodedata.normalize("NFKC", without_marks).casefold()


def find_output_collisions(
    input_paths: list[str] | tuple[str, ...],
    output_dir: str | os.PathLike[str] | None,
) -> list[list[str]]:
    """Return groups that would write the same deterministic result names."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    shared_dir = os.path.abspath(os.fspath(output_dir)) if output_dir else None
    for raw_path in input_paths:
        path = os.path.abspath(os.fspath(raw_path))
        target_dir = shared_dir or os.path.dirname(path)
        key = (os.path.normcase(target_dir), normalized_output_stem(path))
        groups[key].append(os.fspath(raw_path))
    return [paths for paths in groups.values() if len(paths) > 1]


def find_result_file(result_dir, stem: str, fmt: str) -> Path | None:
    """Возвращает путь к существующему файлу результата нужного формата либо None.

    Имя детерминировано, поэтому достаточно прямой проверки существования —
    это корректно работает и с кириллицей в именах.
    """
    candidate = Path(result_dir) / output_filename(stem, fmt)
    return candidate if candidate.is_file() else None


@contextmanager
def reserve_output_stem(
    output_dir: str | os.PathLike[str], stem: str, formats: list[str]
):
    """Атомарно выбрать и зарезервировать свободный stem для записи."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    candidate = stem
    suffix = 1

    while True:
        lock_path = target_dir / f".{candidate}.gigaam.lock"
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            candidate = f"{stem}_{suffix}"
            suffix += 1
            continue

        if any(
            Path(output_path(target_dir, candidate, fmt)).exists() for fmt in formats
        ):
            lock_path.unlink(missing_ok=True)
            candidate = f"{stem}_{suffix}"
            suffix += 1
            continue

        try:
            yield candidate
        finally:
            lock_path.unlink(missing_ok=True)
        return
