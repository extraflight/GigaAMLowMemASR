from pathlib import Path

import pytest

from src.recognizer import Recognizer


class FakeProcessor:
    """Заглушка AudioProcessor: process_file создаёт файлы в tmp_path.

    Возвращает {"success": True, "saved_files": [...]}, если задан список
    имён файлов для создания, иначе {"success": False, "error": ...}.
    """

    def __init__(self, files_to_create: dict[str, str] | None = None):
        self.calls: list[dict] = []
        self.progress_callback = None
        self.files_to_create = files_to_create

    def process_file(self, **kwargs):
        self.calls.append(kwargs)
        if self.files_to_create is None:
            return {"success": False, "error": "boom", "saved_files": []}
        saved_files = []
        for name, content in self.files_to_create.items():
            p = Path(kwargs["output_dir"]) / name
            p.write_text(content, encoding="utf-8")
            saved_files.append(str(p))
        return {"success": True, "saved_files": saved_files}


def test_run_one_diarize_reads_diarize_file(tmp_path: Path):
    """diarize=True, есть _diarize.txt и обычный .txt — читается _diarize.txt."""
    processor = FakeProcessor(
        {
            "audio.txt": "обычный текст",
            "audio_diarize.txt": "текст с диаризацией",
        }
    )
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFFfake")

    result = Recognizer()._run_one(
        processor,
        str(audio),
        diarize=True,
        num_speakers=2,
        progress_callback=None,
    )

    assert result["success"] is True
    assert result["text"] == "текст с диаризацией"
    assert processor.calls[0]["output_formats"] == ["txt", "txt_diarize"]
    assert processor.calls[0]["enable_diarization"] is True
    # Все созданные файлы удалены в finally
    assert not (tmp_path / "audio.txt").exists()
    assert not (tmp_path / "audio_diarize.txt").exists()


def test_run_one_diarize_fallback_to_txt(tmp_path: Path):
    """diarize=True, но _diarize.txt нет — читается обычный .txt."""
    processor = FakeProcessor({"audio.txt": "обычный текст"})
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFFfake")

    result = Recognizer()._run_one(
        processor,
        str(audio),
        diarize=True,
        num_speakers=2,
        progress_callback=None,
    )

    assert result["success"] is True
    assert result["text"] == "обычный текст"
    assert processor.calls[0]["output_formats"] == ["txt", "txt_diarize"]
    assert not (tmp_path / "audio.txt").exists()


def test_run_one_without_diarize_requests_only_txt(tmp_path: Path):
    """diarize=False — output_formats == ["txt"], читается обычный .txt."""
    processor = FakeProcessor({"audio.txt": "текст без диаризации"})
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFFfake")

    result = Recognizer()._run_one(
        processor,
        str(audio),
        diarize=False,
        num_speakers=None,
        progress_callback=None,
    )

    assert result["success"] is True
    assert result["text"] == "текст без диаризации"
    assert processor.calls[0]["output_formats"] == ["txt"]
    assert processor.calls[0]["enable_diarization"] is False
    assert not (tmp_path / "audio.txt").exists()


def test_run_one_raises_on_failure(tmp_path: Path):
    """success=False — _run_one выбрасывает RuntimeError."""
    processor = FakeProcessor(files_to_create=None)
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFFfake")

    with pytest.raises(RuntimeError, match="boom"):
        Recognizer()._run_one(
            processor,
            str(audio),
            diarize=False,
            num_speakers=None,
            progress_callback=None,
        )


def test_run_one_deletes_only_saved_files(tmp_path: Path):
    """В finally удаляются только файлы из saved_files, посторонний файл цел."""
    processor = FakeProcessor({"audio.txt": "текст"})
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"RIFFfake")
    unrelated = tmp_path / "unrelated.txt"
    unrelated.write_text("не трогать", encoding="utf-8")

    Recognizer()._run_one(
        processor,
        str(audio),
        diarize=False,
        num_speakers=None,
        progress_callback=None,
    )

    assert not (tmp_path / "audio.txt").exists()
    assert unrelated.exists()
    assert unrelated.read_text(encoding="utf-8") == "не трогать"
    # Исходный аудиофайл и callback очищены
    assert audio.exists()
    assert processor.progress_callback is None
