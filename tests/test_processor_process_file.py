# -*- coding: utf-8 -*-
"""Тесты TranscriptionProcessor.process_file: девять сценариев с заглушками.

Модель ASR, FFmpeg, предобработка и диаризация полностью заглушены:
сеть и тяжёлые зависимости не используются. Файлы создаются реальным
кодом экспорта — проверяем содержимое на диске.
"""

import os
import sys
import threading
import types

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.diarization.names import normalize_diarization_backend
from src.core.diarization_stage import DiarizationStageMixin
from src.core.processor import TranscriptionProcessor
from src.core.processing_support import DiarizationOutcome
from src.core.progress import coerce_progress

TEST_DIR = os.path.abspath(os.path.dirname(__file__))


# ---------------------------------------------------------------------------
# Заглушки тяжёлых зависимостей
# ---------------------------------------------------------------------------

class StubModel:
    """Заглушка модели: возвращает готовые реплики."""

    def transcribe_longform(self, path, progress_callback=None):
        """Возвращает две реплики с ключами formatters."""
        return [
            {
                "transcription": "привет",
                "boundaries": (0.0, 1.0),
            },
            {
                "transcription": "как дела",
                "boundaries": (1.0, 2.5),
                "speaker": "spk0",
            },
        ]


class StubModelLoader:
    """Заглушка ModelLoader: делегирует транскрипцию stub-модели."""

    def __init__(self, model):
        self.model = model

    def transcribe_longform(self, path, progress_callback=None, **kwargs):
        return self.model.transcribe_longform(path, progress_callback=progress_callback)


class StubConverter:
    """Заглушка AudioConverter: не вызывает FFmpeg."""

    def __init__(self):
        self.last_error = None

    def convert_to_wav(self, filepath, temp_dir, **extra):
        """Создаёт фиктивный WAV или возвращает None (сценарий 6)."""
        wav_path = os.path.join(temp_dir, "converted.wav")
        with open(wav_path, "wb") as handle:
            handle.write(b"RIFFfake")
        self.last_wav_path = wav_path
        return wav_path

    def fail(self, message):
        """Переводит конвертер в режим сбоя (сценарий 6)."""
        self.last_error = message

        def _none(*args, progress_callback=None, **kwargs):
            if progress_callback is not None:
                progress_callback(0.5)
            return None

        self.convert_to_wav = _none


class StubPreprocessor:
    """Заглушка предобработки: не фильтрует звук."""

    def __init__(self):
        self.calls = []

    def prepare(self, audio_path, temp_files_dir, mode=None):
        """Возвращает объект с путями как у реальной предобработки."""
        self.calls.append((audio_path, temp_files_dir, mode))
        prepared = types.SimpleNamespace(
            asr_path=audio_path,
            diarization_path=audio_path,
            temporary_paths=[],
        )
        prepared.report = types.SimpleNamespace(
            mode=mode or "off",
            decision=types.SimpleNamespace(action="none", reasons=()),
            applied=False,
            runtime_fallback=False,
            fallback_reason=None,
            to_dict=lambda: {"mode": mode or "off", "applied": False},
        )
        return prepared


def stub_diarization_outcome(utterances, applied, error=None):
    """Создаёт DiarizationOutcome для подмены _run_diarization."""
    return DiarizationOutcome(
        utterances=utterances,
        applied=applied,
        error=error,
        attempted=True,
    )


# ---------------------------------------------------------------------------
# Сборщик событий прогресса
# ---------------------------------------------------------------------------

class ProgressCollector:
    """Собирает нормализованные события прогресса."""

    def __init__(self):
        self.events = []

    def __call__(self, event):
        """Принимает одно событие ProgressEvent (нормализованное процессором)."""
        self.events.append(coerce_progress(event))

    def events_for(self, stage):
        """Возвращает события только указанного stages."""
        return [e for e in self.events if e.stage == stage]


# ---------------------------------------------------------------------------
# Фикстуры и фабрика процессора
# ---------------------------------------------------------------------------

@pytest.fixture()
def stub_model():
    """Заглушка модели ASR."""
    return StubModel()


@pytest.fixture()
def stub_converter():
    """Заглушка конвертера."""
    return StubConverter()


@pytest.fixture()
def stub_preprocessor():
    """Заглушка предобработки."""
    return StubPreprocessor()


def make_processor(tmp_path, stub_model, stub_converter, stub_preprocessor,
                   progress_callback=None):
    """Создаёт процессор с подменёнными тяжёлыми зависимостями."""
    processor = TranscriptionProcessor(
        StubModelLoader(stub_model),
        stats_manager=None,
        progress_callback=progress_callback,
    )
    # Подменяем тяжёлые зависимости на заглушки.
    processor.audio_converter = stub_converter
    processor.audio_preprocessor = stub_preprocessor
    return processor


@pytest.fixture()
def input_file(tmp_path):
    """Создаёт входной MP3-файл с фиктивными байтами."""
    path = tmp_path / "voice.mp3"
    path.write_bytes(b"ID3fakeaudiobytes")
    return str(path)


@pytest.fixture()
def output_dir(tmp_path):
    """Создаёт папку для результатов."""
    out = tmp_path / "results"
    out.mkdir()
    return str(out)


# ---------------------------------------------------------------------------
# Сценарий 1: успех и создание файлов
# ---------------------------------------------------------------------------

def test_process_file_success_creates_outputs(
    tmp_path, input_file, output_dir, stub_model, stub_converter, stub_preprocessor
):
    """Проверяет успех: result содержит все обязательные поля, файлы созданы."""
    processor = make_processor(tmp_path, stub_model, stub_converter, stub_preprocessor)

    result = processor.process_file(
        filepath=input_file,
        output_dir=output_dir,
        file_index=0,
        total_files=1,
        original_filename="voice.mp3",
        enable_diarization=False,
    )

    assert result["success"] is True
    assert result["cancelled"] is False
    assert result["error"] is None
    assert result["saved_files"] and len(result["saved_files"]) > 0

    # Проверяем, что txt-файл создан и содержит ожидаемый текст.
    txt_path = os.path.join(output_dir, "voice.txt")
    assert os.path.exists(txt_path)
    with open(txt_path, encoding="utf-8") as f:
        content = f.read()
    assert "привет" in content
    assert "как дела" in content


# ---------------------------------------------------------------------------
# Сценарий 2: backend из конфига, если не передан
# ---------------------------------------------------------------------------

def test_process_file_backend_from_config(
    tmp_path, input_file, output_dir, stub_model, stub_converter, stub_preprocessor
):
    """Проверяет: backend диаризации берётся из config.DIARIZATION_BACKEND."""
    processor = make_processor(tmp_path, stub_model, stub_converter, stub_preprocessor)

    # Processor не передаёт diarization_backend явно → должен взять из config.
    result = processor.process_file(
        filepath=input_file,
        output_dir=output_dir,
        file_index=0,
        total_files=1,
        enable_diarization=True,
        # diarization_backend не передан
    )

    assert result["success"] is True
    # Processor хранит выбранный backend в result["diarization"]["backend"]
    assert result["diarization"]["backend"] == normalize_diarization_backend(None)
    assert result["diarization"]["backend"] == "onnx"


# ---------------------------------------------------------------------------
# Сценарий 3: backend только в конструкторе
# ---------------------------------------------------------------------------

def test_process_file_backend_from_constructor(
    tmp_path, input_file, output_dir, stub_model, stub_converter, stub_preprocessor
):
    """Проверяет: backend задан только в конструкторе → процессор использует его."""
    processor = TranscriptionProcessor(
        StubModelLoader(stub_model),
        stats_manager=None,
        progress_callback=None,
        diarization_backend="onnx",
    )
    processor.audio_converter = stub_converter
    processor.audio_preprocessor = stub_preprocessor

    result = processor.process_file(
        filepath=input_file,
        output_dir=output_dir,
        file_index=0,
        total_files=1,
        enable_diarization=True,
    )

    assert result["success"] is True
    assert result["diarization"]["backend"] == "onnx"


# ---------------------------------------------------------------------------
# Сценарий 4: backend в process_file переопределяет конструктор
# ---------------------------------------------------------------------------

def test_process_file_backend_override_in_process(
    tmp_path, input_file, output_dir, stub_model, stub_converter, stub_preprocessor
):
    """Проверяет: backend, переданный в process_file, перекрывает конструктор."""
    processor = make_processor(tmp_path, stub_model, stub_converter, stub_preprocessor)

    result = processor.process_file(
        filepath=input_file,
        output_dir=output_dir,
        file_index=0,
        total_files=1,
        enable_diarization=True,
        diarization_backend="onnx",
    )

    assert result["success"] is True
    assert result["diarization"]["backend"] == "onnx"


# ---------------------------------------------------------------------------
# Сценарий 5: неизвестный backend → ошибка в result, без исключения
# ---------------------------------------------------------------------------

def test_process_file_unknown_backend_returns_error(
    tmp_path, input_file, output_dir, stub_model, stub_converter, stub_preprocessor
):
    """Проверяет: неизвестный backend возвращает success=False и error."""
    processor = make_processor(tmp_path, stub_model, stub_converter, stub_preprocessor)

    result = processor.process_file(
        filepath=input_file,
        output_dir=output_dir,
        file_index=0,
        total_files=1,
        enable_diarization=True,
        diarization_backend="invalid_backend",
    )

    assert result["success"] is False
    assert result["error"] is not None
    assert "Неизвестный backend" in result["error"] or "invalid_backend" in result["error"]


# ---------------------------------------------------------------------------
# Сценарий 6: конвертация возвращает None → success=False, прогресс < 100%
# ---------------------------------------------------------------------------

def test_process_file_conversion_failure(
    tmp_path, input_file, output_dir, stub_model, stub_converter, stub_preprocessor
):
    """Проверяет: конвертер вернул None → success=False, прогресс конвертации < 100%."""
    stub_converter.fail("FFmpeg не найден")
    collector = ProgressCollector()
    processor = make_processor(
        tmp_path, stub_model, stub_converter, stub_preprocessor,
        progress_callback=collector
    )

    result = processor.process_file(
        filepath=input_file,
        output_dir=output_dir,
        file_index=0,
        total_files=1,
    )

    assert result["success"] is False
    assert result["error"] is not None
    assert "FFmpeg" in result["error"] or "не удалось" in result["error"].lower()

    # Прогресс конвертации не достигает 100%.
    conv_events = collector.events_for("conversion")
    assert conv_events, "Должно быть хотя бы одно событие прогресса конвертации"
    assert all(e.file_progress < 1.0 for e in conv_events), \
        "Прогресс конвертации не должен достигать 100% при сбое"


# ---------------------------------------------------------------------------
# Сценарий 7: диаризация применена/не применена — проверяем имена файлов
# ---------------------------------------------------------------------------

def test_process_file_diarization_applied_creates_extra_files(
    tmp_path, input_file, output_dir, stub_model, stub_converter, stub_preprocessor,
    monkeypatch
):
    """Проверяет: диаризация применена → создаются дополнительные файлы."""
    # Подменяем _run_diarization: возвращает utterances с speaker и applied=True.
    diarized_utterances = [
        {
            "transcription": "реплика первого",
            "boundaries": (0.0, 1.0),
            "speaker": "speaker_1",
        },
        {
            "transcription": "реплика второго",
            "boundaries": (1.0, 2.5),
            "speaker": "speaker_2",
        },
    ]

    def fake_run_diarization(self, audio_path, utterances, *, requested,
                             num_speakers, speaker_names=None):
        """Подменяет реальный запуск диаризации."""
        return stub_diarization_outcome(diarized_utterances, applied=True)

    monkeypatch.setattr(
        DiarizationStageMixin, "_run_diarization", fake_run_diarization
    )

    processor = make_processor(tmp_path, stub_model, stub_converter, stub_preprocessor)

    result = processor.process_file(
        filepath=input_file,
        output_dir=output_dir,
        file_index=0,
        total_files=1,
        enable_diarization=True,
    )

    assert result["success"] is True
    assert result["diarization"]["applied"] is True

    # Проверяем, что создан txt с диаризацией.
    diarize_txt = os.path.join(output_dir, "voice_diarize.txt")
    assert os.path.exists(diarize_txt)
    with open(diarize_txt, encoding="utf-8") as f:
        content = f.read()
    assert "speaker_1" in content or "реплика первого" in content


def test_process_file_diarization_not_applied_no_extra_files(
    tmp_path, input_file, output_dir, stub_model, stub_converter, stub_preprocessor,
    monkeypatch
):
    """Проверяет: диаризация не применена → нет дополнительных файлов."""
    plain_utterances = [
        {
            "transcription": "обычная реплика",
            "boundaries": (0.0, 2.0),
        },
    ]

    def fake_run_diarization(self, audio_path, utterances, *, requested,
                             num_speakers, speaker_names=None):
        """Подменяет запуск диаризации: applied=False."""
        return stub_diarization_outcome(plain_utterances, applied=False)

    monkeypatch.setattr(
        DiarizationStageMixin, "_run_diarization", fake_run_diarization
    )

    processor = make_processor(tmp_path, stub_model, stub_converter, stub_preprocessor)

    result = processor.process_file(
        filepath=input_file,
        output_dir=output_dir,
        file_index=0,
        total_files=1,
        enable_diarization=True,
    )

    assert result["success"] is True
    assert result["diarization"]["applied"] is False

    # diarize_txt не должен быть создан.
    diarize_txt = os.path.join(output_dir, "voice_diarize.txt")
    assert not os.path.exists(diarize_txt)


# ---------------------------------------------------------------------------
# Сценарий 8: отмена → cancelled=True, результаты не сохранены
# ---------------------------------------------------------------------------

def test_process_file_cancelled(
    tmp_path, input_file, output_dir, stub_model, stub_converter, stub_preprocessor,
    monkeypatch
):
    """Проверяет: отмена во время обработки → cancelled=True, файлов нет."""
    from src.utils.cancellation import ProcessingCancelled

    call_count = {"n": 0}

    def cancel_after_convert(self, audio_path, utterances, *, requested,
                             num_speakers, speaker_names=None):
        """Бросает ProcessingCancelled при попытке диаризации."""
        raise ProcessingCancelled("Тест отмены")

    monkeypatch.setattr(
        DiarizationStageMixin, "_run_diarization", cancel_after_convert
    )

    processor = make_processor(tmp_path, stub_model, stub_converter, stub_preprocessor)

    result = processor.process_file(
        filepath=input_file,
        output_dir=output_dir,
        file_index=0,
        total_files=1,
        enable_diarization=True,
    )

    assert result["success"] is False
    assert result["cancelled"] is True
    assert "Тест отмены" in result["error"] or "отмен" in result["error"].lower()

    # Файлы не должны быть сохранены.
    output_files = [f for f in os.listdir(output_dir) if not f.startswith(".")]
    assert not output_files, f"Ожидалось, что выходная папка пуста, получено: {output_files}"


# ---------------------------------------------------------------------------
# Сценарий 9: ошибка транскрипции → success=False, error заполнен
# ---------------------------------------------------------------------------

def test_process_file_transcription_error(
    tmp_path, input_file, output_dir, stub_converter, stub_preprocessor,
    monkeypatch
):
    """Проверяет: ошибка во время транскрипции → success=False и error."""
    class FailingModel:
        """Модель, которая падает при транскрипции."""

        def transcribe_longform(self, path, progress_callback=None):
            """Бросает исключение."""
            raise RuntimeError("Модель упала")

    failing_model = FailingModel()
    processor = make_processor(
        tmp_path, failing_model, stub_converter, stub_preprocessor
    )

    result = processor.process_file(
        filepath=input_file,
        output_dir=output_dir,
        file_index=0,
        total_files=1,
    )

    assert result["success"] is False
    assert result["error"] is not None
    assert "Модель упала" in result["error"] or "распознавани" in result["error"].lower()
