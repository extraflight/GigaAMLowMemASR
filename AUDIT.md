# Аудит проекта GigaAMLowMemASR — Copy

Дата аудита: 2026-12-14. Аудит строго read-only: код, конфиги и зависимости не изменялись.

## 0. Состояние на момент аудита

- Коммит: `4ce467321f9c3232d99a8e0fa406d85550ee737c` («diarization tun»), ветка `main`, отстаёт от `origin/main` на 1 коммит.
- `git status --porcelain` — 34 строки: 31 изменённый файл, 2 удалённых (`src/core/devices.py`, `src/utils/torch_patch.py`), `tests/` не отслеживается (`??`). Всё рабочее дерево незакоммичено.
- Платформа: Windows, Python 3.12.4 (`.venv`), pwsh.
- Проверенные инструменты: pytest 9.2.0, ruff 0.17.7. Не установлены и НЕ добавлялись: pytest-cov/coverage, mypy, pyright, pip-audit (проверено по импортам и exe).

## 1. Назначение и точки входа

Проект — Telegram-бот для распознавания речи (ASR) с диаризацией спикеров, спроектированный под слабое железо: длинные записи режутся на части, ASR-модель загружается один раз, диаризационные ONNX-сессии подгружаются лениво. Цель — уложиться в 2.5 ГБ RAM без GPU.

- Единая точка входа: `bot.py` (единственный файл с `if __name__ == "__main__"`, строка 654).
- Поток обработки: Telegram/Telethon приём → `src/recognizer.py` (нарезка, последовательная обработка) → `src/core/processor.py` (конвертация → ASR → диаризация → экспорт) → отправка результата.
- Развёртывание: Dockerfile + docker-compose.yml (лимиты памяти под слабый VPS).

## 2. Карта модулей (LOC и зависимости)

Исходный код собственного проекта: **9484 строки** (53 файла / 8829 LOC в `src/` + `bot.py` 655 LOC). Каталог `src/gigaam` исключён из-под ruff/pytest (third-party); на диске его нет.

Крупнейшие модули (LOC):

| Модуль | LOC | Модуль | LOC |
|---|---|---|---|
| src/core/processor.py | 720 | src/core/asr/onnx_backend.py | 465 |
| src/core/audio_preprocessing.py | 704 | src/utils/audio_converter.py | 468 |
| src/core/asr/chunking.py | 550 | src/core/subtitles.py | 317 |
| src/recognizer.py | 475 | src/core/model_loader.py | 325 |
| src/core/diarization/clustering.py | 285 | src/core/diarization/mapping.py | 252 |
| src/core/formatters.py | 244 | src/core/diarization/onnx_embeddings.py | 243 |
| tests/test_processor_process_file.py | 514 | src/utils/data_paths.py | 223 |
| src/core/progress.py | 214 | остальное | … |

Ключевые зависимости между модулями (AST-анализ):

- `processor.py` зависит практически от всего `src/core` (asr/factory, asr/chunking, diarization/*, config, progress).
- `recognizer.py` зависит от processor.py и большинства модулей `src/core`.
- `src/core/diarization/onnx_backend.py` → clustering, mapping, onnx_embeddings, onnx_segmentation, reconstruction, model_preparation.
- `src/core/model_loader.py` → config, progress, runtime_options.
- `src/utils/*` — в основном листовые модули (нет внутренних зависимостей).
- `bot.py` → recognizer, config, utils.

## 3. Результаты проверок

| Проверка | Результат |
|---|---|
| pytest (тесты проекта, `testpaths = tests`) | **10 failed, 2 passed** (всего 12) |
| ruff check . | 17 ошибок (16 исправимы `--fix`, 1 — unsafe) |
| ruff format --check . | 40 файлов будут переформатированы, 15 уже отформатированы |
| pytest + coverage | **пропущено**: pytest-cov/coverage не установлены (`--cov` → unrecognized arguments) |
| mypy | **пропущено**: не установлен |
| pyright | **пропущено**: не установлен |
| pip-audit | **пропущено**: не установлен |

Установка недостающих инструментов не производилась (аудит read-only).

## 4. Проблемы

### P1. Все 10 тестов processor.py падают — тесты не соответствуют конструктору (высокая, воспроизведено)

Файлы: `tests/test_processor_process_file.py` (514 LOC, 10 сценариев), `src/core/processor.py:49-58`.

```python
# tests/test_processor_process_file.py:142-159 (helper make_processor)
def make_processor(...):
    ...
    processor = TranscriptionProcessor(
        device="cpu",
        model=None,
        onnx_model_path=None,
        vad_model_path=None,
        vad_parameters=None,
        max_segment_seconds=60.0,
        chunk_overlap_seconds=0.5,
    )
```

`TranscriptionProcessor.__init__()` (processor.py:49-58) не принимает параметр `device` — все 10 тестов падают с
`TypeError: TranscriptionProcessor.__init__() got an unexpected keyword argument 'device'`.
Сценарий провала: любой прогон `pytest` показывает красный конвейер; тесты не могут подтвердить работоспособность пайплайна. Это не «сломанный тест ради галочки» — тесты покрывают 10 ключевых сценариев `process_file`, но сейчас не выполняются.
Исправление (не выполнялось): привести helper `make_processor` к фактической сигнатуре `__init__` (использовать реальные пути моделей, убрать `device`) либо расширить конструктор.
Маркер: **воспроизведено** (`pytest -q`: `..FFFFFFFFFF`).

### P2. Ловушка DOCKER_MODE: свежий клон без `.env` молча входит в Docker-режим (высокая, видно по коду)

Файлы: `src/config.py:18`, `src/config.py:73-75`, `src/config.py:118-119`, `bot.py:208-213`, `.env.example`.

```python
# src/config.py:18
DOCKER_MODE = os.getenv("DOCKER_MODE", "1") == "1"   # default "1"
# src/config.py:73-75
if not DOCKER_MODE:
    load_env()      # .env читается только вне Docker
# src/config.py:118-119
STATS_FILE = None if DOCKER_MODE else ...
# bot.py:208-213
if not TELEGRAM_BOT_TOKEN:
    raise ValueError("TELEGRAM_BOT_TOKEN не установлен. Добавьте его в .env или в окружение.")
```

Сценарий провала: клон без `.env` → DOCKER_MODE=1 → `load_env()` пропускается → токен не найден → misleading-ошибка про `.env`, хотя `.env` не читался по причине режима. `.env.example` задаёт `DOCKER_MODE=0`, что запутывает ещё больше.
Исправление: дефолт `"0"` вне явного Docker-окружения или fail-fast с внятным сообщением о DOCKER_MODE.
Маркер: **видно по коду**.

### P3. Конфликт AUDIO_PREPROCESSING_MODE между Dockerfile и docker-compose (средняя, видно по коду)

Файлы: `Dockerfile:18`, `docker-compose.yml:10`.

```dockerfile
# Dockerfile:18
ENV AUDIO_PREPROCESSING_MODE=off
```

```yaml
# docker-compose.yml:10
- AUDIO_PREPROCESSING_MODE=auto
```

compose перекрывает значение образа. Сценарий: при запуске через compose очистка звука всегда включена (`auto`), тогда как «голый» образ из Dockerfile — `off`. Невозможно понять, какой режим реально действует, если rely на дефолты.
Исправление: выбрать одно значение (compose переопределяет — зафиксировать это в README или убрать из образа).
Маркер: **видно по коду**.

### P4. Нет CI (средняя, видно по коду)

Каталога `.github/` нет вовсе. Ни одного workflow-файла. Сценарий: изменения (включая уже сломанные тесты P1) попадают в ветку без автоматической проверки.
Исправление: минимальный workflow: ruff check + pytest на push/PR.
Маркер: **видно по коду**.

### P5. Dockerfile: контейнер под root, нет healthcheck (низкая, видно по коду)

Файлы: `Dockerfile`.

Нет `USER` (процесс в контейнере — root), нет `HEALTHCHECK`. Сценарий: компрометация контейнера = компрометация хоста (том `/data`, сессия Telethon); orchestrator не видит деградацию бота.
Исправление: `RUN adduser` + `USER`, `HEALTHCHECK CMD python -c ...` (проверка event loop / пинг).
Маркер: **видно по коду**.

### P6. Ruff: 17 ошибок линтера (низкая, воспроизведено)

Файлы: `src/core/asr/__init__.py:10`, `src/core/asr/factory.py:35`, `src/core/diarization/factory.py:27`, `src/core/diarization/names.py:18`, `src/core/model_preparation.py:16`, `src/utils/atomic_json.py:36` (W292 x6 — нет перевода строки в конце файла); `src/core/diarization/mapping.py:58,59,63,78,88` (W291/W293); `src/core/diarization_stage.py:73` (F541 — f-строка без плейсхолдеров), `src/core/diarization_stage.py:152` (F841 — `except Exception as e:`, `e` не используется); `tests/test_processor_process_file.py` (UP009, F401, I001).
Сценарий: код не проходит собственный линтер; часть исправима автоматически (`--fix`), 1 unsafe.
Исправление: `ruff check --fix` + ручная правка F541/F841 и тестов.
Маркер: **воспроизведено** (`ruff check .`).

### P7. Ruff format: 40 из 55 файлов не отформатированы (низкая, воспроизведено)

Сценарий: стиль кода не соответствует единому стандарту (`line-length 120` в pyproject). Любой будущий `ruff format` перепишет 40 файлов — огромный diff при следующем рефакторинге.
Исправление: прогнать `ruff format .` единым коммитом.
Маркер: **воспроизведено** (`ruff format --check .`: 40 files would be reformatted, 15 already formatted).

### P8. Мёртвый параметр `stats_manager` в processor.py (низкая, видно по коду)

Файлы: `src/core/processor.py:67` (`self.stats = stats_manager`), `src/recognizer.py:273` (передаётся `stats_manager=None`).

`self.stats` нигде не читается в processor.py. Сценарий: мёртвый код, который читатель вынужден анализировать; риск ложной надежды, что статистика собирается.
Исправление: удалить параметр/поле либо реализовать сбор статистики.
Маркер: **видно по коду**.

### P9. Устаревший docstring processor.py (низкая, видно по коду)

Файл: `src/core/processor.py:176` — документация `process_file` упоминает backend диаризации `pyannote` и `sortformer`, хотя в коде они удалены (ONNX-only, `normalize_diarization_backend` принимает только `"onnx"`). Сценарий: документация вводит в заблуждение.
Исправление: обновить docstring.
Маркер: **видно по коду**.

### P10. Широкий перехват исключений с глотанием ошибок (низкая, видно по коду)

Файлы: `bot.py` (9 блоков `except Exception:` + `except BaseException:` bot.py:617), `src/config.py:60`, по проекту 18 `except Exception:` в `src/`.

Сценарий: ошибка конфигурации/обработки глушится, пользователю уходит невнятное сообщение или тихий провал; диагностика затруднена.
Исправление: сузить типы исключений, логировать traceback на DEBUG, явные сообщения пользователю.
Маркер: **видно по коду**.

### P11. Зависимости: нижние границы вместо точных пинов (низкая, видно по коду)

Файлы: `requirements.txt`, `pyproject.toml` ([dependency-groups] dev).

10 зависимостей с `>=` (кроме `onnx-asr==0.12.0`). Сценарий: пересборка Docker-образа через месяцы подтянет новые мажорные версии → непредсказуемое поведение. Dev-зависимости (pytest, ruff) объявлены только в pyproject.toml; `requirements-dev.txt` нет.
Исправление: зафиксировать версии (pip-compile/uv) или добавить constraints-файл; вынести dev-зависимости в requirements-dev.txt.
Маркер: **видно по коду**.

### P12. Инструменты контроля качества отсутствуют (информационная, воспроизведено)

pytest-cov/coverage, mypy, pyright, pip-audit не установлены в окружение; в CI их нет (P4). Сценарий: типизация и известные уязвимости в зависимостях не контролируются; покрытие не измеряется.
Исправление: добавить в dev-группу и CI. (Установка в этом аудите не выполнялась.)
Маркер: **воспроизведено** (проверка импортов/exe).

## 5. Пять крупнейших функций (AST-измерение)

| # | Функция | Файл:строка | LOC |
|---|---|---|---|
| 1 | `_process_file` | src/core/processor.py:238 | 208 |
| 2 | `_cluster_valid` | src/core/diarization/clustering.py:51 | 164 |
| 3 | `_transcribe_longform_unlocked` | src/core/asr/onnx_backend.py:307 | 133 |
| 4 | `plan_audio_chunks` | src/core/asr/chunking.py:130 | 131 |
| 5 | `handle_diarization_choice` | bot.py:441 | 114 |

(6-е место для контекста: `recognizer.py:_process_file` 236 — 113 LOC.)

## 6. Три удачных решения

1. **Нарезка длинных записей на части + последовательная обработка** (chunking.py, recognizer.py): RAM не масштабируется с длительностью файла — ключевое свойство для 2.5 ГБ без GPU. Чанкируются по VAD-сегментам с перекрытием, склейка текста — по границам.
2. **Ленивая загрузка/выгрузка диаризационных ONNX-сессий** (model_loader.py, diarization_stage.py): ASR-модель живёт в памяти постоянно, тяжёлые диаризационные сессии создаются на запрос и выгружаются после — пиковый RSS под контролем.
3. **Адаптивный батч embeddings с уменьшением при нехватке памяти** (onnx_embeddings.py, DIARIZATION_EMBEDDING_BATCH): диаризация деградирует gracefully на слабом железе вместо OOM.

## 7. Что не проверялось и почему

- **Покрытие кода (coverage)**: pytest-cov/coverage не установлены, не добавлялись — пропуск по требованию read-only.
- **Статическая типизация (mypy/pyright)**: инструменты не установлены — пропуск.
- **Аудит зависимостей (pip-audit)**: не установлен; содержимое `.env` не раскрывалось (отмечено: `.env` в корне, `.gitignore:25`; `.dockerignore` исключает `.env`).
- **Безопасность кода в общем смысле** (кроме гигиенов .env/.session — в порядке): динамический анализ, fuzzing не проводились.
- **`src/gigaam/`** (third-party): исключён из-под ruff/pytest по конфигурации проекта; на диске отсутствует.
- **Реальная работа бота** (запуск с токеном, интеграция с Telegram): не выполнялась — недоступны учётные данные, аудит read-only.
- **Docker-сборка**: образ не собирался (требовалась бы сеть и ресурсы); проверены только Dockerfile/docker-compose.yml статически.
- **REPORT.md** (67 KB) — артефакт предыдущего отчёта, не аудит-документ; не анализировался.