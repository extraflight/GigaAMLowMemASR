"""
Безопасная запись файлов: атомарная запись текста.

Атомарность достигается записью во временный файл в той же директории
с последующим os.replace() — на POSIX и Windows это атомарная операция,
поэтому падение/kill посреди записи не оставляет битый/усечённый файл.
"""

import os
import tempfile


def write_text_atomic(path: str | os.PathLike[str], text: str, *, encoding: str = "utf-8") -> None:
    """Атомарно записать текст: во временный файл рядом, затем os.replace.

    Прерванная запись (диск кончился, процесс убит) оставляет прежнее
    содержимое файла, а не обрезанный результат. Переводы строк — как у
    обычного open(..., "w"): на Windows транскрипты, как и раньше, с CRLF.
    """
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(suffix='.tmp', dir=directory)
    try:
        with os.fdopen(fd, 'w', encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        # Не оставляем временный файл при любой ошибке
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise