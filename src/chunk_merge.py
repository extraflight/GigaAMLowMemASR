"""Склейка частей записи с перекрытием и согласование меток спикеров.

Чистые функции: без моделей, FFmpeg и файлов.
Реплика: {"boundaries": (начало, конец), "transcription": str, "speaker": "Спикер №1", "words": [...]}
Реплики со словами склеиваются по словам, чтобы длинная реплика не терялась.
"""

from __future__ import annotations

MIN_SHARED_SEC = 2.0  # меньше общего времени: совпадению не доверяем
EDGE_MARGIN_SEC = 3.0  # не резать у самого края части
UNKNOWN_SPEAKER = "Неизвестный спикер"  # как в diarization/mapping.py
SPEAKER_PREFIX = "Спикер №"


def _shift_word(word: dict, offset: float) -> dict:
    moved = dict(word)
    if "boundaries" in moved:
        moved["boundaries"] = (moved["boundaries"][0] + offset, moved["boundaries"][1] + offset)
    for name in ("start", "end"):
        if name in moved:
            moved[name] += offset
    return moved


def shift(utterances: list[dict], offset: float) -> list[dict]:
    """Копии реплик с временем от начала всей записи."""
    result = []
    for u in utterances:
        item = {**u, "boundaries": (u["boundaries"][0] + offset, u["boundaries"][1] + offset)}
        if "words" in u:
            item["words"] = [_shift_word(w, offset) for w in u["words"]]
        result.append(item)
    return result


def _word_value(word: dict, *names: str):
    for name in names:
        if name in word:
            return word[name]
    raise ValueError(f"Неизвестный формат слова, ключи: {sorted(word)}")


def _explode(utterances: list[dict], part: int) -> list[dict]:
    """Одна запись на слово. `_turn` помнит исходную реплику."""
    items = []
    for index, turn in enumerate(utterances):
        words = turn.get("words")
        if not words:
            items.append({**turn, "_turn": (part, index)})
            continue
        for word in words:
            if "boundaries" in word:
                start, end = word["boundaries"]
            else:
                start, end = _word_value(word, "start"), _word_value(word, "end")
            items.append(
                {
                    **turn,
                    "_turn": (part, index),
                    "boundaries": (start, end),
                    "transcription": _word_value(word, "text", "transcription", "word"),
                    "words": [word],
                }
            )
    return items


def _regroup(items: list[dict]) -> list[dict]:
    """Собрать слова обратно в исходные реплики (уже обрезанные по стыку)."""
    turns: list[dict] = []
    last = None
    for item in items:
        key = item.pop("_turn")
        if key == last and "words" in item:
            turn = turns[-1]
            turn["transcription"] += " " + item["transcription"].strip()
            turn["boundaries"] = (turn["boundaries"][0], item["boundaries"][1])
            turn["words"] = turn["words"] + item["words"]
        else:
            turns.append({**item, "transcription": item["transcription"].strip()})
        last = key
    return turns


def _shared(a: list[dict], b: list[dict], lo: float, hi: float) -> float:
    a = [x for x in a if x["boundaries"][1] > lo and x["boundaries"][0] < hi]
    b = [y for y in b if y["boundaries"][1] > lo and y["boundaries"][0] < hi]
    total = 0.0
    for x in a:
        for y in b:
            start = max(x["boundaries"][0], y["boundaries"][0], lo)
            end = min(x["boundaries"][1], y["boundaries"][1], hi)
            total += max(0.0, end - start)
    return total


def _labels(utterances: list[dict]) -> list[str]:
    return list(dict.fromkeys(
        u["speaker"] for u in utterances if u.get("speaker") not in (None, "", UNKNOWN_SPEAKER)
    ))


def match_speakers(
    previous: list[dict],
    current: list[dict],
    known: list[str],
    lo: float,
    hi: float,
    num_speakers: int | None = None,
) -> tuple[dict[str, str], bool]:
    """Вернуть ({метка части: общая метка}, есть_ли_неуверенность)."""
    local = _labels(current)
    if not known:
        return {name: name for name in local}, False

    score = {
        (name, g): _shared(
            [u for u in current if u.get("speaker") == name],
            [u for u in previous if u.get("speaker") == g],
            lo,
            hi,
        )
        for name in local
        for g in known
    }

    def best(i: int, used: frozenset) -> tuple[float, dict]:
        if i == len(local):
            return 0.0, {}
        result = best(i + 1, used)
        for g in known:
            value = score[(local[i], g)]
            if g in used or value < MIN_SHARED_SEC:
                continue
            total, mapping = best(i + 1, used | {g})
            if total + value > result[0]:
                result = total + value, {local[i]: g, **mapping}
        return result

    mapping = best(0, frozenset())[1]
    left = [name for name in local if name not in mapping]
    free = [g for g in known if g not in mapping.values()]

    # Число спикеров известно и неясной осталась одна пара: метод исключения.
    if num_speakers and len(known) == num_speakers and len(left) == 1 and len(free) == 1:
        mapping[left[0]] = free[0]
        return mapping, False

    uncertain = bool(left)
    for name in left:
        if num_speakers and len(known) >= num_speakers and free:
            mapping[name] = free.pop(0)
            continue
        taken = set(known) | set(mapping.values())
        number = 1
        while f"{SPEAKER_PREFIX}{number}" in taken:
            number += 1
        mapping[name] = f"{SPEAKER_PREFIX}{number}"
    return mapping, uncertain


def choose_cut(previous: list[dict], current: list[dict], lo: float, hi: float) -> float:
    """Точка склейки: середина самой длинной общей паузы внутри перекрытия."""
    if hi - lo > 2 * EDGE_MARGIN_SEC:
        lo, hi = lo + EDGE_MARGIN_SEC, hi - EDGE_MARGIN_SEC
    busy = sorted(
        (max(u["boundaries"][0], lo), min(u["boundaries"][1], hi))
        for u in previous + current
        if u["boundaries"][1] > lo and u["boundaries"][0] < hi
    )
    gaps, position = [], lo
    for start, end in busy:
        if start > position:
            gaps.append((position, start))
        position = max(position, end)
    if hi > position:
        gaps.append((position, hi))
    if not gaps:
        return (lo + hi) / 2
    start, end = max(gaps, key=lambda gap: gap[1] - gap[0])
    return (start + end) / 2


def _middle(utterance: dict) -> float:
    return sum(utterance["boundaries"]) / 2


def merge_chunks(
    parts: list[tuple[float, list[dict]]],
    overlap: float,
    num_speakers: int | None = None,
) -> tuple[list[dict], bool]:
    """parts: [(начало части в секундах, реплики с локальным временем), ...]."""
    merged: list[dict] = []
    previous: list[dict] = []
    known: list[str] = []
    uncertain = False

    for part, (start, utterances) in enumerate(parts):
        current = shift(_explode(utterances, part), start)
        mapping, doubt = match_speakers(
            previous, current, known, start, start + overlap, num_speakers
        )
        uncertain = uncertain or doubt
        for u in current:
            if u.get("speaker") in mapping:
                u["speaker"] = mapping[u["speaker"]]
        known = list(dict.fromkeys(known + _labels(current)))

        if merged and overlap > 0:
            cut = choose_cut(previous, current, start, start + overlap)
            merged = [u for u in merged if _middle(u) < cut]
            merged += [u for u in current if _middle(u) >= cut]
        else:
            merged += current
        previous = current

    return _regroup(merged), uncertain
