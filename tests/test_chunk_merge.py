from src.chunk_merge import merge_chunks


def u(start, end, speaker, text):
    return {"boundaries": (start, end), "speaker": speaker, "transcription": text}


FIRST = [u(0, 50, "Спикер №1", "a"), u(72, 80, "Спикер №1", "b"), u(84, 95, "Спикер №2", "c")]


def texts(items):
    return [x["transcription"] for x in items]


def test_swapped_labels_and_no_duplicates():
    # вторая часть начинается с 70-й секунды, метки в ней переставлены
    second = [u(2, 10, "Спикер №2", "b"), u(14, 25, "Спикер №1", "c"), u(40, 50, "Спикер №2", "d")]
    merged, doubt = merge_chunks([(0, FIRST), (70, second)], overlap=30, num_speakers=2)
    assert texts(merged) == ["a", "b", "c", "d"]
    assert [x["speaker"] for x in merged] == ["Спикер №1", "Спикер №1", "Спикер №2", "Спикер №1"]
    assert not doubt


def test_elimination_when_one_speaker_silent_in_overlap():
    first = [u(0, 20, "Спикер №2", "x"), u(72, 95, "Спикер №1", "b")]
    second = [u(2, 25, "Спикер №2", "b"), u(40, 50, "Спикер №1", "d")]
    merged, doubt = merge_chunks([(0, first), (70, second)], overlap=30, num_speakers=2)
    assert merged[-1]["speaker"] == "Спикер №2"
    assert not doubt


def test_new_speaker_is_reported_as_uncertain():
    second = [u(2, 10, "Спикер №1", "b"), u(40, 50, "Спикер №2", "new")]
    merged, doubt = merge_chunks([(0, FIRST), (70, second)], overlap=30)
    assert merged[-1]["speaker"] == "Спикер №3"
    assert doubt


def test_without_diarization():
    a = [{"boundaries": (0, 50), "transcription": "a"}]
    b = [{"boundaries": (40, 50), "transcription": "d"}]
    merged, doubt = merge_chunks([(0, a), (70, b)], overlap=30)
    assert texts(merged) == ["a", "d"]
    assert not doubt


def test_single_part():
    merged, doubt = merge_chunks([(0, FIRST)], overlap=30)
    assert merged == FIRST
    assert not doubt


def test_long_turn_is_cut_by_words_without_loss_or_repeat():
    def turn(times, offset):
        words = [{"text": f"w{t}", "start": t - offset, "end": t - offset + 1} for t in times]
        return {
            "boundaries": (words[0]["start"], words[-1]["end"]),
            "speaker": "Спикер №1",
            "transcription": " ".join(w["text"] for w in words),
            "words": words,
        }

    first = turn(range(0, 100, 2), 0)
    second = turn(range(70, 140, 2), 70)
    merged, _ = merge_chunks([(0, [first]), (70, [second])], overlap=30, num_speakers=1)
    got = " ".join(x["transcription"] for x in merged).split()
    assert got == [f"w{t}" for t in range(0, 140, 2)]
    assert merged[-1]["words"][-1]["start"] == 138


def test_unknown_speaker_is_not_a_speaker():
    second = [u(2, 10, "Спикер №1", "b"), u(40, 50, "Неизвестный спикер", "?")]
    merged, doubt = merge_chunks([(0, FIRST), (70, second)], overlap=30, num_speakers=2)
    assert merged[-1]["speaker"] == "Неизвестный спикер"
    assert not doubt
