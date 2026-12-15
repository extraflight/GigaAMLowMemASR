from bot import TelegramSpeechBot


def test_auto_speaker_choice_keyboard_contains_auto_and_2_to_5():
    keyboard = TelegramSpeechBot._build_auto_speaker_keyboard(123)

    labels = [button.text for row in keyboard.inline_keyboard for button in row]
    callback_data = [
        button.callback_data for row in keyboard.inline_keyboard for button in row
    ]

    assert labels == ["Авто", "2", "3", "4", "5"]
    assert callback_data == [
        "diarization_auto:123:auto",
        "diarization_auto:123:2",
        "diarization_auto:123:3",
        "diarization_auto:123:4",
        "diarization_auto:123:5",
    ]


def test_parse_callback_data_extracts_speaker_count():
    parsed = TelegramSpeechBot._parse_callback_data("diarization_auto:123:auto")

    assert parsed == ("diarization_auto", 123, "auto")
