from pathlib import Path

import pytest

from src.utils.output_naming import reserve_output_stem


def test_reserve_output_stem_releases_lock_on_normal_exit(tmp_path: Path):
    with reserve_output_stem(tmp_path, "voice", ["txt"]) as stem:
        assert stem == "voice"
        assert (tmp_path / ".voice.gigaam.lock").exists()

    assert not (tmp_path / ".voice.gigaam.lock").exists()


def test_reserve_output_stem_releases_lock_for_empty_formats(tmp_path: Path):
    with reserve_output_stem(tmp_path, "voice", []) as stem:
        assert stem == "voice"
        assert (tmp_path / ".voice.gigaam.lock").exists()

    assert not (tmp_path / ".voice.gigaam.lock").exists()


def test_reserve_output_stem_releases_lock_on_exception(tmp_path: Path):
    with pytest.raises(RuntimeError, match="boom"):
        with reserve_output_stem(tmp_path, "voice", ["txt"]) as stem:
            assert stem == "voice"
            assert (tmp_path / ".voice.gigaam.lock").exists()
            raise RuntimeError("boom")

    assert not (tmp_path / ".voice.gigaam.lock").exists()
