"""Safe parsing of optional FFmpeg audio filter arguments."""

import pytest

from gigaam_app.audio import parse_ffmpeg_args


@pytest.mark.parametrize("value", [None, "", "   "])
def test_empty_filter_is_disabled(value):
    assert parse_ffmpeg_args(value) == []


def test_filter_is_passed_as_an_argument_without_shell_expansion():
    assert parse_ffmpeg_args('-af "highpass=f=80,afftdn=nf=-25"') == [
        "-af", "highpass=f=80,afftdn=nf=-25"
    ]
    assert parse_ffmpeg_args("-filter:a=anull") == ["-filter:a", "anull"]


@pytest.mark.parametrize("value", [
    "-i input.wav",
    "-af anull -ar 8000",
    "-map 0:a",
    "-y output.wav",
    "-af",
    '-af "unterminated',
])
def test_only_one_complete_audio_filter_is_allowed(value):
    with pytest.raises(ValueError):
        parse_ffmpeg_args(value)


def test_nul_character_is_rejected():
    with pytest.raises(ValueError):
        parse_ffmpeg_args("-af " + chr(0))


def test_filter_has_a_reasonable_length_limit():
    with pytest.raises(ValueError, match="500 characters"):
        parse_ffmpeg_args("-af " + "a" * 510)
