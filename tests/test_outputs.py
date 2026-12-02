"""Text, timestamped text, Markdown, SRT and JSON writers."""

import datetime
import json

import pytest

from gigaam_app.asr import Word
from gigaam_app.engine import Segment, Transcript
from gigaam_app.outputs import clock, ends_sentence, json_text, llm_text, markdown_escape, markdown_text, output_paths, plain_text, \
    srt_text, srt_words_text, subtitle_cues, timestamped_text, word_cues, write_outputs, bare_word, \
    without_punctuation


def make_transcript(source="talk.mp3"):
    first = [Word(0.5, 0.9, "Привет."), Word(1.0, 1.4, "Как"), Word(1.5, 1.9, "дела?")]
    # A 3 s pause inside the second segment forces a new subtitle cue.
    second = [Word(30.0, 30.4, "Хорошо"), Word(33.5, 34.0, "спасибо.")]
    return Transcript(source=str(source), model="RNNT", device="CPU", audio_seconds=40.0, segments=[
        Segment(0.2, 2.0, "Привет. Как дела?", first),
        Segment(29.8, 34.2, "", []),
        Segment(29.8, 34.2, "Хорошо спасибо.", second),
    ])


@pytest.mark.parametrize("seconds, separator, expected", [
    (0, ".", "00:00.000"),
    (61.2345, ".", "01:01.234"),
    (3725.5, ".", "01:02:05.500"),
    (5.0, ",", "00:00:05,000"),
    (59.9996, ".", "01:00.000"),  # rounding carries into the minutes
])
def test_clock(seconds, separator, expected):
    assert clock(seconds, separator) == expected


def test_plain_and_timestamped_skip_empty_segments():
    transcript = make_transcript()
    assert plain_text(transcript) == "Привет. Как дела?\nХорошо спасибо.\n"
    assert timestamped_text(transcript) == ("[00:00.200 - 00:02.000] Привет. Как дела?\n"
                                            "[00:29.800 - 00:34.200] Хорошо спасибо.\n")


def test_cues_split_at_long_pauses():
    assert subtitle_cues(make_transcript()) == [
        (0.5, 1.9, "Привет. Как дела?"), (30.0, 30.4, "Хорошо"), (33.5, 34.0, "спасибо.")]


def test_cues_split_after_a_sentence_end_once_the_cue_is_long_enough():
    words = [Word(0.0, 1.0, "Да."), Word(1.2, 1.4, "Нет."), Word(1.6, 2.0, "Может")]
    transcript = Transcript("x.wav", "RNNT", "CPU", segments=[Segment(0, 2, "Да. Нет. Может", words)])
    # "Да." alone is too short to stand as a cue; after "Нет." the cue is 1.4 s, then 2.0 s.
    assert subtitle_cues(transcript) == [(0.0, 1.4, "Да. Нет."), (1.6, 2.0, "Может")]


def test_cues_respect_length_limits():
    words = [Word(i * 0.5, i * 0.5 + 0.4, "слово") for i in range(60)]
    transcript = Transcript("x.wav", "RNNT", "CPU", segments=[Segment(0, 30, " ".join(["слово"] * 60), words)])
    for start, end, text in subtitle_cues(transcript):
        assert end - start <= 6.0 + 1e-9
        assert len(text) <= 84
    assert sum(len(text.split()) for _, _, text in subtitle_cues(transcript)) == 60


def test_srt_format():
    srt = srt_text(make_transcript())
    blocks = srt.split("\n\n")
    assert blocks[0] == "1\n00:00:00,500 --> 00:00:01,900\nПривет. Как дела?"
    assert srt.endswith("спасибо.\n")
    assert [block.splitlines()[0] for block in blocks] == [str(n) for n in range(1, len(blocks) + 1)]


def test_word_cues_hold_each_word_until_the_next():
    # Short gaps (< 1 s) are bridged: a word stays until the next one starts. Before the 3 s
    # pause "Хорошо" keeps its own end; the last word keeps its own end too.
    assert word_cues(make_transcript()) == [
        (500, 1000, "Привет."), (1000, 1500, "Как"), (1500, 1900, "дела?"),
        (30000, 30400, "Хорошо"), (33500, 34000, "спасибо.")]


def test_word_cues_minimum_time_and_no_overlaps():
    words = [Word(0.0, 0.05, "и"), Word(2.0, 2.02, "а"), Word(2.10, 2.30, "то"), Word(2.10, 2.20, "же"),
             Word(2.25, 2.40, "так"), Word(2.43, 2.50, "вот"), Word(2.60, 2.90, "всё")]
    transcript = Transcript("x.wav", "RNNT", "CPU", segments=[Segment(0, 3, "и а то же так вот всё", words)])
    cues = word_cues(transcript)
    # A lone short word before a long pause stays 0.3 s; equal starts share a cue; a word
    # whose end runs past the next start is cut there; "так" would last 0.18 s (cut at "вот"),
    # "вот" 0.17 s, both fine; a word shown under 80 ms would join the next one (below).
    assert cues == [(0, 300, "и"), (2000, 2100, "а"), (2100, 2250, "то же"), (2250, 2430, "так"),
                    (2430, 2600, "вот"), (2600, 2900, "всё")]
    for (start, end, _), (next_start, _, _) in zip(cues, cues[1:]):
        assert start < end <= next_start


def test_word_cues_join_a_word_shorter_than_two_frames_with_the_next():
    words = [Word(1.00, 1.03, "ну"), Word(1.05, 1.40, "да"), Word(1.50, 1.90, "конечно")]
    transcript = Transcript("x.wav", "RNNT", "CPU", segments=[Segment(1, 2, "ну да конечно", words)])
    cues = word_cues(transcript)
    assert cues == [(1000, 1500, "ну да"), (1500, 1900, "конечно")]
    for (start, end, _), (next_start, _, _) in zip(cues, cues[1:]):
        assert start < end <= next_start


def test_word_cues_line_without_word_times_and_no_speaker_names():
    transcript = Transcript("x.wav", "RNNT", "CPU", speakers=["Анна"], segments=[
        Segment(0.0, 2.0, "Набрано вручную", []),
        Segment(3.0, 4.0, "Да", [Word(3.0, 3.5, "Да", speaker=0)])])
    assert word_cues(transcript) == [(0, 2000, "Набрано вручную"), (3000, 3500, "Да")]


def test_srt_words_file_has_bom_and_windows_line_endings(tmp_path):
    written = write_outputs(make_transcript(tmp_path / "talk.mp4"), ["srt_words", "srt"])
    assert [path.name for path in written] == ["talk-transcript-words.srt", "talk-transcript.srt"]
    data = written[0].read_bytes()
    assert data.startswith(b"\xef\xbb\xbf1\r\n00:00:00,500 --> 00:00:01,000\r\n")
    assert b"\n" not in data.replace(b"\r\n", b"")
    assert data.decode("utf-8-sig").replace("\r\n", "\n") == srt_words_text(make_transcript())
    assert not written[1].read_bytes().startswith(b"\xef\xbb\xbf")  # the usual .srt is unchanged


def test_json_has_words_and_full_text():
    data = json.loads(json_text(make_transcript()))
    assert data["text"] == "Привет. Как дела?\nХорошо спасибо."
    assert data["segments"][0]["words"][0] == {"start": 0.5, "end": 0.9, "text": "Привет."}
    assert data["model"] == "RNNT" and data["audio_seconds"] == 40.0


DAY = datetime.date(2026, 11, 6)


def test_json_keeps_a_known_confidence_and_leaves_out_an_unknown_one():
    transcript = make_transcript()
    transcript.segments[0].words[1].confidence = 0.62
    words = json.loads(json_text(transcript))["segments"][0]["words"]
    assert words[1]["confidence"] == 0.62
    assert "confidence" not in words[0]


def test_json_leaves_out_the_windows_offers():
    transcript = make_transcript()
    transcript.suggestions_searched = True
    transcript.segments[0].words[0].suggestions = [{"models": ["CTC"], "count": 1, "words": [[0.5, 0.9, "Пока.", None]]}]
    data = json.loads(json_text(transcript))
    assert "suggestions_searched" not in data
    assert "suggestions" not in data["segments"][0]["words"][0]


def test_llm_text_marks_doubtful_words_before_their_punctuation():
    transcript = make_transcript()
    transcript.segments[0].words[0].confidence = 0.66   # "Привет." -> "Привет[?66%]."
    transcript.segments[0].words[2].confidence = 0.97   # at the threshold: not marked
    transcript.segments[2].words[0].confidence = 0.5
    text = llm_text(transcript)
    lines = text.splitlines()
    assert "слово[?66%]" in lines[0] and "GigaAM v3 RNNT" in lines[0]
    assert "ошибки возможны и в неотмеченных словах" in lines[0]
    assert lines[1] == "Отмечено слов: 2 из 5."
    assert lines[3:] == ["Привет[?66%]. Как дела?", "Хорошо[?50%] спасибо."]
    assert llm_text(transcript, doubt_below=0.6).splitlines()[3] == "Привет. Как дела?"


def test_llm_text_gives_both_versions_where_another_model_heard_otherwise():
    transcript = make_transcript()
    words = transcript.segments[0].words              # "Привет." "Как" "дела?"
    words[1].confidence = 0.6
    words[1].suggestions = [{"models": ["Whisper"], "count": 2,
                             "words": [[0.0, 0.5, "Как", None], [0.5, 1.0, "дела?", None]]},
                            {"models": ["CTC", "Whisper"], "count": 1, "words": [[0.0, 0.5, "Каг", None]]}]
    lines = llm_text(transcript).splitlines()
    assert "даны в нескольких версиях" in lines[1] and "GigaAM v3 RNNT" in lines[1]
    assert lines[2] == "Отмечено слов: 1 из 5. Мест с разными версиями: 1."
    # A shorter offer keeps the rest of the span, so every version covers the same words.
    assert lines[4] == ("Привет. {GigaAM v3 RNNT: Как[?60%] дела? | Whisper large-v3-turbo (q5_0): Как дела? | "
                        "GigaAM v3 CTC, Whisper large-v3-turbo (q5_0): Каг дела?}")
    assert "версиях" not in llm_text(make_transcript())  # no offers: no note


def test_llm_file_uses_the_given_threshold(tmp_path):
    transcript = make_transcript(tmp_path / "talk.mp3")
    transcript.segments[0].words[1].confidence = 0.9
    [path] = write_outputs(transcript, ["llm"], doubt_below=0.95)
    assert path.name == "talk-transcript-llm.txt"
    assert "Как[?90%] дела?" in path.read_text(encoding="utf-8")
    [path] = write_outputs(transcript, ["llm"], doubt_below=0.8)
    assert "Как дела?" in path.read_text(encoding="utf-8")


def test_markdown_layout():
    """Title, info line, then one section per minute or long pause (owner's choice, 2026-11-06)."""
    assert markdown_text(make_transcript(), today=DAY) == (
        "# talk.mp3\n\n"
        "*2026-11-06 · 0:40 · GigaAM v3 RNNT*\n\n"
        "## 00:00\n\nПривет. Как дела?\n\n"
        "## 00:29\n\nХорошо спасибо.\n")


@pytest.mark.parametrize("device, title", [
    ("CPU", "Whisper large-v3-turbo (q5_0)"),
    ("CPU (faster-whisper)", "Whisper large-v3-turbo (faster-whisper int8)"),
])
def test_whisper_files_name_the_model_that_read_them(device, title):
    """Whisper's text read by faster-whisper keeps the key "Whisper" (plan 08 C5), but the
    Markdown header and the text for an AI name its model (owner 2026-11-12)."""
    transcript = make_transcript()
    transcript.model, transcript.device = "Whisper", device
    assert f"*2026-11-06 · 0:40 · {title}*" in markdown_text(transcript, today=DAY)
    assert llm_text(transcript).startswith(f"Автоматическая расшифровка речи (модель {title}).")


def test_markdown_sections_join_segments_until_a_minute_or_a_long_pause():
    segments = [Segment(0, 20, "Один."), Segment(21, 50, "Два."), Segment(51, 70, "Три."),
                Segment(71, 75, "Четыре."),            # 71 s after the section start: new section
                Segment(82, 90, "Пять."),              # 7 s pause but the section is only 11 s long
                Segment(96, 99, "Шесть.")]             # 6 s pause after 25 s of section: new section
    text = markdown_text(Transcript(source="a.wav", model="", device="", segments=segments), today=DAY)
    assert text == ("# a.wav\n\n*2026-11-06*\n\n## 00:00\n\nОдин. Два. Три.\n\n"
                    "## 01:11\n\nЧетыре. Пять.\n\n## 01:36\n\nШесть.\n")


def test_markdown_long_files_use_hours_in_every_heading():
    segments = [Segment(5, 8, "Начало."), Segment(3700, 3710, "Через час.")]
    text = markdown_text(Transcript(source="a.wav", model="CTC", device="", audio_seconds=3712.4,
                                    segments=segments), today=DAY)
    assert "*2026-11-06 · 1:01:52 · GigaAM v3 CTC*" in text
    assert "## 0:00:05\n" in text and "## 1:01:40\n" in text


@pytest.mark.parametrize("plain, escaped", [
    ("my_lecture.mp3", "my_lecture.mp3"),          # an underscore inside a word stays plain
    ("_draft_ notes", "\\_draft\\_ notes"),
    ("*x* [a](b) <b> a\\b `c`", "\\*x\\* \\[a\\](b) \\<b\\> a\\\\b \\`c\\`"),
    ("# hi", "\\# hi"),
    ("- dash", "\\- dash"),
    ("1. one", "1\\. one"),
    ("2024 год", "2024 год"),
])
def test_markdown_escape(plain, escaped):
    assert markdown_escape(plain) == escaped


def test_output_paths(tmp_path):
    paths = output_paths(tmp_path / "a" / "talk.final.mp3", ["txt", "timestamps", "md", "srt", "json"])
    assert {fmt: path.name for fmt, path in paths.items()} == {
        "txt": "talk.final-transcript.txt", "timestamps": "talk.final-transcript-timestamps.txt",
        "md": "talk.final-transcript.md", "srt": "talk.final-transcript.srt", "json": "talk.final-transcript.json"}
    assert all(path.parent == tmp_path / "a" for path in paths.values())
    assert output_paths("x.wav", ["txt"], tmp_path / "out")["txt"] == tmp_path / "out" / "x-transcript.txt"


def test_write_outputs_creates_files_without_leftovers(tmp_path):
    source = tmp_path / "talk.mp3"
    source.write_bytes(b"not really audio")
    written = write_outputs(make_transcript(source), ["txt", "srt"], tmp_path / "out")
    assert [path.name for path in written] == ["talk-transcript.txt", "talk-transcript.srt"]
    assert (tmp_path / "out" / "talk-transcript.txt").read_bytes() == \
        "Привет. Как дела?\nХорошо спасибо.\n".encode("utf-8")
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == \
        ["talk-transcript.srt", "talk-transcript.txt"]


# ------------------------------------------- subtitles without punctuation (owner 2026-11-28)

@pytest.mark.parametrize("word, bare", [
    ("работа,", "работа"), ("дела?", "дела"), ("Привет.", "Привет"), ("«так»", "так"),
    ("(ну)", "ну"), ("—", ""), ("-", ""), ("...", ""), ("слово…", "слово"),
    ("что-нибудь", "что-нибудь"), ("поло-", "поло"), ("don't", "don't"), ("'quoted'", "quoted"),
    ("2,5", "2,5"), ("10:30.", "10:30"), ("3.14,", "3.14"), ("50%", "50%"), ("C#", "C#"), ("TCP/IP", "TCP/IP"),
])
def test_bare_word(word, bare):
    assert bare_word(word) == bare


def test_without_punctuation_drops_words_that_were_only_marks():
    assert without_punctuation("Ну — это, наверное, всё...") == "Ну это наверное всё"


def test_subtitles_without_punctuation_keep_capitals_cue_breaks_and_speaker_names():
    assert [text for _, _, text in subtitle_cues(spoken_transcript(), punctuation=False)] == \
        ["Анна: Привет Как дела", "Говорящий 2: Хорошо", "Анна: А у тебя", "Тоже"]
    # The cues break where the punctuated ones do.
    assert [cue[:2] for cue in subtitle_cues(spoken_transcript(), punctuation=False)] == \
        [cue[:2] for cue in subtitle_cues(spoken_transcript())]


def test_running_subtitles_without_punctuation_skip_a_lone_dash():
    words = [Word(0.0, 0.4, "Да,"), Word(0.5, 0.6, "—"), Word(0.7, 1.0, "конечно.")]
    transcript = Transcript("x.wav", "RNNT", "CPU", segments=[Segment(0, 1, "Да, — конечно.", words)])
    assert word_cues(transcript, punctuation=False) == [(0, 700, "Да"), (700, 1000, "конечно")]
    assert [text for _, _, text in word_cues(transcript)] == ["Да,", "—", "конечно."]


def test_write_outputs_leaves_punctuation_out_of_subtitles_only(tmp_path):
    source = tmp_path / "talk.mp3"
    source.write_bytes(b"not really audio")
    write_outputs(make_transcript(source), ["txt", "srt", "srt_words"], tmp_path, subtitles_without_punctuation=True)
    assert (tmp_path / "talk-transcript.txt").read_text(encoding="utf-8") == "Привет. Как дела?\nХорошо спасибо.\n"
    srt = (tmp_path / "talk-transcript.srt").read_text(encoding="utf-8")
    words = (tmp_path / "talk-transcript-words.srt").read_text(encoding="utf-8-sig")
    assert "\nПривет Как дела\n" in srt and "?" not in srt and "спасибо\n" in srt
    assert "\nПривет\n" in words and "\nдела\n" in words and "?" not in words
    # Off by default: the subtitles keep their punctuation.
    write_outputs(make_transcript(source), ["srt"], tmp_path / "default")
    assert "Привет. Как дела?" in (tmp_path / "default" / "talk-transcript.srt").read_text(encoding="utf-8")


# ---------------------------------------------------------------------- speaker names (plan 07)

def spoken_transcript():
    """Anna asks, Boris answers inside the same line, then Anna again in the next line."""
    first = [Word(0.5, 0.9, "Привет.", speaker=0), Word(1.0, 1.4, "Как", speaker=0),
             Word(1.5, 1.9, "дела?", speaker=0), Word(2.5, 3.0, "Хорошо.", speaker=1)]
    second = [Word(30.0, 30.4, "А", speaker=0), Word(30.5, 31.0, "у", speaker=None),  # typed by hand
              Word(31.1, 31.6, "тебя?", speaker=0)]
    third = [Word(32.0, 32.5, "Тоже.", speaker=0)]
    return Transcript(source="talk.mp3", model="RNNT", device="CPU", audio_seconds=40.0,
                      speakers=["Анна", "Говорящий 2"], segments=[
                          Segment(0.2, 3.1, "Привет. Как дела? Хорошо.", first),
                          Segment(29.8, 31.8, "А у тебя?", second),
                          Segment(31.9, 32.6, "Тоже.", third)])


def test_plain_text_starts_each_turn_with_the_name():
    assert plain_text(spoken_transcript()) == ("Анна: Привет. Как дела?\n\nГоворящий 2: Хорошо.\n\n"
                                               "Анна: А у тебя?\nТоже.\n")


def test_timestamped_text_names_the_speaker_on_every_line():
    assert timestamped_text(spoken_transcript()) == (
        "[00:00.200 - 00:01.900] Анна: Привет. Как дела?\n"
        "[00:02.500 - 00:03.100] Говорящий 2: Хорошо.\n"
        "[00:29.800 - 00:31.800] Анна: А у тебя?\n"
        "[00:31.900 - 00:32.600] Анна: Тоже.\n")


def test_subtitles_never_mix_speakers_and_name_the_turn():
    cues = [text for _, _, text in subtitle_cues(spoken_transcript())]
    assert cues == ["Анна: Привет. Как дела?", "Говорящий 2: Хорошо.", "Анна: А у тебя?", "Тоже."]


def test_markdown_paragraph_per_turn_with_the_name_in_bold():
    text = markdown_text(spoken_transcript(), today=DAY)
    assert text.endswith("## 00:00\n\n**Анна:** Привет. Как дела?\n\n**Говорящий 2:** Хорошо.\n\n"
                         "## 00:29\n\n**Анна:** А у тебя? Тоже.\n")


def test_llm_text_names_speakers_and_says_they_may_be_wrong():
    text = llm_text(spoken_transcript())
    assert "Текст разделён по говорящим" in text
    assert text.endswith("Анна: Привет. Как дела?\n\nГоворящий 2: Хорошо.\n\nАнна: А у тебя?\nТоже.\n")


def test_json_keeps_names_and_word_speakers():
    data = json.loads(json_text(spoken_transcript()))
    assert data["speakers"] == ["Анна", "Говорящий 2"]
    assert [w.get("speaker") for w in data["segments"][1]["words"]] == [0, None, 0]


def test_voice_profile_similarity_is_written_and_kept_separate_in_json():
    transcript = spoken_transcript()
    transcript.speaker_similarities = [0.876, None]
    assert plain_text(transcript).startswith("Анна (сходство 88%): Привет.")
    assert "Анна (сходство 88%):" in timestamped_text(transcript)
    assert "**Анна (сходство 88%):**" in markdown_text(transcript, today=DAY)
    data = json.loads(json_text(transcript))
    assert data["speaker_similarities"] == [0.876, None]
    assert data["speakers"] == ["Анна", "Говорящий 2"]
    transcript.speaker_similarities = [None, None]
    assert "speaker_similarities" not in json.loads(json_text(transcript))


def test_without_speakers_nothing_changes():
    transcript = spoken_transcript()
    transcript.speakers = None
    assert plain_text(transcript) == "Привет. Как дела? Хорошо.\nА у тебя?\nТоже.\n"
    assert "Анна" not in markdown_text(transcript, today=DAY) + srt_text(transcript) + llm_text(transcript)


# ------------------------------------------------- lines cut mid-sentence (plan 07 G6)

def cut_transcript():
    """Sonya speaks, then Anna's turn starts inside the same line; her sentence is cut into
    the next line by a breath (owner's example, 2026-11-09), then a line after a full stop."""
    first = [Word(30.0, 30.5, "Меня", speaker=0), Word(30.6, 31.0, "зовут", speaker=0),
             Word(31.1, 31.5, "Соня.", speaker=0), Word(47.0, 47.5, "Мы", speaker=1),
             Word(47.6, 48.0, "показываем,", speaker=1), Word(48.1, 48.6, "могут", speaker=1)]
    second = [Word(55.0, 55.5, "Решить", speaker=1), Word(55.6, 56.0, "проблемы.", speaker=1)]
    third = [Word(58.0, 58.5, "Подкаст", speaker=1), Word(58.6, 59.0, "выходит.", speaker=1)]
    return Transcript(source="talk.mp3", model="RNNT", device="CPU", audio_seconds=60.0,
                      speakers=["Соня", "Анна"], segments=[
                          Segment(29.9, 48.7, "Меня зовут Соня. Мы показываем, могут", first),
                          Segment(54.9, 56.1, "Решить проблемы.", second),
                          Segment(57.9, 59.1, "Подкаст выходит.", third)])


@pytest.mark.parametrize("text, expected", [
    ("могут", False), ("проблем.", True), ("Да?", True), ("Ура!", True), ("ну...", True),
    ("«Да!»", True), ("(так.)", True), ("слово,", False), ("  конец.  ", True), ("", False),
])
def test_ends_sentence(text, expected):
    assert ends_sentence(text) is expected


def test_plain_text_joins_a_line_cut_mid_sentence():
    assert plain_text(cut_transcript()) == ("Соня: Меня зовут Соня.\n\n"
                                            "Анна: Мы показываем, могут Решить проблемы.\nПодкаст выходит.\n")


def test_llm_text_joins_a_line_cut_mid_sentence():
    assert llm_text(cut_transcript()).endswith(
        "Соня: Меня зовут Соня.\n\nАнна: Мы показываем, могут Решить проблемы.\nПодкаст выходит.\n")


def test_markdown_starts_no_section_in_the_middle_of_a_sentence():
    # Anna's turn after a 15 s pause starts a section (Sonya's sentence ended); the 6 s pause
    # before "Решить" would start one too, but there the sentence goes on.
    text = markdown_text(cut_transcript(), today=DAY)
    assert text.endswith("## 00:29\n\n**Соня:** Меня зовут Соня.\n\n## 00:47\n\n"
                         "**Анна:** Мы показываем, могут Решить проблемы. Подкаст выходит.\n")


def test_srt_and_timestamps_keep_each_line():
    transcript = cut_transcript()
    assert timestamped_text(transcript).splitlines()[2] == "[00:54.900 - 00:56.100] Анна: Решить проблемы."
    assert "Решить проблемы." in [text for _, _, text in subtitle_cues(transcript)]


def test_without_speakers_a_line_cut_mid_sentence_joins_too():
    # Owner 2026-11-09: "a line cut mid sentence should join in files without speakers too".
    transcript = cut_transcript()
    transcript.speakers = None
    assert plain_text(transcript) == "Меня зовут Соня. Мы показываем, могут Решить проблемы.\nПодкаст выходит.\n"
    assert llm_text(transcript).endswith("\nМеня зовут Соня. Мы показываем, могут Решить проблемы.\nПодкаст выходит.\n")
    assert markdown_text(transcript, today=DAY).endswith(
        "## 00:29\n\nМеня зовут Соня. Мы показываем, могут Решить проблемы. Подкаст выходит.\n")
    assert timestamped_text(transcript).splitlines()[1] == "[00:54.900 - 00:56.100] Решить проблемы."
