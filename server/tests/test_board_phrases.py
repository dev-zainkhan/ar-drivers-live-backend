"""Sign board text -> spoken phrase (app/core/board_phrases.py), and the 25 s repeat rule."""
import time

import pytest

from app.core.board_phrases import normalise, spoken_phrase
from app.core.ocr import Board
from app.core.runtime import Runtime
from app.models.schemas import Settings


@pytest.mark.parametrize("text, phrase", [
    ("NO ENTRY", "No entry"),
    ("No Entry", "No entry"),
    ("DO NOT ENTER", "No entry"),
    ("SCHOOL ZONE", "School zone ahead, drive slow"),
    ("SCHOOL AHEAD · DRIVE SLOW", "School zone ahead, drive slow"),
    ("U TURN", "U-turn ahead"),
    ("U-TURN", "U-turn ahead"),
    ("NO U TURN", "No U-turn"),
    ("SPEED LIMIT 40", "Speed limit 40"),
    ("SPEED LIMIT · 60 KM/H", "Speed limit 60"),
    ("MAX SPEED 80", "Speed limit 80"),
    ("NO PARKING", "No parking"),
    ("ONE WAY", "One way"),
    ("STOP", "Stop"),
    ("BUS STOP", "Bus stop"),
    ("SPEED BREAKER AHEAD", "Speed breaker ahead"),
    ("ROAD WORK", "Road work ahead"),
    ("HOSPITAL", "Hospital ahead"),
])
def test_english_boards(text, phrase):
    assert spoken_phrase(text, "en") == phrase


@pytest.mark.parametrize("text, phrase", [
    ("داخلہ ممنوع", "No entry"),
    ("داخله ممنوع", "No entry"),  # Arabic "ه" read by OCR
    ("حد رفتار 40", "Speed limit 40"),
    ("حد رفتار ۴۰", "Speed limit 40"),  # Urdu digits
    ("سکول", "School zone ahead, drive slow"),
    ("یو ٹرن", "U-turn ahead"),
    ("پارکنگ ممنوع", "No parking"),
    ("یک طرفہ", "One way"),
    ("رکیے", "Stop"),
    ("آہستہ چلیں", "Slow down"),
    ("ہسپتال", "Hospital ahead"),
])
def test_urdu_boards(text, phrase):
    assert spoken_phrase(text, "ur") == phrase


def test_mixed_board_uses_both_tables():
    assert spoken_phrase("داخلہ ممنوع · NO ENTRY", "ur") == "No entry"
    assert spoken_phrase("SCHOOL · سکول", "en") == "School zone ahead, drive slow"


def test_unknown_boards_are_said_as_written():
    assert spoken_phrase("MODEL TOWN · LAHORE 12 KM", "en") == "Model Town, Lahore 12 km"
    assert spoken_phrase("Model Town", "en") == "Model Town"
    assert spoken_phrase("ماڈل ٹاؤن", "ur") == "Urdu sign board"


def test_whole_words_only():
    assert spoken_phrase("STOPWATCH REPAIR", "en") != "Stop"
    assert spoken_phrase("SCHOOLS ROAD", "en") != "School zone ahead, drive slow"


def test_normalise():
    assert normalise("Speed-Limit: ۴۰!") == "SPEED LIMIT 40"


def _runtime():
    rt = Runtime(Settings(), enable_detector=False)
    sent = []
    rt.broadcaster.publish_json = sent.append

    class Loop:
        def call_soon_threadsafe(self, fn, *a):
            fn(*a)

    rt.loop = Loop()
    return rt, sent


def test_board_message_carries_the_phrase():
    rt, sent = _runtime()
    rt.set_board(Board(text="NO ENTRY", lang="en", box=(0.1, 0.1, 0.4, 0.3), conf=0.8, t=time.time()))
    assert sent[0]["say"] == "No entry" and sent[0]["text"] == "NO ENTRY"


def test_same_board_not_repeated_within_25_seconds():
    assert Settings().board_repeat_s == 25
    rt, sent = _runtime()
    box = (0.1, 0.1, 0.4, 0.3)
    t0 = time.time()
    rt.set_board(Board(text="SCHOOL ZONE", lang="en", box=box, conf=0.8, t=t0))
    rt.set_board(Board(text="SCHOOL ZONE", lang="en", box=box, conf=0.8, t=t0 + 10))
    rt.set_board(Board(text="SCHOOL AHEAD", lang="en", box=box, conf=0.8, t=t0 + 20))  # other words, same phrase
    rt.set_board(Board(text="سکول", lang="ur", box=box, conf=0.8, t=t0 + 24))  # Urdu side of the same board
    assert len(sent) == 1
    rt.set_board(Board(text="SCHOOL ZONE", lang="en", box=box, conf=0.8, t=t0 + 26))  # 25 s passed
    assert len(sent) == 2
    rt.set_board(Board(text="NO ENTRY", lang="en", box=box, conf=0.8, t=t0 + 27))  # a new board at once
    assert [m["say"] for m in sent] == ["School zone ahead, drive slow"] * 2 + ["No entry"]


# --- OCR noise (item 3, 2026-12-09) ---------------------------------------------------------
from app.core.board_phrases import fix_ocr_letters, fuzzy_words, table_phrase  # noqa: E402


@pytest.mark.parametrize("text, phrase", [
    ("ST0P", "Stop"),  # zero read for O
    ("SL0W", "Slow down"),
    ("DRIVE · SL0W", "Slow down"),
    ("H0SPITAL", "Hospital ahead"),
    ("SCH00L ZONE", "School zone ahead, drive slow"),
    ("SPEED LIM|T 60", "Speed limit 60"),  # "|" read for I
    ("NO ENTR", "No entry"),  # last letter cut off
    ("NO ENTR · tfuck", "No entry"),
    ("MEN AT WDRK", "Road work ahead"),  # D read for O
    ("SLDW", "Slow down"),
])
def test_ocr_noise_is_cleaned(text, phrase):
    assert spoken_phrase(text, "en") == phrase


@pytest.mark.parametrize("text", [
    "TOP", "STOR", "STEP", "SHOP", "SLOT", "SNOW", "SHOW", "BLOW", "GLOW", "WORD", "LIFT", "BURN",
    "DONE", "TONE", "SPEND", "LOAD", "STORE", "TORN", "FORK", "HOTEL", "POLO", "ONE DAY SALE",
    "STOPWATCH REPAIR", "SCHOOLS ROAD", "HOSPITALITY", "MODEL TOWN", "1. FRONT VIEW · WINDSHIELD CAM",
])
def test_near_words_are_not_taken_for_signs(text):
    assert table_phrase(text, "en") is None


def test_digit_fix_leaves_numbers_alone():
    assert fix_ocr_letters("SPEED LIMIT 40") == "SPEED LIMIT 40"
    assert fix_ocr_letters("60KM") == "60KM"  # starts with a digit
    assert fix_ocr_letters("N5 A1") == "N5 A1"  # fewer than 3 letters
    assert fix_ocr_letters("ST0P SCH00L") == "STOP SCHOOL"


def test_fuzzy_can_be_switched_off():
    assert fuzzy_words("MEN AT WDRK", 0) == "MEN AT WDRK"
    assert table_phrase("MEN AT WDRK", "en", 0) is None
    assert spoken_phrase("MEN AT WDRK", "en", 0) == "Men At Wdrk"
    assert table_phrase("ST0P", "en", 0) == "Stop"  # the digit fix is not fuzzy and stays on


def test_urdu_is_not_fuzzy():
    assert spoken_phrase("داخلا ممنوع", "ur") == "Urdu sign board"


def test_urdu_board_with_english_lines_says_the_english():
    """2026-12-13, Islamabad photo: the voice said "Urdu sign board" although English was read."""
    from app.core.board_phrases import english_part

    text = "9th ایونیوا · 9th Avenue · زیرولوائنٹ"
    assert english_part(text) == "9th Avenue"  # "9th" alone is inside "9th Avenue"
    assert spoken_phrase(text, "ur") == "9th Avenue"
    assert spoken_phrase("زیرو پوائنٹ · Zero Point · Sectors I-10, I-11", "ur") == "Zero Point, Sectors I-10, I-11"
    assert spoken_phrase("ماڈل ٹاؤن", "ur") == "Urdu sign board"  # no English: as before
    board = "9th ایونیوا · 9th Avenue · Zero Point · Sectors · I-10, I-11"  # the photo, read from a video
    assert spoken_phrase(board, "ur") == "9th Avenue, Zero Point, Sectors, I-10, I-11"
