"""Road sign names: the board OCR read beats the sign model's guess (road_objects.apply_board)."""
from app.core.detector import Detection
from app.core.ocr import Board
from app.core.road_objects import apply_board, board_near_sign
from app.models.schemas import Settings

NOW = 1000.0
SIGN = (0.68, 0.15, 0.77, 0.30)  # the crossed-out car picture of a NO ENTRY sign
UNDER = (0.68, 0.30, 0.78, 0.35)  # the words "NO ENTRY" under it


def board(text, box=UNDER, t=NOW - 1):
    return Board(text=text, lang="en", box=box, conf=0.9, t=t)


def sign(conf, label="No left turn", box=SIGN):
    return Detection("road sign", conf, box, label=label)


def test_board_phrase_replaces_the_model_name():
    out = apply_board([sign(0.87)], board("NO ENTRY"), NOW, Settings())
    assert [d.label for d in out] == ["No entry"]


def test_board_text_inside_the_sign_counts():
    s = (0.68, 0.17, 0.77, 0.35)
    out = apply_board([sign(0.76, "Speed limit 130", s)], board("DRIVE · SLOW", (0.69, 0.21, 0.76, 0.31)), NOW, Settings())
    assert [d.label for d in out] == ["Slow down"]


def test_noisy_board_still_names_the_sign():
    out = apply_board([sign(0.87)], board("NO ENTR"), NOW, Settings())
    assert out[0].label == "No entry"


def test_without_a_board_only_sure_signs_keep_their_name():
    st = Settings()
    out = apply_board([sign(0.87), sign(0.95, "Give way", (0.1, 0.1, 0.2, 0.2))], None, NOW, st)
    assert [(d.label, d.conf) for d in out] == [("Give way", 0.95)]


def test_board_far_away_old_or_not_in_table_does_not_name_the_sign():
    st = Settings()
    far = board("NO ENTRY", (0.05, 0.1, 0.15, 0.15))
    old = board("NO ENTRY", t=NOW - st.board_sign_max_age_s - 1)
    place = board("MODEL TOWN")
    for b in (far, old, place):
        assert apply_board([sign(0.87)], b, NOW, st) == []  # 0.87 < 0.9 and no usable board
        assert apply_board([sign(0.93)], b, NOW, st)[0].label == "No left turn"


def test_other_detections_pass_and_inputs_are_not_changed():
    d = sign(0.87)
    car = Detection("car", 0.5, (0.4, 0.4, 0.5, 0.5))
    stop = Detection("stop sign", 0.7, SIGN)
    out = apply_board([d, car, stop], board("NO ENTRY"), NOW, Settings())
    assert out[1:] == [car, stop]
    assert d.label == "No left turn"  # the cached model result is not changed


def test_board_near_sign():
    assert board_near_sign(SIGN, UNDER)
    assert not board_near_sign(SIGN, (0.68, 0.60, 0.78, 0.65))


def test_sector_letters_read_as_bars_or_slashes_are_fixed():
    from app.core.ocr import fix_line

    assert fix_line("|-10,/-11") == "I-10, I-11"
    assert fix_line("Sectors l-8") == "Sectors I-8"
    assert fix_line("G-9, F-6") == "G-9, F-6"  # other sector letters are left alone
    assert fix_line("Lahore 12 km") == "Lahore 12 km"
