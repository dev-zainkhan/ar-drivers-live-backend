"""Same object found by both models -> one box (scheduler.merge_duplicates)."""
from app.core.detector import Detection
from app.core.scheduler import merge_duplicates

COCO_STOP = (0.224, 0.295, 0.309, 0.456)
OURS_STOP = (0.226, 0.300, 0.307, 0.452)  # IoU about 0.94, as on the clean test picture


def test_two_stop_sign_boxes_become_one():
    a = Detection("stop sign", 0.86, COCO_STOP)
    b = Detection("stop sign", 0.97, OURS_STOP)
    assert merge_duplicates([a, b], 0.5) == [b]


def test_label_of_the_weaker_box_is_kept():
    a = Detection("road sign", 0.95, COCO_STOP)
    b = Detection("road sign", 0.90, OURS_STOP, label="No entry")
    out = merge_duplicates([a, b], 0.5)
    assert len(out) == 1 and out[0].conf == 0.95 and out[0].label == "No entry"
    assert a.label is None  # inputs are not changed


def test_different_classes_or_apart_are_kept_in_order():
    car = Detection("car", 0.5, COCO_STOP)
    stop = Detection("stop sign", 0.9, OURS_STOP)
    other = Detection("stop sign", 0.6, (0.6, 0.3, 0.7, 0.45))
    assert merge_duplicates([car, stop, other], 0.5) == [car, stop, other]


def test_merge_off_at_one():
    a = Detection("stop sign", 0.86, COCO_STOP)
    b = Detection("stop sign", 0.97, OURS_STOP)
    assert merge_duplicates([a, b], 1.0) == [a, b]
