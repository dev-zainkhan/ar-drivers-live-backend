"""Night vision for detection: dark pictures are found and brightened."""
import numpy as np

from app.core.night import brightness, enhance, is_dark


def test_dark_picture_is_found_and_brightened():
    img = np.full((360, 640, 3), 25, np.uint8)
    img[150:210, 280:360] = (40, 40, 60)  # a dim car
    assert is_dark(img, 70)
    out = enhance(img, 3.0, 1.8)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert brightness(out) > brightness(img) + 20


def test_day_picture_is_not_dark():
    assert not is_dark(np.full((360, 640, 3), 150, np.uint8), 70)
