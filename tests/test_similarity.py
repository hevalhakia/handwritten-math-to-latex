import pytest
from PIL import Image, ImageDraw

from src.verify.similarity import ncc_score, normalize_for_comparison, visual_score


def drawing(kind, size=(200, 80), width=3):
    img = Image.new("L", size, 255)
    d = ImageDraw.Draw(img)
    if kind == "fraction":
        d.line((20, 40, 180, 40), fill=0, width=width)
        d.ellipse((85, 8, 115, 32), outline=0, width=width)
        d.ellipse((85, 48, 115, 72), outline=0, width=width)
    else:
        d.line((20, 10, 60, 70), fill=0, width=width)
        d.ellipse((120, 10, 180, 70), outline=0, width=width)
    return img


@pytest.mark.parametrize("method", ["ncc", "ssim"])
def test_identical_images_score_one(method):
    img = drawing("fraction")
    assert visual_score(img, img, method) == pytest.approx(1.0, abs=1e-3)


def test_same_layout_beats_different_layout_despite_stroke_and_size():
    written = drawing("fraction", width=7).resize((500, 200))
    assert ncc_score(written, drawing("fraction")) > ncc_score(written, drawing("other"))


def test_blank_image_does_not_crash():
    blank = Image.new("L", (50, 50), 255)
    assert normalize_for_comparison(blank, 64).size == (64, 64)
    assert ncc_score(blank, drawing("fraction")) == 0.0
