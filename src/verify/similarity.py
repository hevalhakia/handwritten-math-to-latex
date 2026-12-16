"""Visual similarity between the input image and a rendered LaTeX guess.

Author: Heval Haki Ata

This is the "eye" of Render-and-Verify: it scores how much the render of a
guess looks like the formula in the input image. The rerank stage keeps the
candidate with the highest score, and the refine stage accepts a correction
only if it raises the score.

The two images never look alike pixel by pixel: the input may be a
handwritten scan of any size, the render is clean typeset output. So both are
first brought to the same form (:func:`normalize_for_comparison`): grayscale,
binarized, cropped to the ink, resized to a fixed height. Then one of two
scorers compares them (``method`` argument, an ablation in the report):

* ``"ncc"`` (default): stretch both to the same small size (32x128), blur
  strongly, and take the normalized cross-correlation of the ink maps. This
  only asks "is the ink in roughly the same places?", which survives the
  difference between pen strokes and typeset glyphs.
* ``"ssim"``: keep the aspect ratio, pad to a common width, light blur, SSIM.
  This is the textbook choice, kept as the baseline.

Finding on the validation splits (correct render ranked first among itself and
4 renders of other formulas; chance = 20%; ~70-80 samples per dataset, renders
from the mathtext backend, to be re-checked with pdflatex on Kaggle):

=============  =========  ===========
scorer         CROHME     MathWriting
=============  =========  ===========
ssim (pad)     21%        16%
ncc 64x256 b5  66%        60%
ncc 32x128 b5  70%        63%
=============  =========  ===========

SSIM is close to chance on handwriting; a coarse, blurred comparison works
much better. Sharper or larger images did not help (see the sweep in the
report).
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from skimage.metrics import structural_similarity

#: Pixels darker than this count as ink.
INK_THRESHOLD = 200


def normalize_for_comparison(image: Image.Image, height: int = 64) -> Image.Image:
    """Binarize, crop to the ink and resize to ``height`` keeping the aspect ratio.

    Returns a grayscale image with black ink on white. A blank image is
    returned as a white ``height x height`` square.
    """
    gray = image.convert("L")
    binary = gray.point(lambda p: 0 if p < INK_THRESHOLD else 255)
    bbox = ImageOps.invert(binary).getbbox()  # getbbox needs ink to be non-zero
    if bbox is None:
        return Image.new("L", (height, height), 255)
    ink = binary.crop(bbox)
    width = max(1, round(ink.width * height / ink.height))
    return ink.resize((width, height), Image.LANCZOS)


def _ink_map(image: Image.Image, size: tuple[int, int], blur: float) -> np.ndarray:
    """Normalized image stretched to ``size`` (w, h), blurred, ink = high values."""
    small = normalize_for_comparison(image, size[1]).resize(size, Image.LANCZOS)
    return 255.0 - np.asarray(small.filter(ImageFilter.GaussianBlur(blur)), dtype=np.float32)


def ncc_score(input_img: Image.Image, rendered_img: Image.Image, size: tuple[int, int] = (128, 32),
              blur: float = 5.0) -> float:
    """Normalized cross-correlation of the blurred ink maps, in [-1, 1]."""
    a = _ink_map(input_img, size, blur)
    b = _ink_map(rendered_img, size, blur)
    a, b = a - a.mean(), b - b.mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def ssim_score(input_img: Image.Image, rendered_img: Image.Image, height: int = 64, blur: float = 1.5) -> float:
    """SSIM after padding both images to a common width, in [-1, 1]."""
    a = normalize_for_comparison(input_img, height)
    b = normalize_for_comparison(rendered_img, height)
    width = max(a.width, b.width)
    pa, pb = Image.new("L", (width, height), 255), Image.new("L", (width, height), 255)
    pa.paste(a, (0, 0))
    pb.paste(b, (0, 0))
    pa, pb = pa.filter(ImageFilter.GaussianBlur(blur)), pb.filter(ImageFilter.GaussianBlur(blur))
    return float(structural_similarity(np.asarray(pa), np.asarray(pb), data_range=255))


SCORERS = {"ncc": ncc_score, "ssim": ssim_score}


def visual_score(input_img: Image.Image, rendered_img: Image.Image, method: str = "ncc") -> float:
    """Shared interface: higher = the render looks more like the input.

    Args:
        input_img: the formula image the model had to read (any mode).
        rendered_img: render of a LaTeX guess (from ``render_latex``).
        method: ``"ncc"`` (default) or ``"ssim"``.
    """
    return SCORERS[method](input_img, rendered_img)
