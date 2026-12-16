"""Handwritten formula datasets: CROHME and MathWriting.

Author: Heval Haki Ata

Both classes plug into the shared ``HFFormulaDataset`` (src/data/base.py), so
every sample is ``{"image": PIL.Image (RGB), "latex": str}`` like the printed
datasets. The only extra step is :func:`preprocess_image`, run before
augmentation.

Notes found while inspecting the data:
  * CROHME images are white ink on a black 1366x768 canvas, stretched to that
    size, so we invert them and crop to the ink before anything else.
  * CROHME's train split is sorted from short to long formulas, so subsets are
    always taken after a seeded shuffle, never from the head of the split.
  * CROHME labels are space-separated tokens (``x ^ { 2 }``); MathWriting
    labels are compact (``x^{2}``). ``normalize_latex`` maps both to the same
    form, so the labels are left as they are.

Split mapping (our name -> dataset split):
  * CROHME: duplicate images are removed from the official train split, then
    train / validation are carved from it with a fixed seed (they never
    overlap); test -> 2014. The 2016 and 2019 test
    sets can also be requested by name.
  * MathWriting: train -> train, validation -> val, test -> test.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from datasets import Image as HFImage
from PIL import Image, ImageOps

from src.data.base import HFFormulaDataset
from src.rendering.normalize import normalize_latex


def preprocess_image(image: Image.Image, margin: int = 8) -> Image.Image:
    """Convert to grayscale, make the ink dark on a light background, crop to the ink.

    Args:
        image: Raw dataset image (any mode, any polarity).
        margin: White border (pixels) kept around the ink after cropping.

    Returns:
        A grayscale image with black ink on white, tightly framed.
    """
    gray = image.convert("L")
    # A dark mean means a dark background (CROHME): flip it.
    if np.asarray(gray).mean() < 128:
        gray = ImageOps.invert(gray)
    # Pixels darker than 200 count as ink. getbbox() needs the ink to be
    # non-zero, so build a mask where ink = 255 and background = 0.
    ink_mask = gray.point(lambda p: 255 if p < 200 else 0)
    bbox = ink_mask.getbbox()
    if bbox is None:  # blank image: nothing to crop
        return gray
    return ImageOps.expand(gray.crop(bbox), border=margin, fill=255)


class _HandwrittenDataset(HFFormulaDataset):
    """``HFFormulaDataset`` with :func:`preprocess_image` applied to every image."""

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.ds[idx]
        image = preprocess_image(row[self.image_column]).convert("RGB")
        if self.augment is not None:
            image = self.augment(image)
        latex = row[self.latex_column]
        if self.normalize:
            latex = normalize_latex(latex)
        return {"image": image, "latex": latex}


class CROHME(_HandwrittenDataset):
    """CROHME handwritten expressions (Neeze/CROHME-full): 8,834 train images,
    test sets from the 2014 (986), 2016 (1,147) and 2019 (1,199) competitions."""

    hf_path = "Neeze/CROHME-full"
    latex_column = "label"
    split_aliases = {"test": "2014"}
    #: Size of the validation part held out from the official train split.
    n_validation = 500

    def __init__(self, split: str = "train", max_samples: int | None = None, seed: int = 42, **kw) -> None:
        if split not in ("train", "validation"):  # a real test split
            super().__init__(split=split, max_samples=max_samples, seed=seed, **kw)
            return
        super().__init__(split="train", max_samples=None, seed=seed, **kw)
        # 42 images appear twice in the official train split. Keep one copy of
        # each, otherwise the same image can land in both train and validation.
        # Hashing the raw file bytes is enough and avoids decoding every image.
        raw = self.ds.cast_column(self.image_column, HFImage(decode=False))
        first_index: dict[str, int] = {}
        for i, img in enumerate(raw[self.image_column]):
            first_index.setdefault(hashlib.md5(img["bytes"]).hexdigest(), i)
        self.ds = self.ds.select(sorted(first_index.values()))
        order = self.ds.shuffle(seed=1234)  # fixed: independent of the run seed
        n = len(order)
        if split == "validation":
            part = order.select(range(n - self.n_validation, n))
        else:
            part = order.select(range(n - self.n_validation))
        if max_samples is not None and max_samples < len(part):
            part = part.shuffle(seed=seed).select(range(max_samples))
        self.ds = part
        self.split = split


class MathWriting(_HandwrittenDataset):
    """MathWriting human-written expressions (deepcopy/MathWriting-human):
    229,864 train / 15,674 val / 7,644 test images. We use a 20k train subset."""

    hf_path = "deepcopy/MathWriting-human"
    latex_column = "latex"
    split_aliases = {"validation": "val"}
