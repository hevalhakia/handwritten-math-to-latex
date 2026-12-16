"""Nougat-small wrapper: document OCR encoder-decoder, fully fine-tuned.

Author: Heval Haki Ata

Architecture (Blecher et al., 2023): a Swin Transformer encoder (shifted-window
self-attention, patch merging between stages) reads a 896x672 page image; an
mBART-style Transformer decoder with cross-attention writes markup tokens.
Nougat was pre-trained on academic PDFs, so it has already seen a lot of LaTeX
math, which makes it a natural starting point for formulas.

The wrapper reuses the training/inference logic of ``TrOCRRecognizer`` (both
are ``VisionEncoderDecoderModel``s) and only changes what is Nougat-specific:
the processor, the special token ids, and the image preprocessing.
"""
from __future__ import annotations

from typing import Any

import torch
from transformers import NougatProcessor, VisionEncoderDecoderModel

from src.models.trocr import TrOCRRecognizer


class NougatRecognizer(TrOCRRecognizer):
    """Args:
        checkpoint: Hugging Face model id or local path.
        max_length: maximum number of target tokens.
        num_beams: beam width for deterministic decoding.
        gradient_checkpointing: recompute activations to fit a 16 GB T4.
    """

    name = "nougat"
    supports_refine = False

    def __init__(
        self,
        checkpoint: str = "facebook/nougat-small",
        max_length: int = 256,
        num_beams: int = 1,
        gradient_checkpointing: bool = False,
        device: str | None = None,
    ) -> None:
        # Deliberately not calling TrOCRRecognizer.__init__: different processor.
        super(TrOCRRecognizer, self).__init__(device)
        self.max_length = max_length
        # Nougat's own processor crops the white margin, keeps the aspect ratio
        # (thumbnail) and pads to 896x672, so no extra square padding is needed.
        self.pad_square = False
        self.num_beams = num_beams
        self.gradient_checkpointing = gradient_checkpointing
        self.processor = NougatProcessor.from_pretrained(checkpoint)
        self.model = VisionEncoderDecoderModel.from_pretrained(checkpoint)
        self._fix_generation_config()
        self._maybe_enable_checkpointing()

    def _fix_generation_config(self) -> None:
        """Decoding starts from <s> (id 0); the checkpoint does not set it."""
        tok = self.processor.tokenizer
        cfg, gen = self.model.config, self.model.generation_config
        for c in (cfg, gen):
            c.decoder_start_token_id = tok.bos_token_id
            c.pad_token_id = tok.pad_token_id
            c.eos_token_id = tok.eos_token_id
        gen.max_new_tokens = self.max_length

    def collate(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """Labels are ``tokens + </s>``. The tokenizer also prepends ``<s>``,
        which the model already receives as the decoder start token, so it is
        removed here instead of being learned twice."""
        pixel_values = self._pixels([b["image"] for b in batch])
        enc = self.processor.tokenizer(
            [b["latex"] for b in batch], max_length=self.max_length + 1, truncation=True,
            padding=True, return_tensors="pt",
        )
        ids, mask = enc.input_ids, enc.attention_mask
        if (ids[:, 0] == self.processor.tokenizer.bos_token_id).all():
            ids, mask = ids[:, 1:], mask[:, 1:]
        return {"pixel_values": pixel_values, "labels": ids.masked_fill(mask == 0, -100)}

    def load(self, path) -> None:
        self.model = VisionEncoderDecoderModel.from_pretrained(path)
        self._fix_generation_config()
        self._maybe_enable_checkpointing()
