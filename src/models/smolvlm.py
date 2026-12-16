"""SmolVLM-500M-Instruct wrapper: small vision-language model, LoRA fine-tuned.

Author: Heval Haki Ata

Architecture (Idefics3 family): a SigLIP vision encoder turns a 512x512 image
into patch features, a pixel-shuffle connector compresses them into 64 visual
tokens, and a small Llama-style language model (SmolLM2) writes the answer.
At 0.5B parameters it is about four times smaller than Qwen2-VL-2B, which is
the point of the comparison: how much does self-correction depend on size?

Prompts are the same as for Qwen2-VL (``src/models/qwen_vl.py``) so the two
VLMs are compared under identical instructions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from src.models.base import FormulaRecognizer
from src.models.qwen_vl import (
    REFINE_PROMPT,
    REFINE_PROMPT_NO_RENDER,
    REFINE_PROMPT_TEXT_ONLY,
    TRANSCRIBE_PROMPT,
    clean_output,
)


class SmolVLMRecognizer(FormulaRecognizer):
    """Args:
        checkpoint: Hugging Face model id.
        use_lora: train LoRA adapters (True) or run the frozen model (zero-shot).
        lora_r, lora_alpha, lora_dropout: LoRA hyper-parameters.
        image_splitting: SmolVLM can cut large images into 512px tiles. A
            formula fits in one tile, and splitting would multiply the visual
            tokens by ~5, so it is off by default.
        max_new_tokens: generation length limit.
        gradient_checkpointing: trade compute for memory.
        dtype: "auto" (fp32 weights; fp16 autocast comes from the Trainer) or a torch dtype name.
    """

    name = "smolvlm"
    supports_refine = True

    def __init__(
        self,
        checkpoint: str = "HuggingFaceTB/SmolVLM-500M-Instruct",
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        image_splitting: bool = False,
        max_new_tokens: int = 256,
        gradient_checkpointing: bool = True,
        dtype: str = "auto",
        device: str | None = None,
    ) -> None:
        super().__init__(device)
        self.max_new_tokens = max_new_tokens
        self.use_lora = use_lora
        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.processor.image_processor.do_image_splitting = image_splitting
        # A 0.5B model fits a T4 in fp32, which avoids fp16 overflow in training.
        torch_dtype = torch.float32 if dtype == "auto" else getattr(torch, dtype)
        model = AutoModelForImageTextToText.from_pretrained(checkpoint, dtype=torch_dtype)
        if use_lora:
            from peft import LoraConfig, get_peft_model

            if gradient_checkpointing:
                if hasattr(model, "activation_checkpointing_enable"):
                    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
                else:
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                model.enable_input_require_grads()
            lora = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                # Language model attention only. The SigLIP vision encoder uses
                # the same q/k/v projection names, hence the text_model regex.
                target_modules=r".*text_model.*\.(q_proj|k_proj|v_proj|o_proj)",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora)
        self.model = model

    # ----------------------------------------------------------------- prompts
    @staticmethod
    def _messages(text: str, n_images: int, answer: str | None = None) -> list[dict]:
        content = [{"type": "image"} for _ in range(n_images)] + [{"type": "text", "text": text}]
        msgs = [{"role": "user", "content": content}]
        if answer is not None:
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
        return msgs

    def _chat(self, msgs: list[dict], add_generation_prompt: bool) -> str:
        return self.processor.apply_chat_template(msgs, add_generation_prompt=add_generation_prompt)

    @staticmethod
    def _rgb(image: Image.Image) -> Image.Image:
        return image if image.mode == "RGB" else image.convert("RGB")

    # ------------------------------------------------------------------ training
    def collate(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """Loss only on the answer. The prompt length of each sample is found by
        encoding its prompt alone (same image, so the same number of visual
        tokens) and masking that many leading tokens."""
        images = [[self._rgb(b["image"])] for b in batch]
        prompts = [self._chat(self._messages(TRANSCRIBE_PROMPT, 1), True) for _ in batch]
        fulls = [self._chat(self._messages(TRANSCRIBE_PROMPT, 1, b["latex"]), False) for b in batch]
        self.processor.tokenizer.padding_side = "right"
        enc = self.processor(text=fulls, images=images, padding=True, return_tensors="pt")
        labels = enc.input_ids.clone()
        labels[enc.attention_mask == 0] = -100
        for row, (prompt, image) in enumerate(zip(prompts, images)):
            n_prompt = self.processor(text=[prompt], images=[image], return_tensors="pt").input_ids.shape[1]
            labels[row, :n_prompt] = -100
        enc["labels"] = labels
        return dict(enc)

    # ---------------------------------------------------------------- inference
    def _run(self, texts: list[str], images: list[list[Image.Image]], num_candidates: int, temperature: float) -> list[str]:
        self.model.to(self.device)
        self.processor.tokenizer.padding_side = "left"
        inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt").to(self.device)
        kwargs: dict[str, Any] = {"max_new_tokens": self.max_new_tokens, "num_return_sequences": num_candidates}
        if temperature > 0:
            kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            kwargs.update(do_sample=False, num_beams=num_candidates)
        out = self.model.generate(**inputs, **kwargs)
        new_tokens = out[:, inputs.input_ids.shape[1]:]
        return [clean_output(t) for t in self.processor.batch_decode(new_tokens, skip_special_tokens=True)]

    @torch.no_grad()
    def generate(self, images, num_candidates: int = 1, temperature: float = 0.0) -> list[list[str]]:
        prompt = self._chat(self._messages(TRANSCRIBE_PROMPT, 1), True)
        texts = self._run([prompt] * len(images), [[self._rgb(im)] for im in images], num_candidates, temperature)
        return [texts[i:i + num_candidates] for i in range(0, len(texts), num_candidates)]

    @torch.no_grad()
    def refine(
        self, image: Image.Image, prev_latex: str, prev_render: Image.Image | None, feedback: str = "render"
    ) -> str:
        if feedback not in {"render", "text"}:
            raise ValueError(f"feedback must be 'render' or 'text', got {feedback!r}")
        if prev_render is None:
            prompt = self._chat(self._messages(REFINE_PROMPT_NO_RENDER.format(guess=prev_latex), 1), True)
            images = [self._rgb(image)]
        elif feedback == "text":
            prompt = self._chat(self._messages(REFINE_PROMPT_TEXT_ONLY.format(guess=prev_latex), 1), True)
            images = [self._rgb(image)]
        else:
            prompt = self._chat(self._messages(REFINE_PROMPT.format(guess=prev_latex), 2), True)
            images = [self._rgb(image), self._rgb(prev_render)]
        return self._run([prompt], [images], 1, 0.0)[0]

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        """Saves only the LoRA adapter, never the base weights."""
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)

    def load(self, path: str | Path) -> None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        if not self.use_lora:
            raise RuntimeError("load() expects a LoRA adapter; construct with use_lora=True")
        set_peft_model_state_dict(self.model, load_file(str(Path(path) / "adapter_model.safetensors")))
