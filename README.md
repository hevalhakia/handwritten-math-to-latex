# Handwritten Math to LaTeX

Reading images of handwritten formulas and writing them as LaTeX, with a loop that renders the
model's answer back into an image and checks it against the input.

This is my half of **Render-and-Verify**, a two-person final project for CMPE 460 Deep Learning at
İstanbul Bilgi University (December 2026). I worked on handwritten formulas and wrote the verify
loop. My teammate Elif Nur Turanlı worked on printed formulas and wrote the shared training,
rendering and metrics code.

**Stack:** PyTorch · Hugging Face Transformers · PEFT (LoRA) · scikit-image · Kaggle T4 GPUs

## How it works

1. **Generate:** one greedy answer and five sampled answers.
2. **Compile filter:** drop answers that LaTeX cannot render.
3. **Visual rerank:** keep the answer whose render looks most like the input.
4. **Refine:** show a vision-language model its own render and let it correct the answer, up to twice.

Each step is measured separately, with beam search and majority voting as controls.

## Results

Exact match on the test sets (the predicted LaTeX equals the correct one after normalization):

| Model | Dataset | Zero-shot | Fine-tuned | Fine-tuned + full loop |
|---|---|---:|---:|---:|
| Nougat-small (247M, full fine-tuning) | CROHME 2014 | – | 0.366 | 0.354 |
| Nougat-small | MathWriting | – | 0.332 | 0.290 |
| SmolVLM-500M (LoRA, 3.3M trained) | CROHME 2014 | 0.182 | 0.376 | 0.388 |
| SmolVLM-500M | MathWriting | 0.282 | 0.326 | 0.310 |

Test sizes: 986 (CROHME) and 1,000 (MathWriting) images for Nougat, 500 each for SmolVLM.

- **Fine-tuning helps far more than the loop.** The loop makes every answer compile, but rarely
  turns a wrong formula into the right one.
- **The usual image score fails on handwriting.** SSIM picks the correct render out of five only 21%
  of the time on CROHME, where guessing gives 20%. Comparing blurred 32×128 ink maps with normalized
  cross-correlation reaches 70% (63% on MathWriting). This was measured on 70 to 80 validation
  samples per dataset.
- **Small models rarely fix their own mistakes.** The fine-tuned SmolVLM accepted 0 to 4
  corrections out of 500.
- I removed 42 duplicate images from the CROHME training split so that none could appear in both
  training and validation.

![Image similarity results](docs/image-similarity.png)

![Effect of each loop step](docs/ablation.png)

## What is in this repository

| Path | Content |
|---|---|
| `src/verify/similarity.py` | Image comparison (ink-map NCC and SSIM) |
| `src/verify/loop.py` | The render-and-verify loop |
| `src/data/handwritten.py` | CROHME and MathWriting loaders, cleaning and deduplication |
| `src/models/nougat.py`, `src/models/smolvlm.py` | Model wrappers for training and inference |
| `scripts/evaluate.py`, `scripts/make_tables.py` | Test-set ablation and result tables |
| `configs/` | One file per model and dataset |
| `docs/` | My report chapter and slides |

## Running it

The image comparison runs on its own:

```bash
pip install numpy pillow scikit-image pytest
python -m pytest tests
```

Training and the full loop do **not** run from this repository alone. They import the shared code
(`src/models/base.py`, `src/rendering/`, `src/evaluation/` and others), which stays in the team's
private repository because I did not write it.

## Documents

- [Report chapter: handwritten formulas](docs/report-handwritten-formulas.pdf)
- [Slides](docs/slides-handwritten-formulas.pdf)
