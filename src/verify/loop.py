"""The Render-and-Verify loop.

Author: Heval Haki Ata

For each input image the loop works like a student who checks an answer
before handing it in:

1. **Generate.** One greedy answer plus ``k`` sampled answers (temperature
   ``temperature``). Together they form the candidate pool, greedy first.
2. **Compile** (stage ``"compile"``). Every candidate is rendered with
   ``render_latex``. If the current answer does not compile, take the first
   candidate in the pool that does.
3. **Rerank** (stage ``"rerank"``). Among the candidates that compile, keep the
   one whose render looks most like the input (``visual_score``).
4. **Refine** (stage ``"refine"``, only models with ``supports_refine``). Up to
   ``max_refine_rounds`` times, ask the model to correct its answer, showing it
   either the render of the answer (``feedback="render"``) or only a message
   that it is probably wrong (``feedback="text"``). A correction is kept only
   if it compiles and its visual score is higher than the current one; a
   correction of an answer that did not compile is kept if it compiles.

Each stage can be switched off for the ablation. The trace returned by
:meth:`RenderVerifyLoop.run` records the answer after every stage, so one run
gives every ablation row at once (see ``scripts/evaluate.py``).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from PIL import Image

from src.models.base import FormulaRecognizer
from src.rendering.renderer import render_latex
from src.verify.similarity import visual_score

STAGES = ("compile", "rerank", "refine")


class RenderVerifyLoop:
    """Args:
        model: any ``FormulaRecognizer``.
        k: number of sampled candidates added to the greedy answer.
        max_refine_rounds: maximum number of refine calls per image.
        stages: which of ``"compile"``, ``"rerank"``, ``"refine"`` are on.
        temperature: sampling temperature for the ``k`` candidates.
        feedback: ``"render"`` or ``"text"``, passed to ``model.refine``.
        scorer: ``visual_score`` method, ``"ncc"`` or ``"ssim"``.
        render_workers: parallel LaTeX compilations (pdflatex is the slow part).
    """

    def __init__(
        self,
        model: FormulaRecognizer,
        k: int = 5,
        max_refine_rounds: int = 2,
        stages: tuple[str, ...] = STAGES,
        temperature: float = 0.7,
        feedback: str = "render",
        scorer: str = "ncc",
        render_workers: int = 4,
    ) -> None:
        unknown = set(stages) - set(STAGES)
        if unknown:
            raise ValueError(f"unknown stages {unknown}, choose from {STAGES}")
        self.model = model
        self.k = k
        self.max_refine_rounds = max_refine_rounds
        self.stages = tuple(stages)
        self.temperature = temperature
        self.feedback = feedback
        self.scorer = scorer
        self.render_workers = render_workers

    # ------------------------------------------------------------------ public
    def run(self, image: Image.Image) -> tuple[str, dict]:
        """Return (final LaTeX, trace dict describing what each stage did)."""
        return self.run_batch([image])[0]

    def run_batch(self, images: list[Image.Image]) -> list[tuple[str, dict]]:
        """Same as :meth:`run` for several images; generation is batched."""
        greedy = [c[0] for c in self.model.generate(images, num_candidates=1, temperature=0.0)]
        use_pool = self.k > 0 and ("compile" in self.stages or "rerank" in self.stages)
        if use_pool:
            samples = self.model.generate(images, num_candidates=self.k, temperature=self.temperature)
        else:
            samples = [[] for _ in images]
        pools = [[g, *s] for g, s in zip(greedy, samples)]
        renders = self._render_many({latex for pool in pools for latex in pool})
        return [self._verify(image, pool, renders) for image, pool in zip(images, pools)]

    # --------------------------------------------------------------- internals
    def _render_many(self, latexes: set[str]) -> dict[str, Image.Image | None]:
        latexes = list(latexes)
        with ThreadPoolExecutor(self.render_workers) as pool:
            return dict(zip(latexes, pool.map(render_latex, latexes)))

    def _verify(self, image: Image.Image, pool: list[str], renders: dict) -> tuple[str, dict]:
        score_needed = "rerank" in self.stages or "refine" in self.stages
        candidates = []
        for latex in pool:
            render = renders[latex]
            score = visual_score(image, render, self.scorer) if (render is not None and score_needed) else None
            candidates.append({"latex": latex, "compiles": render is not None, "score": score})
        trace: dict[str, Any] = {"greedy": pool[0], "candidates": candidates}
        current = pool[0]

        if "compile" in self.stages and not candidates[0]["compiles"]:
            current = next((c["latex"] for c in candidates if c["compiles"]), current)
        trace["after_compile"] = current

        if "rerank" in self.stages:
            compiling = [c for c in candidates if c["compiles"]]
            if compiling:
                current = max(compiling, key=lambda c: c["score"])["latex"]
        trace["after_rerank"] = current

        if "refine" in self.stages and self.model.supports_refine:
            current, trace["refine"] = self.refine_from(image, current)
        trace["final"] = current
        return current, trace

    def refine_from(self, image: Image.Image, latex: str, feedback: str | None = None) -> tuple[str, list[dict]]:
        """Run only the refine stage, starting from ``latex``.

        Lets ``scripts/evaluate.py`` try both feedback types from the same
        reranked answer without generating the candidates twice.

        Returns:
            (final LaTeX, one dict per refine call). Each dict holds the
            model's new answer, whether it compiled, its score, whether it was
            accepted, and ``"after"``: the answer kept after that round.
        """
        feedback = feedback or self.feedback
        render = render_latex(latex)
        score = visual_score(image, render, self.scorer) if render is not None else None
        rounds: list[dict] = []
        for rnd in range(1, self.max_refine_rounds + 1):
            new = self.model.refine(image, latex, render, feedback=feedback)
            new_render = render_latex(new)
            new_score = visual_score(image, new_render, self.scorer) if new_render is not None else None
            accepted = new_render is not None and (score is None or new_score > score)
            if accepted:
                latex, render, score = new, new_render, new_score
            rounds.append({"round": rnd, "latex": new, "compiles": new_render is not None, "score": new_score,
                           "accepted": accepted, "after": latex})
            if not accepted:
                # Refinement is deterministic: the same input gives the same
                # rejected answer again, so further rounds cannot change anything.
                break
        return latex, rounds
