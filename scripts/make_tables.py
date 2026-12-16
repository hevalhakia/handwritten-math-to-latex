"""Collect the Render-and-Verify test results into LaTeX tables and a figure.

Author: Heval Haki Ata

Reads every ``results/<run>/test_<split>_metrics.json`` written by
``scripts/evaluate.py`` and produces:

* ``results/tables/main_results.tex``: one line per run (model x dataset x
  zero-shot/fine-tuned) with exact match / edit similarity of the greedy
  baseline and of the full loop, i.e. how much the loop adds and how that
  compares with what fine-tuning adds (the main question of the project).
* ``results/tables/ablation_<run>.tex``: every ablation row of one run
  (greedy, controls, each loop stage, each refine round and feedback type).
* ``results/figures/ablation_em.png``: exact match per stage for every run.

Usage:
    python -m scripts.make_tables                     # reads ./results
    python -m scripts.make_tables --results-dir path/to/kaggle/output/results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODEL_NAMES = {"trocr": "TrOCR-base", "qwen2vl": "Qwen2-VL-2B", "nougat": "Nougat-small", "smolvlm": "SmolVLM-500M"}
DATASET_NAMES = {"im2latex": "im2latex-100k", "latexformulas": "LaTeX-Formulas", "crohme": "CROHME",
                 "mathwriting": "MathWriting"}
#: Display order and labels of the ablation rows.
ROW_LABELS = {
    "greedy": "Greedy (baseline)",
    "beam5": "Beam search, width 5 (control)",
    "self_consistency": "Self-consistency, k=5 vote (control)",
    "compile": "+ compile filter",
    "rerank": "+ visual rerank",
    "refine_render_r1": "+ refine, render feedback, 1 round",
    "refine_render_r2": "+ refine, render feedback, 2 rounds",
    "refine_text_r1": "+ refine, text feedback, 1 round",
    "refine_text_r2": "+ refine, text feedback, 2 rounds",
}
#: Stages shown in the figure, in pipeline order.
FIGURE_ROWS = ["greedy", "beam5", "self_consistency", "compile", "rerank", "refine_render_r2", "refine_text_r2"]
#: Categorical slots 1, 2 of the validated reference palette, plus text inks.
ZS_COLOR, FT_COLOR = "#eb6834", "#2a78d6"
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load_results(results_dir: Path) -> list[dict]:
    out = []
    for f in sorted(results_dir.glob("*/test_*_metrics.json")):
        d = json.loads(f.read_text())
        base = d["run_name"].removesuffix("_zeroshot")
        model, _, dataset = base.partition("_")
        d.update(model=model, dataset=dataset, zero_shot=d["run_name"].endswith("_zeroshot"))
        out.append(d)
    return out


def final_row(rows: dict) -> str:
    """The last stage of the loop that this run has (deepest render refine, else rerank)."""
    refine = sorted(k for k in rows if k.startswith("refine_render_r"))
    return refine[-1] if refine else "rerank"


def latex_escape(s: str) -> str:
    return s.replace("_", r"\_")


def main_table(results: list[dict]) -> str:
    lines = [
        r"\begin{tabular}{lllrcccc}",
        r"\toprule",
        r" & & & & \multicolumn{2}{c}{Greedy} & \multicolumn{2}{c}{Render-and-Verify} \\",
        r"Model & Dataset & Setting & $n$ & EM & Edit sim. & EM & Edit sim. \\",
        r"\midrule",
    ]
    order = {m: i for i, m in enumerate(MODEL_NAMES)}
    for d in sorted(results, key=lambda d: (order.get(d["model"], 9), d["dataset"], not d["zero_shot"])):
        g, f = d["rows"]["greedy"], d["rows"][final_row(d["rows"])]
        lines.append(
            f"{MODEL_NAMES.get(d['model'], d['model'])} & {DATASET_NAMES.get(d['dataset'], d['dataset'])}"
            f"{' (' + d['split'] + ')' if d['split'] not in ('test',) else ''} & "
            f"{'zero-shot' if d['zero_shot'] else 'fine-tuned'} & {d['n']} & "
            f"{g['exact_match']:.3f} & {g['edit_sim']:.3f} & {f['exact_match']:.3f} & {f['edit_sim']:.3f} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def ablation_table(d: dict) -> str:
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Stage & EM & Edit sim. & BLEU-4 & Compile \\",
        r"\midrule",
    ]
    for key, label in ROW_LABELS.items():
        if key not in d["rows"]:
            continue
        m = d["rows"][key]
        lines.append(f"{label} & {m['exact_match']:.3f} & {m['edit_sim']:.3f} & {m['bleu4']:.3f} & {m['compile_rate']:.3f} \\\\")
        if key == "self_consistency":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def ablation_figure(results: list[dict], out_path: Path) -> None:
    """Small multiples: one panel per (model, dataset), one line per setting."""
    panels = sorted({(d["model"], d["dataset"]) for d in results}, key=lambda p: (list(MODEL_NAMES).index(p[0])
                                                                                   if p[0] in MODEL_NAMES else 9, p[1]))
    if not panels:
        return
    cols = min(4, len(panels))
    rows_n = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.6 * cols, 3.0 * rows_n), squeeze=False, sharey=True)
    for ax in axes.flat[len(panels):]:
        ax.axis("off")
    for ax, (model, dataset) in zip(axes.flat, panels):
        ax.set_title(f"{MODEL_NAMES.get(model, model)} · {DATASET_NAMES.get(dataset, dataset)}", fontsize=9,
                     color=INK, loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.tick_params(colors=INK_MUTED, labelsize=7)
        for d in (d for d in results if (d["model"], d["dataset"]) == (model, dataset)):
            keys = [k for k in FIGURE_ROWS if k in d["rows"]]
            color = ZS_COLOR if d["zero_shot"] else FT_COLOR
            # The pipeline is one line; text feedback is an alternative to render
            # feedback, not a next step, so it is drawn as a separate hollow point.
            line_keys = [k for k in keys if not k.startswith("refine_text")]
            ax.plot(range(len(line_keys)), [d["rows"][k]["exact_match"] for k in line_keys], color=color,
                    linewidth=2, marker="o", markersize=4, label="zero-shot" if d["zero_shot"] else "fine-tuned")
            for k in keys[len(line_keys):]:
                ax.plot([keys.index(k)], [d["rows"][k]["exact_match"]], linestyle="none", marker="o", markersize=6,
                        markerfacecolor="none", markeredgecolor=color, markeredgewidth=1.6)
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels([k.replace("self_consistency", "self-cons.").replace("refine_", "ref. ")
                                .replace("_r2", "") for k in keys], rotation=45, ha="right")
        ax.set_ylabel("exact match", fontsize=8, color=INK_MUTED)
    handles = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    if handles:
        fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=len(handles), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", default="results")
    args = p.parse_args()
    results_dir = Path(args.results_dir)
    results = load_results(results_dir)
    print(f"found {len(results)} test result files")
    if not results:
        return
    tables = results_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "main_results.tex").write_text(main_table(results))
    for d in results:
        (tables / f"ablation_{d['run_name']}_{d['split']}.tex").write_text(ablation_table(d))
    ablation_figure(results, results_dir / "figures" / "ablation_em.png")
    for d in results:
        print(f"  {latex_escape(d['run_name']):<34} {d['split']:<5} n={d['n']:<5} "
              + " ".join(f"{k}={v['exact_match']:.3f}" for k, v in d["rows"].items()))
    print(f"wrote {tables}/main_results.tex, {len(results)} ablation tables, figures/ablation_em.png")


if __name__ == "__main__":
    main()
