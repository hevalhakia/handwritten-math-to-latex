"""Run the Render-and-Verify ablation on a test split.

Author: Heval Haki Ata

Rows (each is a full set of metrics from ``compute_metrics``):
    greedy            one deterministic answer (baseline)
    beam5             best of a width-5 beam search (control: wider search, no rendering)
    self_consistency  majority vote over the greedy + k sampled answers (control: voting, no rendering)
    compile           + compile filter
    rerank            + visual rerank over the same pool
    refine_<fb>_r<n>  + n refine rounds with feedback <fb> ("render" or "text"); VLMs only

Usage:
    python -m scripts.evaluate --config configs/qwen2vl_im2latex.yaml --zero-shot
    python -m scripts.evaluate --config configs/qwen2vl_im2latex.yaml --weights results/qwen2vl_im2latex/final
    python -m scripts.evaluate --config configs/nougat_crohme.yaml --weights ... --split 2019

Outputs (under results/<run_name>[_zeroshot]/):
    test_<split>_metrics.json       settings, one metrics dict per row, loop statistics, timings
    test_<split>_predictions.jsonl  every sample: reference and the answer of every row
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import yaml
from tqdm.auto import tqdm
from transformers import set_seed

from src.evaluation.metrics import compute_metrics
from src.registry import build_dataset, build_model
from src.verify.loop import RenderVerifyLoop


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    weights = p.add_mutually_exclusive_group(required=True)
    weights.add_argument("--weights", help="fine-tuned weights directory (results/<run>/final)")
    weights.add_argument("--zero-shot", action="store_true", help="evaluate the pretrained model as is")
    p.add_argument("--split", default="test", help="test split (CROHME also: 2014, 2016, 2019)")
    p.add_argument("--n", type=int, default=1000, help="number of test samples (random subset, fixed seed)")
    p.add_argument("--k", type=int, default=5, help="sampled candidates for compile/rerank/self-consistency")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--rounds", type=int, default=2, help="maximum refine rounds")
    p.add_argument("--feedback", nargs="+", default=["render", "text"], choices=["render", "text"])
    p.add_argument("--scorer", default="ncc", choices=["ncc", "ssim"])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--results-dir", default="results")
    return p.parse_args()


def majority_vote(answers: list[str]) -> str:
    """Most frequent answer; ties go to the earliest one (the greedy answer first)."""
    counts = Counter(answers)
    return max(answers, key=lambda a: counts[a])  # max() keeps the first of equal keys


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    set_seed(args.seed)
    run_name = cfg["run_name"] + ("_zeroshot" if args.zero_shot else "")
    out_dir = Path(args.results_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg["model"]["name"], **cfg["model"].get("kwargs", {}))
    if args.weights:
        model.load(args.weights)
    model.eval()
    dataset = build_dataset(cfg["dataset"]["name"], split=args.split, max_samples=args.n, seed=args.seed)
    loop = RenderVerifyLoop(model, k=args.k, max_refine_rounds=args.rounds, stages=("compile", "rerank"),
                            temperature=args.temperature, scorer=args.scorer)
    feedbacks = args.feedback if model.supports_refine and args.rounds > 0 else []

    rows: dict[str, list[str]] = {}
    refs: list[str] = []
    stats = Counter()
    t0 = time.time()
    for start in tqdm(range(0, len(dataset), args.batch_size), desc=run_name):
        batch = [dataset[i] for i in range(start, min(start + args.batch_size, len(dataset)))]
        images = [b["image"] for b in batch]
        refs.extend(b["latex"] for b in batch)
        beams = model.generate(images, num_candidates=5, temperature=0.0)
        for image, beam, (_, trace) in zip(images, beams, loop.run_batch(images)):
            pool = [c["latex"] for c in trace["candidates"]]
            answers = {
                "greedy": trace["greedy"],
                "beam5": beam[0],
                "self_consistency": majority_vote(pool),
                "compile": trace["after_compile"],
                "rerank": trace["after_rerank"],
            }
            stats["greedy_fails_compile"] += not trace["candidates"][0]["compiles"]
            stats["compile_changed"] += answers["compile"] != answers["greedy"]
            stats["rerank_changed"] += answers["rerank"] != answers["compile"]
            for fb in feedbacks:
                _, rounds = loop.refine_from(image, answers["rerank"], feedback=fb)
                for r in range(1, args.rounds + 1):
                    # A round that was not run (early stop) keeps the last answer.
                    done = rounds[:r]
                    answers[f"refine_{fb}_r{r}"] = done[-1]["after"] if done else answers["rerank"]
                stats[f"refine_{fb}_calls"] += len(rounds)
                stats[f"refine_{fb}_accepted"] += sum(x["accepted"] for x in rounds)
            for name, answer in answers.items():
                rows.setdefault(name, []).append(answer)

    results = {
        "run_name": run_name,
        "config": args.config,
        "weights": args.weights or "zero-shot",
        "split": args.split,
        "settings": {k: v for k, v in vars(args).items() if k not in {"config", "weights", "zero_shot"}},
        "rows": {name: compute_metrics(preds, refs) for name, preds in rows.items()},
        "stats": dict(stats),
        "n": len(refs),
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / f"test_{args.split}_metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    with open(out_dir / f"test_{args.split}_predictions.jsonl", "w", encoding="utf-8") as f:
        for i, ref in enumerate(refs):
            f.write(json.dumps({"index": i, "ref": ref, **{n: p[i] for n, p in rows.items()}}, ensure_ascii=False) + "\n")
    for name, m in results["rows"].items():
        print(f"{name:<18} EM={m['exact_match']:.3f} EditSim={m['edit_sim']:.3f} BLEU4={m['bleu4']:.3f} "
              f"Compile={m['compile_rate']:.3f}")
    print(f"wrote {out_dir / f'test_{args.split}_metrics.json'}")


if __name__ == "__main__":
    main()
