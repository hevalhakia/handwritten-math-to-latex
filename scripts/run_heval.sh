#!/usr/bin/env bash
# All of Heval Haki Ata's experiments on one Kaggle "GPU T4 x2" session.
# Author: Heval Haki Ata
#
# Phase 1 (training): smoke tests, zero-shot SmolVLM validation, then the four
# fine-tuning runs (Nougat and SmolVLM on CROHME and MathWriting).
# Phase 2 (test): Render-and-Verify ablation of every fine-tuned model plus
# zero-shot SmolVLM, using the weights phase 1 just wrote to results/.
# Both phases use one worker per GPU on a shared job queue.
#
# Usage (from the project root):  bash scripts/run_heval.sh
# Environment: CROHME_SPLIT (default 2014), SMOL_N (default 500), NOUGAT_N (default 1000)
set -uo pipefail
source "$(dirname "$0")/job_queue.sh"
export WEIGHTS_ROOT=results
CROHME_SPLIT=${CROHME_SPLIT:-2014}
SMOL_N=${SMOL_N:-500}
NOUGAT_N=${NOUGAT_N:-1000}

TRAIN=$(mktemp)
cat > "$TRAIN" <<EOF
train configs/nougat_crohme.yaml --smoke
train configs/smolvlm_crohme.yaml --smoke
# long Nougat runs first
train configs/nougat_mathwriting.yaml
train configs/nougat_crohme.yaml
train configs/smolvlm_mathwriting.yaml
train configs/smolvlm_crohme.yaml
train configs/smolvlm_crohme.yaml --no-train
train configs/smolvlm_mathwriting.yaml --no-train
EOF
echo "== phase 1: training"
run_queue "$TRAIN"
rm -rf results/*_smoke "$TRAIN"

EVAL=$(mktemp)
cat > "$EVAL" <<EOF
eval configs/smolvlm_crohme.yaml $SMOL_N ft --split $CROHME_SPLIT
eval configs/smolvlm_mathwriting.yaml $SMOL_N ft
eval configs/smolvlm_crohme.yaml $SMOL_N zs --split $CROHME_SPLIT
eval configs/smolvlm_mathwriting.yaml $SMOL_N zs
eval configs/nougat_crohme.yaml $NOUGAT_N ft --split $CROHME_SPLIT
eval configs/nougat_mathwriting.yaml $NOUGAT_N ft
EOF
echo "== phase 2: test evaluation"
STAGGER=5 run_queue "$EVAL"
rm -f "$EVAL"
echo "== test results (exact match per ablation row)"
print_test_summary
