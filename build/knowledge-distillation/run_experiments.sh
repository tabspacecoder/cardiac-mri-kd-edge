#!/usr/bin/env bash
set -euo pipefail

# ── Configuration ──────────────────────────────────────────────────────────────
DATASETS=("acdc" "mnms" "mnms2")   # 3 datasets
PRESETS=("tiny" "small")            # 2 model sizes
SEEDS=(0 1 2)                       # 3 teacher seeds
# 3 × 2 × 3 = 18 models
EPOCHS=50
BATCH_SIZE=4
BASE_OUTPUT="./output/experiments"
# ──────────────────────────────────────────────────────────────────────────────

N_MODELS=$(( ${#DATASETS[@]} * ${#PRESETS[@]} * ${#SEEDS[@]} ))
echo "Training $N_MODELS models  (${#DATASETS[@]} datasets × ${#PRESETS[@]} presets × ${#SEEDS[@]} seeds)"
echo "  epochs=$EPOCHS  batch_size=$BATCH_SIZE"
echo "  output base: $BASE_OUTPUT"
echo ""

MODEL_NUM=0

for DATASET in "${DATASETS[@]}"; do
    for PRESET in "${PRESETS[@]}"; do
        for SEED in "${SEEDS[@]}"; do
            MODEL_NUM=$(( MODEL_NUM + 1 ))

            RUN_DIR="$BASE_OUTPUT/run_${DATASET}_${PRESET}_seed${SEED}"
            EVAL_DIR="$RUN_DIR/eval_${DATASET}"
            CHECKPOINT="$RUN_DIR/best_model.pt"

            echo "══════════════════════════════════════════════════════════════"
            echo "  Model $MODEL_NUM / $N_MODELS"
            echo "  dataset=$DATASET  preset=$PRESET  seed=$SEED"
            echo "  → $RUN_DIR"
            echo "══════════════════════════════════════════════════════════════"

            # ── Train ─────────────────────────────────────────────────────────
            uv run python main.py \
                --dataset "$DATASET" \
                --preset  "$PRESET"  \
                --seed    "$SEED"    \
                --epochs     "$EPOCHS"     \
                --batch-size "$BATCH_SIZE" \
                --output-dir "$RUN_DIR"

            # ── Evaluate (Dice / HD95 / EF-MAE) ───────────────────────────────
            echo "  → Evaluating on $DATASET …"
            uv run python evaluate.py \
                --dataset    "$DATASET"   \
                --preset     "$PRESET"    \
                --seed       "$SEED"      \
                --checkpoint "$CHECKPOINT" \
                --output-dir "$EVAL_DIR"
            echo "  ✓ Metrics → $EVAL_DIR/results/eval_summary.csv"

            # ── Time inference ─────────────────────────────────────────────────
            echo "  → Timing inference on $DATASET …"
            uv run python time_inference.py \
                --dataset    "$DATASET"    \
                --preset     "$PRESET"     \
                --seed       "$SEED"       \
                --checkpoint "$CHECKPOINT" \
                --batch-size 1             \
                --output-dir "$EVAL_DIR"
            echo "  ✓ Timing → $EVAL_DIR/results/timing_summary.csv"

            echo ""
        done
    done
done

# ── Merge all CSVs into one Excel workbook ────────────────────────────────────
echo "Merging all results into Excel …"
uv run python merge_results.py \
    --experiments-dir "$BASE_OUTPUT" \
    --output          "./output/all_results.xlsx"

echo ""
echo "All $N_MODELS models complete."
echo "Results: ./output/all_results.xlsx"
echo "Raw CSVs: $BASE_OUTPUT/run_*/eval_*/results/"
