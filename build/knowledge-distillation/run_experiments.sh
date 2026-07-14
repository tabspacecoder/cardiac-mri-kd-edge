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

# Google Drive upload (via rclone). Run `rclone config` once beforehand to
# create a remote named "gdrive" (or change DRIVE_REMOTE to match yours).
# If rclone or the remote isn't set up, uploads are skipped with a warning —
# training still runs and files are still written locally.
DRIVE_REMOTE="gdrive:knowledge-distillation-experiments"
# ──────────────────────────────────────────────────────────────────────────────

upload_to_drive() {
    local file="$1"
    if ! command -v rclone >/dev/null 2>&1; then
        echo "  ⚠ rclone not found — skipping Drive upload of $(basename "$file")"
        return
    fi
    if ! rclone copy "$file" "$DRIVE_REMOTE/" 2>&1; then
        echo "  ⚠ Drive upload failed for $(basename "$file") (continuing)"
    else
        echo "  ✓ Uploaded $(basename "$file") → $DRIVE_REMOTE/"
    fi
}

N_MODELS=$(( ${#DATASETS[@]} * ${#PRESETS[@]} * ${#SEEDS[@]} ))
echo "Training $N_MODELS models  (${#DATASETS[@]} datasets × ${#PRESETS[@]} presets × ${#SEEDS[@]} seeds)"
echo "  epochs=$EPOCHS  batch_size=$BATCH_SIZE"
echo "  output base: $BASE_OUTPUT"
echo ""

MODEL_NUM=0


for PRESET in "${PRESETS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
        MODEL_NUM=$(( MODEL_NUM + 1 ))

        RUN_DIR="$BASE_OUTPUT/run_${DATASETS[0]}_${DATASETS[1]}_${DATASETS[2]}_${PRESET}_seed${SEED}"
        CHECKPOINT="$RUN_DIR/best_model.pt"
        EVAL_DIR="$RUN_DIR/eval_${DATASETS[0]}_${DATASETS[1]}_${DATASETS[2]}"
        uv run python main.py \
            --dataset "${DATASETS[0]}" \
            --dataset "${DATASETS[1]}" \
            --dataset "${DATASETS[2]}" \
            --preset  "$PRESET"  \
            --epochs     "$EPOCHS"     \
            --batch-size "$BATCH_SIZE" \
            --output-dir "$RUN_DIR"

        # ── Evaluate (Dice / HD95 / EF-MAE) ───────────────────────────────
        echo "  → Evaluating on ${DATASETS[0]}, ${DATASETS[1]}, ${DATASETS[2]} …"
        uv run python evaluate.py \
            --dataset "${DATASETS[0]}" \
            --dataset "${DATASETS[1]}" \
            --dataset "${DATASETS[2]}" \
            --preset     "$PRESET"    \
            --checkpoint "$CHECKPOINT" \
            --output-dir "$EVAL_DIR"
        echo "  ✓ Metrics → $EVAL_DIR/results/eval_summary.csv"

        # ── Time inference ─────────────────────────────────────────────────
        echo "  → Timing inference on ${DATASETS[0]}, ${DATASETS[1]}, ${DATASETS[2]} …"
        uv run python time_inference.py \
            --dataset "${DATASETS[0]}" \
            --dataset "${DATASETS[1]}" \
            --dataset "${DATASETS[2]}" \
            --preset     "$PRESET"     \
            --checkpoint "$CHECKPOINT" \
            --batch-size 1             \
            --output-dir "$EVAL_DIR"
        echo "  ✓ Timing → $EVAL_DIR/results/timing_summary.csv"
        # ── Build this experiment's own Excel workbook and upload it ────────
        TIMESTAMP=$(date +%Y%m%d-%H%M%S)
        RUN_EXCEL="$RUN_DIR/kd_${DATASETS[0]}_${DATASETS[1]}_${DATASETS[2]}_${PRESET}_seed${SEED}_${TIMESTAMP}.xlsx"
        echo "  → Building workbook for this experiment …"
        uv run python merge_results.py \
            --experiments-dir "$BASE_OUTPUT" \
            --run-glob        "run_${DATASETS[0]}_${DATASETS[1]}_${DATASETS[2]}_${PRESET}_seed${SEED}" \
            --output          "$RUN_EXCEL"
        echo "  ✓ Workbook → $RUN_EXCEL"

        upload_to_drive "$RUN_EXCEL"
    done
done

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

            # ── Build this experiment's own Excel workbook and upload it ────────
            TIMESTAMP=$(date +%Y%m%d-%H%M%S)
            RUN_EXCEL="$RUN_DIR/kd_${DATASET}_${PRESET}_seed${SEED}_${TIMESTAMP}.xlsx"
            echo "  → Building workbook for this experiment …"
            uv run python merge_results.py \
                --experiments-dir "$BASE_OUTPUT" \
                --run-glob        "run_${DATASET}_${PRESET}_seed${SEED}" \
                --output          "$RUN_EXCEL"
            echo "  ✓ Workbook → $RUN_EXCEL"

            upload_to_drive "$RUN_EXCEL"

            echo ""
        done
    done
done

# ── Merge all CSVs into one combined Excel workbook ───────────────────────────
FINAL_TIMESTAMP=$(date +%Y%m%d-%H%M%S)
FINAL_EXCEL="./output/kd_all_experiments_${FINAL_TIMESTAMP}.xlsx"
echo "Merging all results into Excel …"
uv run python merge_results.py \
    --experiments-dir "$BASE_OUTPUT" \
    --output          "$FINAL_EXCEL"

upload_to_drive "$FINAL_EXCEL"

echo ""
echo "All $N_MODELS models complete."
echo "Results: $FINAL_EXCEL"
echo "Raw CSVs: $BASE_OUTPUT/run_*/eval_*/results/"
