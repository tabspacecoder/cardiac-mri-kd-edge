#!/usr/bin/env bash
set -euo pipefail

# Training sweep for the pure-CNN "UNet student" baseline (Setup V4 in
# doc.tex — see src/student_unet.py). Mirrors run_experiments.sh's model2
# sweep exactly (same presets, run-seeds, epochs, eval datasets, Pi
# benchmarking, and workbook-merging conventions) but with
# --architecture unet passed through to main.py/evaluate.py/time_inference.py,
# and its own MODEL_TAG so results never collide with the model1/model2/model3
# ConvUNetR runs already on disk. This is what populates doc.tex's
# \label{tab:accuracy-unet} (currently all "X" placeholders) once it finishes.
#
# The UNet student is trained with skip-connection distillation + response
# (KL) distillation + task loss only — src/trainer.py auto-detects the
# absence of a ViT encoder and disables block/attention distillation
# regardless of --alpha-block/--alpha-attn, so no special flags are needed
# here for that; the defaults in src/args.py are fine as-is.

# ── Configuration ──────────────────────────────────────────────────────────────
TRAIN_DATASET="acdc"
EVAL_DATASETS=("acdc" "mnms" "mnms2")   # acdc = in-domain, mnms/mnms2 = generalization
PRESETS=("tiny" "small")                # 2 model sizes
TEACHER_SEED=0                          # fixed teacher checkpoint (only 0/1/2 exist on HF; we fix one)
RUN_SEEDS=(42 43 44 45 46)              # 5 training seeds (data splits / weight init)
# 2 presets × 5 run-seeds = 10 models, each evaluated on all 3 datasets
EPOCHS=50
BATCH_SIZE=4
BASE_OUTPUT="./output/experiments"
ARCHITECTURE="unet"
MODEL_TAG="unet"

# Google Drive upload (via rclone) — OFF by default, same as run_experiments.sh.
ENABLE_DRIVE_UPLOAD=false
DRIVE_REMOTE="gdrive:knowledge-distillation-experiments"
# ─────────────────────────────────────────────────────────────────────────────

upload_run_to_drive() {
    local dir="$1"
    local run_name
    run_name="$(basename "$dir")"
    if [[ "$ENABLE_DRIVE_UPLOAD" != "true" ]]; then
        return
    fi
    if ! command -v rclone >/dev/null 2>&1; then
        echo "  ⚠ rclone not found — skipping Drive upload of $run_name"
        return
    fi
    if ! rclone copy "$dir" "$DRIVE_REMOTE/$run_name/" \
        --include "*.csv" --include "*.xlsx" --include "*.json" -q 2>&1; then
        echo "  ⚠ Drive upload failed for $run_name (continuing)"
    else
        echo "  ✓ Uploaded $run_name/ → $DRIVE_REMOTE/$run_name/"
    fi
}

upload_to_drive() {
    local file="$1"
    if [[ "$ENABLE_DRIVE_UPLOAD" != "true" ]]; then
        return
    fi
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

N_MODELS=$(( ${#PRESETS[@]} * ${#RUN_SEEDS[@]} ))
echo "Training $N_MODELS UNet-student models — trained on '$TRAIN_DATASET' only (${#PRESETS[@]} presets × ${#RUN_SEEDS[@]} run-seeds)"
echo "  each evaluated + timed on: ${EVAL_DATASETS[*]}"
echo "  teacher checkpoint seed fixed at $TEACHER_SEED"
echo "  epochs=$EPOCHS  batch_size=$BATCH_SIZE  architecture=$ARCHITECTURE"
echo "  output base: $BASE_OUTPUT"
echo ""

MODEL_NUM=0

for PRESET in "${PRESETS[@]}"; do
    for RUN_SEED in "${RUN_SEEDS[@]}"; do
        MODEL_NUM=$(( MODEL_NUM + 1 ))

        RUN_DIR="$BASE_OUTPUT/run_${MODEL_TAG}_${TRAIN_DATASET}_${PRESET}_runseed${RUN_SEED}"
        CHECKPOINT="$RUN_DIR/best_model.pt"

        echo "══════════════════════════════════════════════════════════════"
        echo "  UNet model $MODEL_NUM / $N_MODELS"
        echo "  train=$TRAIN_DATASET  preset=$PRESET  teacher_seed=$TEACHER_SEED  run_seed=$RUN_SEED"
        echo "  → $RUN_DIR"
        echo "══════════════════════════════════════════════════════════════"

        # ── Train on ACDC only ───────────────────────────────────────────────
        uv run python main.py \
            --dataset     "$TRAIN_DATASET" \
            --architecture "$ARCHITECTURE" \
            --preset      "$PRESET"       \
            --seed        "$TEACHER_SEED" \
            --run-seed    "$RUN_SEED"     \
            --epochs      "$EPOCHS"     \
            --batch-size  "$BATCH_SIZE" \
            --output-dir  "$RUN_DIR"

        # ── Evaluate + time on every eval dataset ────────────────────────────
        for DS in "${EVAL_DATASETS[@]}"; do
            EVAL_DIR="$RUN_DIR/eval_$DS"

            echo "  → Evaluating on $DS …"
            uv run python evaluate.py \
                --dataset     "$DS"        \
                --architecture "$ARCHITECTURE" \
                --preset      "$PRESET"    \
                --seed        "$TEACHER_SEED" \
                --checkpoint  "$CHECKPOINT" \
                --split       test \
                --output-dir  "$EVAL_DIR"
            echo "  ✓ Metrics → $EVAL_DIR/results/eval_summary.csv"

            echo "  → Timing inference on $DS …"
            uv run python time_inference.py \
                --dataset     "$DS"         \
                --architecture "$ARCHITECTURE" \
                --preset      "$PRESET"     \
                --seed        "$TEACHER_SEED" \
                --checkpoint  "$CHECKPOINT" \
                --batch-size  1             \
                --output-dir  "$EVAL_DIR"
            echo "  ✓ Timing → $EVAL_DIR/results/timing_summary.csv"
        done

        # ── Build this experiment's own Excel workbook and upload it ────────
        TIMESTAMP=$(date +%Y%m%d-%H%M%S)
        RUN_EXCEL="$RUN_DIR/kd_${MODEL_TAG}_${TRAIN_DATASET}_${PRESET}_runseed${RUN_SEED}_${TIMESTAMP}.xlsx"
        echo "  → Building workbook for this experiment …"
        uv run python merge_results.py \
            --experiments-dir "$BASE_OUTPUT" \
            --run-glob        "run_${MODEL_TAG}_${TRAIN_DATASET}_${PRESET}_runseed${RUN_SEED}" \
            --output          "$RUN_EXCEL"
        echo "  ✓ Workbook → $RUN_EXCEL"

        upload_run_to_drive "$RUN_DIR"

        # ── Benchmark this freshly-trained student on the Raspberry Pi ──────
        # run_pi_benchmark.sh reads --architecture back out of run_config.json
        # itself (dumped automatically by src/run_io.dump_config), so no
        # extra flag is needed here.
        echo "  → Benchmarking on the Raspberry Pi …"
        if ! ./run_pi_benchmark.sh "$(basename "$RUN_DIR")"; then
            echo "  ⚠ Pi benchmark failed for $(basename "$RUN_DIR") (continuing)"
        fi

        echo ""
    done
done

# ── Merge all UNet-run CSVs into one combined Excel workbook ─────────────────
FINAL_TIMESTAMP=$(date +%Y%m%d-%H%M%S)
FINAL_EXCEL="./output/kd_all_experiments_${MODEL_TAG}_${FINAL_TIMESTAMP}.xlsx"
echo "Merging all UNet-student results into Excel …"
uv run python merge_results.py \
    --experiments-dir "$BASE_OUTPUT" \
    --run-glob        "run_${MODEL_TAG}_*" \
    --output          "$FINAL_EXCEL"

upload_to_drive "$FINAL_EXCEL"

echo ""
echo "All $N_MODELS UNet-student models complete."
echo "Results: $FINAL_EXCEL"
echo "Raw CSVs: $BASE_OUTPUT/run_${MODEL_TAG}_*/eval_*/results/"
