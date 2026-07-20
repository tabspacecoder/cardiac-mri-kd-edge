#!/usr/bin/env bash
set -euo pipefail

# ── Configuration ──────────────────────────────────────────────────────────────
# Train only on ACDC; evaluate + time on all three datasets so mnms/mnms2
# results measure cross-dataset generalization (student never sees them
# during training), not just in-domain performance.
TRAIN_DATASET="acdc"
EVAL_DATASETS=("acdc" "mnms" "mnms2")   # acdc = in-domain, mnms/mnms2 = generalization
PRESETS=("tiny" "small")                # 2 model sizes
TEACHER_SEED=0                          # fixed teacher checkpoint (only 0/1/2 exist on HF; we fix one)
RUN_SEEDS=(42 43 44 45 46)              # 5 training seeds (data splits / weight init) — the diversity axis
# 2 presets × 5 run-seeds = 10 models, each evaluated on all 3 datasets
EPOCHS=50
BATCH_SIZE=4
BASE_OUTPUT="./output/experiments"

# Tag distinguishing this sweep from earlier ones — this version enables
# alpha_block distillation (0.0/disabled before, now on via src/args.py's
# default since it's cheap — reuses the forward pass, no extra cost).
# alpha_attn was tried too but reverted: it recomputes full Q.K attention
# every step on both models and measured ~173s/it (~4 days/model over 50
# epochs) here, way too slow for a 10-model sweep, so it's back to 0.0/off.
# Run dirs/workbooks are named "model2" to keep this apart from any earlier
# "model1" (block+attn both disabled) results already on disk.
MODEL_TAG="model2"

# ── model3: combined multi-dataset training ─────────────────────────────────
# Trains on all 3 datasets together instead of ACDC-only, using the
# multi-teacher trainer (one fine-tuned teacher per dataset, matched per
# batch — see src/trainer.py/src/pipeline.py) that was built earlier and has
# been sitting dormant since the sweep moved to ACDC-only training. Same
# presets/run-seeds/epochs as model2, just a different --dataset list.
# --lazy-teachers keeps only 1 of the 3 teachers resident on GPU at a time
# (swapped via CPU) since holding all 3 at once OOM'd previously.
MODEL3_TAG="model3"
COMBINED_DATASETS=("acdc" "mnms" "mnms2")

# Google Drive upload (via rclone) — OFF by default. Results are always
# saved locally under $BASE_OUTPUT regardless of this setting; Drive is
# purely an optional extra copy. Set to "true" once rclone is actually
# working (run `rclone config` to create a remote named "gdrive", or change
# DRIVE_REMOTE to match yours) if you want the extra off-machine backup.
ENABLE_DRIVE_UPLOAD=false
DRIVE_REMOTE="gdrive:knowledge-distillation-experiments"
# ──────────────────────────────────────────────────────────────────────────────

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

upload_run_to_drive() {
    # Upload every csv/xlsx/json result file for one run into its own Drive
    # subfolder (named after the run), preserving the eval_<dataset>/results/
    # structure underneath it. Model weights (.pt) are intentionally excluded.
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

N_MODELS=$(( ${#PRESETS[@]} * ${#RUN_SEEDS[@]} ))
echo "Training $N_MODELS models — trained on '$TRAIN_DATASET' only (${#PRESETS[@]} presets × ${#RUN_SEEDS[@]} run-seeds)"
echo "  each evaluated + timed on: ${EVAL_DATASETS[*]}"
echo "  teacher checkpoint seed fixed at $TEACHER_SEED"
echo "  epochs=$EPOCHS  batch_size=$BATCH_SIZE"
echo "  output base: $BASE_OUTPUT"
echo ""

MODEL_NUM=0

for PRESET in "${PRESETS[@]}"; do
    for RUN_SEED in "${RUN_SEEDS[@]}"; do
        MODEL_NUM=$(( MODEL_NUM + 1 ))

        RUN_DIR="$BASE_OUTPUT/run_${MODEL_TAG}_${TRAIN_DATASET}_${PRESET}_runseed${RUN_SEED}"
        CHECKPOINT="$RUN_DIR/best_model.pt"

        echo "══════════════════════════════════════════════════════════════"
        echo "  Model $MODEL_NUM / $N_MODELS"
        echo "  train=$TRAIN_DATASET  preset=$PRESET  teacher_seed=$TEACHER_SEED  run_seed=$RUN_SEED"
        echo "  → $RUN_DIR"
        echo "══════════════════════════════════════════════════════════════"

        # ── Train on ACDC only ───────────────────────────────────────────────
        uv run python main.py \
            --dataset    "$TRAIN_DATASET" \
            --preset     "$PRESET"       \
            --seed       "$TEACHER_SEED" \
            --run-seed   "$RUN_SEED"     \
            --epochs     "$EPOCHS"     \
            --batch-size "$BATCH_SIZE" \
            --output-dir "$RUN_DIR"

        # ── Evaluate + time on every eval dataset ────────────────────────────
        # acdc = in-domain check; mnms/mnms2 = cross-dataset generalization,
        # since the student never saw them during training.
        for DS in "${EVAL_DATASETS[@]}"; do
            EVAL_DIR="$RUN_DIR/eval_$DS"

            echo "  → Evaluating on $DS …"
            uv run python evaluate.py \
                --dataset    "$DS"        \
                --preset     "$PRESET"    \
                --seed       "$TEACHER_SEED" \
                --checkpoint "$CHECKPOINT" \
                --output-dir "$EVAL_DIR"
            echo "  ✓ Metrics → $EVAL_DIR/results/eval_summary.csv"

            echo "  → Timing inference on $DS …"
            uv run python time_inference.py \
                --dataset    "$DS"         \
                --preset     "$PRESET"     \
                --seed       "$TEACHER_SEED" \
                --checkpoint "$CHECKPOINT" \
                --batch-size 1             \
                --output-dir "$EVAL_DIR"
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
        echo "  → Benchmarking on the Raspberry Pi …"
        if ! ./run_pi_benchmark.sh "$(basename "$RUN_DIR")"; then
            echo "  ⚠ Pi benchmark failed for $(basename "$RUN_DIR") (continuing)"
        fi

        echo ""
    done
done

# ── model3: train on all 3 datasets combined, evaluate on each separately ────
N3_MODELS=$(( ${#PRESETS[@]} * ${#RUN_SEEDS[@]} ))
echo "══════════════════════════════════════════════════════════════"
echo "Training $N3_MODELS model3 models — trained jointly on ${COMBINED_DATASETS[*]}"
echo "  (multi-teacher: one teacher per dataset, --lazy-teachers to cap GPU mem)"
echo "  each evaluated + timed on: ${EVAL_DATASETS[*]}"
echo "══════════════════════════════════════════════════════════════"
echo ""

MODEL3_NUM=0

for PRESET in "${PRESETS[@]}"; do
    for RUN_SEED in "${RUN_SEEDS[@]}"; do
        MODEL3_NUM=$(( MODEL3_NUM + 1 ))

        RUN_DIR="$BASE_OUTPUT/run_${MODEL3_TAG}_combined_${PRESET}_runseed${RUN_SEED}"
        CHECKPOINT="$RUN_DIR/best_model.pt"

        echo "══════════════════════════════════════════════════════════════"
        echo "  model3 $MODEL3_NUM / $N3_MODELS"
        echo "  train=${COMBINED_DATASETS[*]}  preset=$PRESET  teacher_seed=$TEACHER_SEED  run_seed=$RUN_SEED"
        echo "  → $RUN_DIR"
        echo "══════════════════════════════════════════════════════════════"

        # ── Train on all 3 datasets combined (one teacher per dataset) ──────
        uv run python main.py \
            --dataset       "${COMBINED_DATASETS[@]}" \
            --preset        "$PRESET"       \
            --seed          "$TEACHER_SEED" \
            --run-seed      "$RUN_SEED"     \
            --epochs        "$EPOCHS"     \
            --batch-size    "$BATCH_SIZE" \
            --lazy-teachers \
            --output-dir    "$RUN_DIR"

        # ── Evaluate + time on every dataset separately ──────────────────────
        for DS in "${EVAL_DATASETS[@]}"; do
            EVAL_DIR="$RUN_DIR/eval_$DS"

            echo "  → Evaluating on $DS …"
            uv run python evaluate.py \
                --dataset    "$DS"        \
                --preset     "$PRESET"    \
                --seed       "$TEACHER_SEED" \
                --checkpoint "$CHECKPOINT" \
                --output-dir "$EVAL_DIR"
            echo "  ✓ Metrics → $EVAL_DIR/results/eval_summary.csv"

            echo "  → Timing inference on $DS …"
            uv run python time_inference.py \
                --dataset    "$DS"         \
                --preset     "$PRESET"     \
                --seed       "$TEACHER_SEED" \
                --checkpoint "$CHECKPOINT" \
                --batch-size 1             \
                --output-dir "$EVAL_DIR"
            echo "  ✓ Timing → $EVAL_DIR/results/timing_summary.csv"
        done

        # ── Build this experiment's own Excel workbook and upload it ────────
        TIMESTAMP=$(date +%Y%m%d-%H%M%S)
        RUN_EXCEL="$RUN_DIR/kd_${MODEL3_TAG}_combined_${PRESET}_runseed${RUN_SEED}_${TIMESTAMP}.xlsx"
        echo "  → Building workbook for this experiment …"
        uv run python merge_results.py \
            --experiments-dir "$BASE_OUTPUT" \
            --run-glob        "run_${MODEL3_TAG}_combined_${PRESET}_runseed${RUN_SEED}" \
            --output          "$RUN_EXCEL"
        echo "  ✓ Workbook → $RUN_EXCEL"

        upload_run_to_drive "$RUN_DIR"

        # ── Benchmark this freshly-trained student on the Raspberry Pi ──────
        echo "  → Benchmarking on the Raspberry Pi …"
        if ! ./run_pi_benchmark.sh "$(basename "$RUN_DIR")"; then
            echo "  ⚠ Pi benchmark failed for $(basename "$RUN_DIR") (continuing)"
        fi

        echo ""
    done
done

# ── Merge all CSVs into one combined Excel workbook ───────────────────────────
TOTAL_MODELS=$(( N_MODELS + N3_MODELS ))
FINAL_TIMESTAMP=$(date +%Y%m%d-%H%M%S)
FINAL_EXCEL="./output/kd_all_experiments_${MODEL_TAG}_${MODEL3_TAG}_${FINAL_TIMESTAMP}.xlsx"
echo "Merging all results into Excel …"
uv run python merge_results.py \
    --experiments-dir "$BASE_OUTPUT" \
    --output          "$FINAL_EXCEL"

upload_to_drive "$FINAL_EXCEL"

echo ""
echo "All $TOTAL_MODELS models complete ($N_MODELS $MODEL_TAG + $N3_MODELS $MODEL3_TAG)."
echo "Results: $FINAL_EXCEL"
echo "Raw CSVs: $BASE_OUTPUT/run_*/eval_*/results/"
