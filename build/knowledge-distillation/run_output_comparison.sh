#!/usr/bin/env bash
# Generate 3 separate side-by-side comparison GIFs (image | ground truth |
# prediction, per slice) for the SAME held-out ACDC test patient:
#   - teacher        -> run locally on this machine
#   - tiny student   -> run ON the Raspberry Pi itself (over SSH)
#   - small student  -> run ON the Raspberry Pi itself (over SSH)
#
# The tiny/small predictions genuinely come from the Pi's own hardware/Python
# env, not a local copy of the checkpoint — predict_sample.py is executed
# remotely via ssh, and only the small resulting sample.npz (image/label/
# prediction arrays) is rsynced back here to build the GIF.
#
# Assumes: the project is already pulled on the Pi, and the tiny/small
# checkpoints below have already been shipped there (true for any run that
# run_pi_benchmark.sh has already benchmarked).
#
# Usage: ./run_output_comparison.sh
set -euo pipefail

# ── CONFIG (mirrors run_pi_benchmark.sh) ────────────────────────────────────
PI_USER="USERNAME"
PI_HOST="HOSTNAME"
PI_PORT="22"
SSH_KEY=""                       # path to identity file, or "" for default
REMOTE_DIR="~/2026-mcm-medical-imaging/build/knowledge-distillation"

# DATASET controls which images/labels are loaded AND which teacher checkpoint
# is used (load_teacher fetches a checkpoint fine-tuned specifically for this
# dataset). TINY_RUN/SMALL_RUN always point at ACDC-trained student
# checkpoints regardless of DATASET, so setting DATASET="mnms" gives you a
# genuine cross-dataset generalization comparison: the MNMS-specific
# fine-tuned teacher (in-domain) vs. the ACDC-only-trained students fed MNMS
# images they never trained on (out-of-domain) — the same convention already
# used for doc.tex's tab:accuracy-mnms. SPLIT_SEED only matters for ACDC
# (its split is RNG-seeded); MNMS/MNMS2 use fixed pre-defined splits so the
# seed is a no-op for them, and predict_sample.py falls back to their
# validation split automatically since they have no dedicated test set.
DATASET="mnms"                   # "acdc" or "mnms" (mnms2 also works)
VIEW="sax"
TEACHER_SEED=0
SPLIT_SEED=42                    # same seed for every model -> identical patient (ACDC only)
TINY_RUN="run_model2_acdc_tiny_runseed42"
SMALL_RUN="run_model2_acdc_small_runseed42"
PATIENT_INDEX=0                  # 0 = first patient in the relevant split

OUT_DIR="./output/gif_compare/$DATASET"
REMOTE_OUT_DIR="output/gif_compare/$DATASET"
GIF_FPS=4
# ─────────────────────────────────────────────────────────────────────────────

SSH_OPTS=(-p "$PI_PORT")
[[ -n "$SSH_KEY" ]] && SSH_OPTS+=(-i "$SSH_KEY")
PI_TARGET="$PI_USER@$PI_HOST"
RSYNC_RSH="ssh ${SSH_OPTS[*]}"

mkdir -p "$OUT_DIR/teacher" "$OUT_DIR/tiny" "$OUT_DIR/small"

# predict_sample.py only exists on THIS machine so far — push it to the Pi
# before trying to run it there. Piped directly over ssh (not rsync): rsync
# was demonstrated unreliable for detecting file changes earlier in this
# project, so a direct byte-stream copy is used instead for safety.
echo "== Pushing predict_sample.py to the Pi =="
ssh "${SSH_OPTS[@]}" "$PI_TARGET" "mkdir -p $REMOTE_DIR" < /dev/null
ssh "${SSH_OPTS[@]}" "$PI_TARGET" "cat > $REMOTE_DIR/predict_sample.py" < predict_sample.py

echo ""
echo "== [1/3] Teacher — running locally =="
uv run python predict_sample.py \
    --model teacher --dataset "$DATASET" --view "$VIEW" \
    --seed "$TEACHER_SEED" --split-seed "$SPLIT_SEED" \
    --patient-index "$PATIENT_INDEX" \
    --output-dir "$OUT_DIR/teacher"

echo ""
echo "== [2/3] Tiny student — running ON the Raspberry Pi =="
ssh "${SSH_OPTS[@]}" "$PI_TARGET" \
    "cd $REMOTE_DIR && uv run python predict_sample.py \
        --model student --preset tiny --dataset $DATASET --view $VIEW \
        --checkpoint output/experiments/$TINY_RUN/best_model.pt \
        --split-seed $SPLIT_SEED --patient-index $PATIENT_INDEX \
        --output-dir $REMOTE_OUT_DIR/tiny"
rsync -avz -e "$RSYNC_RSH" "$PI_TARGET:$REMOTE_DIR/$REMOTE_OUT_DIR/tiny/sample.npz" "$OUT_DIR/tiny/sample.npz"

echo ""
echo "== [3/3] Small student — running ON the Raspberry Pi =="
ssh "${SSH_OPTS[@]}" "$PI_TARGET" \
    "cd $REMOTE_DIR && uv run python predict_sample.py \
        --model student --preset small --dataset $DATASET --view $VIEW \
        --checkpoint output/experiments/$SMALL_RUN/best_model.pt \
        --split-seed $SPLIT_SEED --patient-index $PATIENT_INDEX \
        --output-dir $REMOTE_OUT_DIR/small"
rsync -avz -e "$RSYNC_RSH" "$PI_TARGET:$REMOTE_DIR/$REMOTE_OUT_DIR/small/sample.npz" "$OUT_DIR/small/sample.npz"

echo ""
echo "== Building GIFs locally from the saved arrays =="
uv run python make_gif.py --npz "$OUT_DIR/teacher/sample.npz" --output "$OUT_DIR/teacher.gif" --title "Teacher"        --fps "$GIF_FPS"
uv run python make_gif.py --npz "$OUT_DIR/tiny/sample.npz"    --output "$OUT_DIR/tiny.gif"    --title "Tiny (Pi)"     --fps "$GIF_FPS"
uv run python make_gif.py --npz "$OUT_DIR/small/sample.npz"   --output "$OUT_DIR/small.gif"   --title "Small (Pi)"    --fps "$GIF_FPS"

echo ""
echo "Done:"
echo "  $OUT_DIR/teacher.gif"
echo "  $OUT_DIR/tiny.gif"
echo "  $OUT_DIR/small.gif"
