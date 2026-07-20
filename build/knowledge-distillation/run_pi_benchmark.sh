#!/usr/bin/env bash
# Send trained student checkpoints to a Raspberry Pi, time inference there,
# and pull the results back.
#
# Assumes the project (code + Python env) is already pulled/set up on the Pi.
# This script only ships the best_model.pt from every run + its run_config.json,
# runs time_inference.py --skip-teacher remotely for each run/dataset, rsyncs
# the timing CSVs/XLSX back here, merges them into one workbook with
# merge_results.py, and uploads the results to Google Drive (via rclone).
#
# Called automatically by run_experiments.sh after each model finishes
# training, so every freshly-trained student gets Pi-timed right away. Can
# also be run standalone at any time to (re)benchmark existing checkpoints.
#
# Usage:
#   ./run_pi_benchmark.sh                 # benchmark every run under output/experiments
#   ./run_pi_benchmark.sh run_acdc_tiny_runseed42   # exactly one run (smoke test)
#   ./run_pi_benchmark.sh '*_tiny_*'      # glob pattern — e.g. every tiny-preset run
#   (quote glob patterns so the shell doesn't expand them before this script sees them)
#
# Fill in the CONFIG section below before running.
set -uo pipefail

# ── CONFIG ──────────────────────────────────────────────────────────────────
PI_USER="USERNAME"                       # SSH user on the Pi
PI_HOST="HOSTNAME"        # hostname or IP of the Pi
PI_PORT="22"
SSH_KEY=""                         # path to identity file, or "" for default
REMOTE_DIR="~/2026-mcm-medical-imaging/build/knowledge-distillation"   # project dir on the Pi (already pulled/set up)

LOCAL_EXPERIMENTS_DIR="./output/experiments"   # where run_experiments.sh writes runs
LOCAL_ROOT_RUN_DIR="./output"                  # a lone ad-hoc run (main.py without --output-dir override), if present
LOCAL_RESULTS_DIR="./output/pi_results"        # where results are collected back to

BATCH_SIZE=1
N_WARMUP=5

# Google Drive upload (via rclone) — OFF by default. Results are always
# fetched to $LOCAL_RESULTS_DIR regardless of this setting; Drive is purely
# an optional extra copy. Set to "true" once rclone is actually working.
ENABLE_DRIVE_UPLOAD=false
DRIVE_REMOTE="gdrive:pi-benchmark-results"
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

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
    # structure underneath it.
    local dir="$1"
    local run_name
    run_name="$(basename "$dir")"
    [[ -d "$dir" ]] || return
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

SSH_OPTS=(-p "$PI_PORT")
[[ -n "$SSH_KEY" ]] && SSH_OPTS+=(-i "$SSH_KEY")
PI_TARGET="$PI_USER@$PI_HOST"
RSYNC_RSH="ssh ${SSH_OPTS[*]}"

ONLY_RUN="${1:-}"
FAILED=()

read_config() {
    # Prints: "space-separated datasets|view|seed|preset|task|architecture"
    # architecture defaults to "convunetr" for run_config.json files written
    # before the --architecture flag existed (src/args.py), so old runs still
    # benchmark correctly.
    python3 - "$1" <<'PYEOF'
import json, sys
cfg = json.load(open(sys.argv[1]))
arch = cfg.get("architecture", "convunetr")
print(f'{" ".join(cfg["dataset"])}|{cfg["views"][0]}|{cfg["seed"]}|{cfg["preset"]}|{cfg["task"]}|{arch}')
PYEOF
}

# ── Discover local runs (dir containing both best_model.pt and run_config.json) ─
RUN_DIRS=()
if [[ -d "$LOCAL_EXPERIMENTS_DIR" ]]; then
    while IFS= read -r d; do RUN_DIRS+=("$d"); done \
        < <(find "$LOCAL_EXPERIMENTS_DIR" -mindepth 1 -maxdepth 1 -type d -name 'run_*' | sort)
fi
if [[ -f "$LOCAL_ROOT_RUN_DIR/best_model.pt" && -f "$LOCAL_ROOT_RUN_DIR/run_config.json" ]]; then
    RUN_DIRS+=("$LOCAL_ROOT_RUN_DIR")
fi

if [[ -n "$ONLY_RUN" ]]; then
    filtered=()
    for d in "${RUN_DIRS[@]}"; do
        # Unquoted $ONLY_RUN on the right of == enables bash glob matching
        # (e.g. '*_tiny_*'), while still matching an exact name literally.
        [[ "$(basename "$d")" == $ONLY_RUN ]] && filtered+=("$d")
    done
    RUN_DIRS=("${filtered[@]}")
fi

if [[ ${#RUN_DIRS[@]} -eq 0 ]]; then
    echo "No runs found (looked in $LOCAL_EXPERIMENTS_DIR and $LOCAL_ROOT_RUN_DIR)." >&2
    exit 1
fi

echo "Found ${#RUN_DIRS[@]} run(s) to benchmark on the Pi:"
for d in "${RUN_DIRS[@]}"; do echo "  $(basename "$d")"; done
echo ""

# ── Step 1: scp/rsync only the checkpoints + configs we need ────────────────
# Note: $REMOTE_DIR is intentionally left unquoted in remote commands below so
# a leading "~" still expands on the Pi's shell (it must not contain spaces).
echo "→ Sending checkpoints to $PI_TARGET:$REMOTE_DIR …"
ssh "${SSH_OPTS[@]}" "$PI_TARGET" "mkdir -p $REMOTE_DIR"
CKPT_PATHS=()
for d in "${RUN_DIRS[@]}"; do
    rel="${d#./}"
    CKPT_PATHS+=("$rel/best_model.pt" "$rel/run_config.json")
done
rsync -avzR -e "$RSYNC_RSH" "${CKPT_PATHS[@]}" "$PI_TARGET:$REMOTE_DIR/"

# Forward HF_TOKEN if set locally, so dataset downloads on the Pi get higher rate limits.
ENV_PREFIX=""
[[ -n "${HF_TOKEN:-}" ]] && ENV_PREFIX="HF_TOKEN='$HF_TOKEN' "

# ── Step 2: run time_inference.py on the Pi, once per run × dataset ────────
N=0
for d in "${RUN_DIRS[@]}"; do
    run_name="$(basename "$d")"
    rel="${d#./}"
    cfg_line="$(read_config "$d/run_config.json")"
    IFS='|' read -r datasets_str view seed preset task architecture <<< "$cfg_line"
    read -ra datasets <<< "$datasets_str"

    for ds in "${datasets[@]}"; do
        N=$((N + 1))
        echo ""
        echo "══ [$N] $run_name — dataset=$ds view=$view seed=$seed preset=$preset architecture=$architecture ══"
        out_dir="output/pi_bench/$run_name/eval_$ds"
        cmd="cd $REMOTE_DIR && ${ENV_PREFIX}uv run python time_inference.py \
            --dataset $ds --view $view --seed $seed --preset $preset --task $task \
            --architecture $architecture \
            --checkpoint '$rel/best_model.pt' --batch-size $BATCH_SIZE --n-warmup $N_WARMUP \
            --skip-teacher --output-dir '$out_dir'"
        if ! ssh "${SSH_OPTS[@]}" "$PI_TARGET" "$cmd"; then
            echo "  ⚠ FAILED: $run_name / $ds (continuing)" >&2
            FAILED+=("$run_name/$ds")
        fi
    done
done

# ── Step 3: pull results back ────────────────────────────────────────────────
echo ""
echo "→ Fetching results back to $LOCAL_RESULTS_DIR …"
mkdir -p "$LOCAL_RESULTS_DIR"
rsync -avz -e "$RSYNC_RSH" "$PI_TARGET:$REMOTE_DIR/output/pi_bench/" "$LOCAL_RESULTS_DIR/"

# ── Step 4: merge into one workbook (reuses the existing merge script) ─────
TIMESTAMP=$(date +%Y%m%d-%H%M%S)
MERGED="$LOCAL_RESULTS_DIR/pi_benchmark_${TIMESTAMP}.xlsx"
if command -v uv >/dev/null 2>&1; then
    echo "→ Merging results into $MERGED …"
    uv run python merge_results.py --experiments-dir "$LOCAL_RESULTS_DIR" --output "$MERGED"
fi

# ── Step 5: upload results to Google Drive, one folder per run ──────────────
echo ""
echo "→ Uploading results to $DRIVE_REMOTE …"
for d in "${RUN_DIRS[@]}"; do
    run_name="$(basename "$d")"
    upload_run_to_drive "$LOCAL_RESULTS_DIR/$run_name"
done
[[ -f "$MERGED" ]] && upload_to_drive "$MERGED"

echo ""
echo "Done. $((N - ${#FAILED[@]})) / $N timing runs succeeded."
if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "Failed:"
    printf '  %s\n' "${FAILED[@]}"
fi
echo "Raw CSVs: $LOCAL_RESULTS_DIR/run_*/eval_*/results/timing_summary.csv"
[[ -f "$MERGED" ]] && echo "Workbook: $MERGED"
