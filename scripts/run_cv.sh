#!/usr/bin/env bash
# Unattended ePillID cross-validation on the Jetson (the benchmark's protocol, as in train_cv.py):
# fold 4 is the fixed held-out test set; one model is trained per validation fold (0-3),
# each validation fold choosing that model's best checkpoint. Results are mean +- std over folds.
#
# The fold-3 model is the main run (classification_results/jetson_bs32_amp_202612052116),
# so by default this trains validation folds 0, 1 and 2, one after another:
#   train (resuming from last_checkpoint.pth after a crash, up to MAX_ATTEMPTS times)
#   -> held-out test with scripts/evaluate_holdout.py -> next fold
# and finally prints scripts/summarize_cv.py. Finished folds are skipped, so re-running the
# script continues where it stopped.
#
#   scripts/run_cv.sh                 # start in tmux session 'medicineai-cv'
#   scripts/run_cv.sh --foreground    # run in the current shell
# Env overrides: VAL_FOLDS="0 1 2" MAX_EPOCHS=120 BATCH_SIZE=32 RESULTS_DIR=... MAX_ATTEMPTS=3
# NETWORK=resnet101 trains another backbone into cv_val<k>_resnet101_bs32_amp (no loader workers,
# since RAM is shared with the GPU); the ResNet50 summary at the end covers only ResNet50 runs.
set -uo pipefail

PROJECT=/home/deep/MedicineAI
SESSION=${SESSION:-medicineai-cv}
VAL_FOLDS=${VAL_FOLDS:-"0 1 2"}
TEST_FOLD=4
MAX_EPOCHS=${MAX_EPOCHS:-120}
BATCH_SIZE=${BATCH_SIZE:-32}
NETWORK=${NETWORK:-resnet50}
NET_TAG=$([[ $NETWORK == resnet50 ]] && echo "" || echo "${NETWORK}_")
NUM_WORKERS=${NUM_WORKERS:-$([[ $NETWORK == resnet50 ]] && echo 1 || echo 0)}
export MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX:-2}  # fewer glibc arenas, less RAM
VAL_EVERY=${VAL_EVERY:-2}
SEED=${SEED:-0}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-3}
RESULTS_DIR=${RESULTS_DIR:-$PROJECT/classification_results}
FOLDS=folds/pilltypeid_nih_sidelbls0.01_metric_5folds/base
PREFIX=pilltypeid_nih_sidelbls0.01_metric_5folds
LOG=$RESULTS_DIR/cv_run.log

if [[ "${1:-}" != "--foreground" ]]; then
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        echo "tmux session '$SESSION' already exists; attach with: tmux attach -t $SESSION"; exit 1
    fi
    tmux new-session -d -s "$SESSION" \
        "VAL_FOLDS='$VAL_FOLDS' NETWORK=$NETWORK MAX_EPOCHS=$MAX_EPOCHS BATCH_SIZE=$BATCH_SIZE NUM_WORKERS=$NUM_WORKERS \
         VAL_EVERY=$VAL_EVERY SEED=$SEED MAX_ATTEMPTS=$MAX_ATTEMPTS RESULTS_DIR='$RESULTS_DIR' \
         '$0' --foreground; exec bash"
    echo "Started cross-validation in tmux session '$SESSION' (folds: $VAL_FOLDS, max $MAX_EPOCHS epochs each)"
    echo "Progress: tail -f $LOG     Attach: tmux attach -t $SESSION   (detach: Ctrl-b d)"
    exit 0
fi

cd "$PROJECT"
source .venv/bin/activate
mkdir -p "$RESULTS_DIR"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

log "cross-validation start ($NETWORK): val folds '$VAL_FOLDS', test fold $TEST_FOLD, max $MAX_EPOCHS epochs, batch $BATCH_SIZE"
for VAL in $VAL_FOLDS; do
    RUN_DIR=$RESULTS_DIR/cv_val${VAL}_${NET_TAG}bs${BATCH_SIZE}_amp
    mkdir -p "$RUN_DIR"
    if [[ -f "$RUN_DIR/holdout_fold${TEST_FOLD}_metrics.json" ]]; then
        log "fold $VAL: already finished, skipping"; continue
    fi

    attempt=0
    while [[ ! -f "$RUN_DIR/training_done" && $attempt -lt $MAX_ATTEMPTS ]]; do
        attempt=$((attempt + 1))
        if [[ -f "$RUN_DIR/last_checkpoint.pth" ]]; then
            RUN_ARGS=(--resume "$RUN_DIR/last_checkpoint.pth"); mode="resume"
        else
            RUN_ARGS=(--run_dir "$RUN_DIR"); mode="new"
        fi
        log "fold $VAL: training attempt $attempt/$MAX_ATTEMPTS ($mode) -> $RUN_DIR"
        STAMP=$(date +%Y%m%d%H%M%S)
        tegrastats --interval 10000 --logfile "$RUN_DIR/tegrastats_$STAMP.log" &
        TEGRA_PID=$!
        MEDICINEAI_SKIP_HOLDOUT=1 MEDICINEAI_LOG_DIR=$RUN_DIR PYTHONUNBUFFERED=1 \
        python code/ePillID-benchmark/src/train_nocv.py \
            --data_root_dir "$PROJECT/datasets/ePillID/ePillID_data" \
            --label_encoder $FOLDS/label_encoder.pickle \
            --val_imgs_csv $FOLDS/${PREFIX}_${VAL}.csv \
            --test_imgs_csv $FOLDS/${PREFIX}_${TEST_FOLD}.csv \
            --results_dir "$RESULTS_DIR" \
            --appearance_network "$NETWORK" --batch_size "$BATCH_SIZE" --max_epochs "$MAX_EPOCHS" --amp 1 \
            --num_workers "$NUM_WORKERS" --val_every "$VAL_EVERY" --seed "$SEED" --supress_warnings \
            "${RUN_ARGS[@]}" 2>&1 | tee -a "$RUN_DIR/stdout.log"
        code=${PIPESTATUS[0]}
        kill "$TEGRA_PID" 2>/dev/null || true
        echo "EXIT CODE: $code at $(date)" >> "$RUN_DIR/stdout.log"
        if [[ $code -eq 0 ]]; then
            touch "$RUN_DIR/training_done"; log "fold $VAL: training finished"
        else
            log "fold $VAL: training exited with code $code"; sleep 60
        fi
    done

    if [[ ! -f "$RUN_DIR/training_done" ]]; then
        log "fold $VAL: giving up after $MAX_ATTEMPTS attempts; continuing with the next fold"; continue
    fi
    log "fold $VAL: held-out test on fold $TEST_FOLD"
    python scripts/evaluate_holdout.py "$RUN_DIR" --val_fold "$VAL" --fold "$TEST_FOLD" 2>&1 \
        | grep -v "torch.Size" | tail -9 | tee -a "$LOG"
done

if [[ $NETWORK == resnet50 ]]; then
    log "cross-validation summary"
    python scripts/summarize_cv.py --results_dir "$RESULTS_DIR" 2>&1 | tee -a "$LOG"
else
    log "$NETWORK folds done; held-out results are in each run's holdout_fold${TEST_FOLD}_metrics.json"
fi
log "cross-validation done"
