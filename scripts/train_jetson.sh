#!/usr/bin/env bash
# Launch (or resume) ePillID multihead training on the Jetson inside tmux.
#
#   scripts/train_jetson.sh                      # new run, timestamped dir
#   scripts/train_jetson.sh <existing_run_dir>   # resume from <run_dir>/last_checkpoint.pth
#
# Override defaults via env vars, e.g. BATCH_SIZE=24 MAX_EPOCHS=100 scripts/train_jetson.sh
# FOREGROUND=1 runs in this process instead of tmux (for a systemd service, e.g.
#   systemd-run --user --unit=medicineai-train -E FOREGROUND=1 -E NETWORK=resnet101 scripts/train_jetson.sh).
# NETWORK selects the backbone (resnet50, resnet101, resnet152); non-default ones are named in the run dir.
# RUN_NAME names a new run dir (classification_results/<RUN_NAME>), resumed if it has a checkpoint; EXTRA_ARGS go to train_nocv.py as they are,
# e.g. EXTRA_ARGS="--load_mod <run>/best_model.pth --init_lr 5e-5" to fine-tune.
set -euo pipefail

PROJECT=/home/deep/MedicineAI
SESSION=${SESSION:-medicineai}
BATCH_SIZE=${BATCH_SIZE:-32}
MAX_EPOCHS_ENV=${MAX_EPOCHS:-}
MAX_EPOCHS=${MAX_EPOCHS:-150}
# RAM is shared with the GPU on the Jetson: extra loader workers got ResNet-101 OOM-killed
NUM_WORKERS=${NUM_WORKERS:-0}
VAL_EVERY=${VAL_EVERY:-2}
SEED=${SEED:-0}
NETWORK=${NETWORK:-resnet50}
EXTRA_ARGS=${EXTRA_ARGS:-}

# a named run that already has a checkpoint resumes (so a restarted service continues)
if [[ $# -eq 0 && -n ${RUN_NAME:-} && -f $PROJECT/classification_results/${RUN_NAME}/last_checkpoint.pth ]]; then
    set -- "$PROJECT/classification_results/$RUN_NAME"
fi

if [[ $# -ge 1 ]]; then
    # relative paths are taken from the project, since a systemd service starts in $HOME
    RUN_DIR=$(cd "$PROJECT" && realpath "$1")
    [[ -f "$RUN_DIR/last_checkpoint.pth" ]] || { echo "No last_checkpoint.pth in $RUN_DIR"; exit 1; }
    RUN_ARGS="--resume $RUN_DIR/last_checkpoint.pth"
    # a resumed run keeps the backbone it was started with
    NETWORK=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('appearance_network', 'resnet50'))" "$RUN_DIR/config.json")
    # ...and its epoch budget, unless MAX_EPOCHS is given
    [[ -n $MAX_EPOCHS_ENV ]] || MAX_EPOCHS=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('max_epochs', 150))" "$RUN_DIR/config.json")
else
    NET_TAG=$([[ $NETWORK == resnet50 ]] && echo "" || echo "${NETWORK}_")
    RUN_DIR=$PROJECT/classification_results/${RUN_NAME:-jetson_${NET_TAG}bs${BATCH_SIZE}_amp_$(date +%Y%m%d%H%M)}
    mkdir -p "$RUN_DIR"
    RUN_ARGS="--run_dir $RUN_DIR"
fi

if [[ ${FOREGROUND:-0} != 1 ]] && tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session '$SESSION' already exists; attach with: tmux attach -t $SESSION"; exit 1
fi

STAMP=$(date +%Y%m%d%H%M%S)
LAUNCH=$RUN_DIR/launch_$STAMP.sh
cat > "$LAUNCH" <<EOS
#!/usr/bin/env bash
cd $PROJECT
source .venv/bin/activate
export MEDICINEAI_SKIP_HOLDOUT=1 MEDICINEAI_LOG_DIR=$RUN_DIR PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX=\${MALLOC_ARENA_MAX:-2}  # fewer glibc arenas, less RAM
tegrastats --interval 10000 --logfile $RUN_DIR/tegrastats_$STAMP.log &
TEGRA_PID=\$!
python code/ePillID-benchmark/src/train_nocv.py \\
  --data_root_dir $PROJECT/datasets/ePillID/ePillID_data \\
  --label_encoder folds/pilltypeid_nih_sidelbls0.01_metric_5folds/base/label_encoder.pickle \\
  --results_dir $PROJECT/classification_results \\
  --appearance_network $NETWORK --batch_size $BATCH_SIZE --max_epochs $MAX_EPOCHS --amp 1 \\
  --num_workers $NUM_WORKERS --val_every $VAL_EVERY --seed $SEED --supress_warnings \\
  $RUN_ARGS $EXTRA_ARGS 2>&1 | tee -a $RUN_DIR/stdout.log
CODE=\${PIPESTATUS[0]}
echo "EXIT CODE: \$CODE at \$(date)" | tee -a $RUN_DIR/stdout.log
kill \$TEGRA_PID 2>/dev/null || true
# a service reports the training's exit code; in tmux keep a shell open
[[ ${FOREGROUND:-0} == 1 ]] && exit \$CODE
exec bash
EOS
chmod +x "$LAUNCH"
echo "Run dir: $RUN_DIR"
if [[ ${FOREGROUND:-0} == 1 ]]; then exec "$LAUNCH" </dev/null; fi
tmux new-session -d -s "$SESSION" "$LAUNCH"
echo "Attach:  tmux attach -t $SESSION   (detach: Ctrl-b d)"
echo "Resume:  scripts/train_jetson.sh $RUN_DIR"
