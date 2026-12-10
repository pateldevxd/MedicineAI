#!/usr/bin/env bash
# Fine-tune every model of the ensemble on the scene crops (scripts/make_scene_crops.py), one after
# the other, each with its own validation fold. Run it as a service that restarts on failure:
#
#   systemd-run --user --unit=medicineai-queue -p Restart=on-failure -p RestartSec=60 \
#       /home/deep/MedicineAI/scripts/train_queue.sh
#
# A finished run (trained_model.pth present) is skipped and an interrupted one resumes from its
# checkpoint (train_jetson.sh with RUN_NAME), so a restart continues where it stopped.
# Progress: classification_results/train_queue.log, and each run's stdout.log.
set -euo pipefail

PROJECT=/home/deep/MedicineAI
RESULTS=$PROJECT/classification_results
CSV=$PROJECT/datasets/scene_crops_folds
LOG=$RESULTS/train_queue.log

# run name | start from (run dir) | validation fold | backbone | batch | max epochs | learning rate
JOBS=(
  "r101_v3_max|r101_scene_ft|3|resnet101|24|30|2.5e-5"
  "r101_v0_max|cv_val0_resnet101_bs32_amp|0|resnet101|24|45|5e-5"
  "r50_v3_max|jetson_bs32_amp_202612052116|3|resnet50|32|45|5e-5"
  "r50_v0_max|cv_val0_bs32_amp|0|resnet50|32|45|5e-5"
  "r50_v1_max|cv_val1_bs32_amp|1|resnet50|32|45|5e-5"
  "r50_v2_max|cv_val2_bs32_amp|2|resnet50|32|45|5e-5"
)

for job in "${JOBS[@]}"; do
    IFS='|' read -r name start fold net batch epochs lr <<< "$job"
    if [[ -f $RESULTS/$name/trained_model.pth ]]; then
        echo "$(date '+%F %T') skip $name (done)" >> "$LOG"
        continue
    fi
    echo "$(date '+%F %T') start $name (from $start, val fold $fold, $net, batch $batch, $epochs epochs, lr $lr)" >> "$LOG"
    FOREGROUND=1 NETWORK=$net BATCH_SIZE=$batch MAX_EPOCHS=$epochs RUN_NAME=$name \
    EXTRA_ARGS="--load_mod $RESULTS/$start/best_model.pth --init_lr $lr --all_imgs_csv $CSV/val$fold/all.csv --val_imgs_csv $CSV/val$fold/val.csv" \
        "$PROJECT/scripts/train_jetson.sh"
    echo "$(date '+%F %T') done $name: $(grep 'Best model saved' "$RESULTS/$name/stdout.log" | tail -1)" >> "$LOG"
done
echo "$(date '+%F %T') queue finished" >> "$LOG"
