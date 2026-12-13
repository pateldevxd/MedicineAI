#!/usr/bin/env bash
# Fine-tune the served scene ensemble again with phone-photo augmentation (blur, motion blur,
# dimming, JPEG; MEDICINEAI_PHOTO_AUG=1) and checkpoints chosen by validation top-1
# (MEDICINEAI_SELECT_METRIC=top1-acc), one model after the other.
# Each run has its own validation fold. Run it as a service that restarts on failure:
#
#   systemd-run --user --unit=medicineai-photo -p Restart=on-failure -p RestartSec=60 \
#       /home/deep/MedicineAI/scripts/train_queue_photo.sh
#
# A finished run (trained_model.pth present) is skipped and an interrupted one resumes from its
# checkpoint (train_jetson.sh with RUN_NAME), so a restart continues where it stopped.
# Progress: classification_results/train_queue_photo.log, and each run's stdout.log.
set -euo pipefail

PROJECT=/home/deep/MedicineAI
RESULTS=$PROJECT/classification_results
CSV=$PROJECT/datasets/scene_crops_folds
LOG=$RESULTS/train_queue_photo.log

# run name | start from (run dir) | validation fold | backbone | batch | max epochs | learning rate
JOBS=(
  "r101_s_photo|r101_scene_ft|3|resnet101|24|12|2.5e-5"
  "r50_v2_photo|r50_v2_max|2|resnet50|32|12|2.5e-5"
  "r50_v1_photo|r50_v1_max|1|resnet50|32|12|2.5e-5"
  "r50_v3_photo|r50_v3_max|3|resnet50|32|12|2.5e-5"
  "r101_v0_photo|r101_v0_max|0|resnet101|24|20|5e-5"
)
export MEDICINEAI_PHOTO_AUG=1 MEDICINEAI_SELECT_METRIC=top1-acc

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
