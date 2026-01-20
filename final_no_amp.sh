#!/bin/bash
set -e

python main.py \
  --mode train \
  --exper-name FINAL_PUSH_UAR70_seed42 \
  --gpu mps \
  --epochs 70 \
  --batch-size 8 \
  --workers 4 \
  --gradient-accumulation-steps 1 \
  --use-amp False \
  \
  --lr 3e-4 \
  --lr-image-encoder 1e-6 \
  --lr-prompt-learner 1e-4 \
  --weight-decay 1e-3 \
  --momentum 0.9 \
  --milestones 30 50 \
  --gamma 0.1 \
  \
  --temporal-layers 2 \
  --num-segments 16 \
  --duration 1 \
  --image-size 224 \
  --seed 42 \
  --print-freq 10 \
  \
  --root-dir ./ \
  --train-annotation ./RAER/annotation/train_80.txt \
  --val-annotation ./RAER/annotation/val_20.txt \
  --test-annotation ./RAER/annotation/test.txt \
  --data-percentage 1.0 \
  \
  --clip-path ViT-B/32 \
  --bounding-box-face RAER/bounding_box/face.json \
  --bounding-box-body RAER/bounding_box/body.json \
  \
  --text-type prompt_ensemble \
  --contexts-number 8 \
  --class-token-position end \
  --class-specific-contexts True \
  --load_and_tune_prompt_learner True \
  \
  --lambda-mi 0.2 \
  --lambda-dc 0.5 \
  --mi-warmup 3 \
  --mi-ramp 8 \
  --dc-warmup 5 \
  --dc-ramp 10 \
  \
  --use-focal-loss True \
  --focal-gamma 2.0 \
  --label-smoothing 0.2 \
  --semantic-smoothing True \
  --smoothing-temp 0.1 \
  \
  --logit-adjust True \
  --logit-adjust-tau 1.0 \
  \
  --use-weighted-sampler False \
  --max-class-weight 5 \
  --use-class-weights False