#!/bin/bash

# Safe Distillation Script for MacBook M2 (MPS)
# Uses low batch size, 0 workers, and disables AMP to prevent crashes.

TEACHER_CKPT="outputs/final_model1_seed42/model_best.pth"

# Check if teacher checkpoint exists, if not, try to find another one
if [ ! -f "$TEACHER_CKPT" ]; then
    echo "Warning: Default teacher checkpoint not found at $TEACHER_CKPT"
    TEACHER_CKPT=$(find outputs -name "model_best.pth" | head -n 1)
    if [ -z "$TEACHER_CKPT" ]; then
        echo "Error: No model_best.pth found in outputs/. Please provide a path to a trained model."
        exit 1
    fi
    echo "Using alternative teacher checkpoint: $TEACHER_CKPT"
fi

echo "Starting Safe Distillation on MPS..."
echo "Teacher: $TEACHER_CKPT"

python train_distill.py \
    --exper-name "distill_mps_safe" \
    --teacher-checkpoint "$TEACHER_CKPT" \
    --train-annotation "RAER/annotation/train_80.txt" \
    --val-annotation "RAER/annotation/val_20.txt" \
    --test-annotation "RAER/annotation/test.txt" \
    --gpu mps \
    --batch-size 8 \
    --workers 0 \
    --gradient-accumulation-steps 1 \
    --use-amp False \
    --epochs 5 \
    --lr 1e-5 \
    --dist-lambda 2.0 \
    --dist-temp 2.0 \
    --seed 42

echo "Done."
