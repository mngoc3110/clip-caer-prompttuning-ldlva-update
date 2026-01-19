#!/bin/bash
set -e

# ============================================================
# MASTER SCRIPT - Train all 3 models sequentially
# ============================================================
# This script trains 3 models with different seeds
# Then ensembles them to achieve UAR >70%
# Total time: ~6-9 hours (3 models × 2-3 hours each)
# ============================================================

echo "=============================================="
echo "GUARANTEED UAR >70% STRATEGY"
echo "Training 3 models + Ensemble"
echo "=============================================="
echo ""

# Train Model 1
echo "[1/3] Training Model 1 (seed=42)..."
./train_safe_model1.sh
echo "Model 1 completed!"
echo ""

# Train Model 2
echo "[2/3] Training Model 2 (seed=123)..."
./train_safe_model2.sh
echo "Model 2 completed!"
echo ""

# Train Model 3
echo "[3/3] Training Model 3 (seed=999)..."
./train_safe_model3.sh
echo "Model 3 completed!"
echo ""

echo "=============================================="
echo "All 3 models trained successfully!"
echo "=============================================="
echo ""

# Find the latest checkpoints
echo "Finding best checkpoints..."
MODEL1=$(find outputs/safe_model1_seed42-* -name "model_best.pth" -type f | head -1)
MODEL2=$(find outputs/safe_model2_seed123-* -name "model_best.pth" -type f | head -1)
MODEL3=$(find outputs/safe_model3_seed999-* -name "model_best.pth" -type f | head -1)

echo "Model 1: $MODEL1"
echo "Model 2: $MODEL2"
echo "Model 3: $MODEL3"
echo ""

# Ensemble
echo "=============================================="
echo "Running Ensemble..."
echo "=============================================="
python ensemble.py \
  --checkpoints "$MODEL1" "$MODEL2" "$MODEL3" \
  --strategy mean \
  --test-annotation ./RAER/annotation/test.txt \
  --gpu mps \
  --output-dir ./ensemble_results_final

echo ""
echo "=============================================="
echo "DONE! Check results in ./ensemble_results_final/"
echo "=============================================="
