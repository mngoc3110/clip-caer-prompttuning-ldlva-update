# CLIP-CAER Prompt Tuning LDLVA Upgrade

## Project Overview
This project implements **CLIP-CAER**, a context-aware academic emotion recognition method based on **CLIP** (Contrastive Language-Image Pre-training). The goal is to recognize students' learning states (e.g., focused, distracted) and emotions (e.g., confusion, enjoyment) from video data. It leverages prompt tuning and specific loss functions (LDLVA) to improve performance, particularly on minority classes.

## Architecture
The system consists of two main branches:
1.  **Visual Branch:**
    *   Multi-view processing: Extracts features from **Face** and **Body/Context** images separately using a shared `CLIP Image Encoder`.
    *   Temporal modeling: Uses a Transformer-based `Temporal Model` to capture sequential information from video frames.
    *   Fusion: Combines face and context features.
2.  **Textual Branch:**
    *   **Prompt Tuning:** Generates dynamic text classifiers using a `Prompt Learner` that wraps class names in learnable context vectors.
    *   Uses a frozen `CLIP Text Encoder`.
3.  **Classification:**
    *   Computes cosine similarity between visual and textual features.
    *   **LDLVA (Label Distribution Learning with Visual Adaptation):** Uses semantic similarity between class text features to create soft labels for training, helping with class ambiguity.

## Key Directories and Files

| Path | Description |
| :--- | :--- |
| `models/` | Core model definitions (`clip/`, `Prompt_Learner.py`, `Temporal_Model.py`). |
| `dataloader/` | Data loading logic (`video_dataloader.py`). |
| `utils/` | Utilities for loss functions (`loss.py`) and model building (`builders.py`). |
| `RAER/` | Dataset directory containing annotations and images/clips. |
| `outputs/` | Stores training logs, checkpoints, and experiment results. |
| `main.py` | Main entry point for training and testing. |
| `trainer.py` | Training loop implementation. |
| `ensemble.py` | Script for ensembling multiple models. |

## Important Scripts

### Training
*   `train.sh`: **Baseline** training script. Note: Has known issues with validation settings (data leakage).
*   `train_improved.sh`: **Recommended** training script. Fixes validation leakage, enables `logit_adjust`, and uses `class_weights` for better class balance.

### Evaluation & Solutions
*   `valid.sh`: Standard evaluation script.
*   `advanced_ensemble.py`: **Solution 1**. Combines a baseline model (good at neutral) and an improved model (good at minority classes) using specific mix weights.
*   `calibrate_logits.py`: **Solution 3**. Post-processing script to calibrate logits for better UAR (Unweighted Average Recall).
*   `train_distill.py`: **Solution 2**. Two-stage fine-tuning using Knowledge Distillation to retain minority class performance while recovering majority class accuracy.

## Usage

### Environment Setup
```bash
conda create -n clip-caer python=3.8
conda activate clip-caer
pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2
```

### Running Training
To run the improved training pipeline:
```bash
bash train_improved.sh
```

### Running Evaluation
```bash
bash valid.sh
```

### Running Improvement Solutions
Refer to `HOW_TO_RUN_SOLUTIONS.txt` for detailed commands on running Ensemble, Calibration, and Distillation scripts.

## Development Notes
*   **Data Leakage Warning:** The original `train.sh` setup incorrectly used the *test set* for validation. Ensure you are using `train_improved.sh` or have corrected the `utils/builders.py` to use `val_20.txt` for validation.
*   **Device:** The scripts support `cuda` and `mps` (macOS). Check the `--gpu` flag in scripts.
