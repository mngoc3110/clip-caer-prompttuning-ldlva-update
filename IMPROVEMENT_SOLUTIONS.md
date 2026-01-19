# Improvement Solutions for CLIP-CAER Prompt Tuning

This document outlines three advanced strategies to balance the trade-off between Neutrality (majority class) and Emotion classes (minority classes).

## Context
- **Baseline Models:** Strong on Neutrality (high WAR), weak on Minority (low UAR).
- **Improved Models:** Strong on Minority (high UAR), weaker on Neutrality.
- **Goal:** Combine strengths to achieve high UAR and WAR.

---

## Solution 1: Class-Aware Ensemble (Hybrid)

**Concept:**
Instead of a simple average, mix predictions based on class expertise.
- Use **Baseline** probability more for Class 0 (Neutrality).
- Use **Improved Model** probability more for Minority classes.

**Method:**
We perform a weighted sum of probabilities (softmax outputs) from both models.

```python
# Pseudo-code
p_baseline = softmax(baseline_logits)
p_current = softmax(current_logits)

# Weights per class [Neutral, Anger, Disgust, Fear, Happy, Sad, Surprise]
# Example: Trust baseline 70% for Neutral, 0% for others (purely current model)
w = [0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] 

p_final = w * p_baseline + (1 - w) * p_current
prediction = argmax(p_final)
```

**Implementation:**
- Script: `advanced_ensemble.py` (to be created)
- Input: `outputs/baseline/.../results.pkl` and `outputs/improved/.../results.pkl`

---

## Solution 2: Two-Stage Fine-Tuning (Distillation)

**Concept:**
Take the "Minority Expert" (Improved Model) and fine-tune it slightly to recover Neutrality without forgetting the minority classes.

**Method:**
- **Stage 1:** Train the Improved Model (already done).
- **Stage 2:** Fine-tune with a specialized loss:
  - **Classification Loss:** CrossEntropy with weights favoring Neutrality slightly more than before (or standard weights if they were too penalized).
  - **Distillation Loss (KL Divergence):** Penalize the model if its predictions for Minority classes deviate from the Stage 1 model (the "Teacher").

**Implementation:**
- Script: `train_stage2_distill.sh` -> calls `main.py` with new flags (e.g., `--distill-from <checkpoint>`).
- Requires modifying `trainer.py` to accept a teacher model and compute KL loss.

---

## Solution 3: Confidence Threshold Calibration (Logit Adjustment)

**Concept:**
Post-processing step to adjust the decision boundaries. If the model is under-predicting Neutrality, we simply "boost" its logit score (bias) during inference.

**Method:**
Optimizing a bias vector `b` on the **Validation Set** to maximize UAR.
`logits_final = logits_original + b`

**Implementation:**
- Script: `calibrate_logits.py` (to be created)
- Input: Validation set logits from the Improved Model.
- Output: Optimal bias vector `b` to be used during Testing.

---

## Execution Plan

1. **Run Solution 1:**
   ```bash
   python advanced_ensemble.py --baseline <path_to_baseline_results> --improved <path_to_improved_results>
   ```

2. **Run Solution 3:**
   ```bash
   python calibrate_logits.py --results <path_to_improved_results>
   ```

3. **Run Solution 2 (requires training):**
   ```bash
   bash train_stage2_distill.sh
   ```
