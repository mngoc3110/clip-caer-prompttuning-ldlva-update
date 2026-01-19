# Advanced Techniques Implementation Guide

Tài liệu chi tiết về 3 kỹ thuật nâng cao đã được implement để cải thiện UAR >70%

---

## 📋 TÓM TẮT

Đã implement 3 kỹ thuật chính + 1 bug fix:

1. **Focal Loss** - Tự động focus vào hard samples
2. **Mixup Augmentation** - Tăng diversity và regularization
3. **Ensemble Methods** - Kết hợp multiple models
4. **Fixed Weighted Sampler Bug** - Fix bug sampler không hoạt động

---

## 🔥 1. FOCAL LOSS

### **Ý tưởng:**
Focal Loss tự động downweight easy samples và upweight hard samples mà **KHÔNG cần class weights**.

```
FL(p_t) = -α(1-p_t)^γ log(p_t)
```

- `α` (alpha): Weighting factor (0.25 default)
- `γ` (gamma): Focusing parameter (2.0 default)
  - γ = 0: Focal Loss = Cross Entropy
  - γ càng cao: Càng focus vào hard samples

### **Tại sao hiệu quả:**
- **Confusion class** (7 samples, khó predict) → high focal weight
- **Neutrality class** (345 samples, dễ predict) → low focal weight
- **Tự động cân bằng** mà không cần weighted sampler hay class weights
- **Proven trong RetinaNet** (Object Detection paper)

### **Cách sử dụng:**

```bash
# Bật Focal Loss
--use-focal-loss True \
--focal-alpha 0.25 \     # Thường dùng 0.25-0.5
--focal-gamma 2.0        # Thường dùng 1.5-3.0

# Tắt Focal Loss (dùng Cross Entropy)
--use-focal-loss False
```

### **File đã sửa:**
- `utils/loss.py`: Thêm class `FocalLoss` và integrate vào `CLIPCAERLoss`
- `main.py`: Thêm argparse flags

### **Kỳ vọng:**
- **Exp 1 (Focal only)**: UAR = 65-68% (+6-9% so với baseline 59%)
- **Không risk model collapse** như class weights

---

## 🎨 2. MIXUP AUGMENTATION

### **Ý tưởng:**
Mix 2 samples để tạo synthetic training data:

```python
λ ~ Beta(α, α)
x_mixed = λ * x_i + (1-λ) * x_j
y_mixed = λ * y_i + (1-λ) * y_j
```

### **Tại sao hiệu quả:**
- **Tăng diversity** của training data (đặc biệt cho minority classes)
- **Regularization mạnh** → giảm overfitting
- **Smooth decision boundaries** → generalization tốt hơn
- **Proven trong ImageNet** classification

### **Cách sử dụng:**

```bash
# Bật Mixup
--use-mixup True \
--mixup-alpha 0.2 \      # Beta distribution parameter (0.1-0.4)
--mixup-prob 0.5         # Xác suất apply Mixup (0.0-1.0)

# Tắt Mixup
--use-mixup False
```

### **Tuning tips:**
- `mixup-alpha`:
  - 0.1: Mixup nhẹ (samples gần original)
  - 0.2: Balanced (recommended)
  - 0.4: Mixup mạnh (samples rất mixed)

- `mixup-prob`:
  - 0.5: Apply Mixup cho 50% batches
  - 1.0: Apply Mixup cho mọi batches (có thể quá aggressive)

### **File đã sửa:**
- `trainer.py`: Thêm functions `mixup_data()` và `mixup_criterion()`
- `trainer.py`: Modify `_run_one_epoch()` để apply Mixup
- `main.py`: Thêm argparse flags và pass `args` vào `Trainer`

### **Kỳ vọng:**
- **Exp 2 (Focal + Mixup)**: UAR = 67-71% (+8-12% so với baseline)
- **Kết hợp với Focal Loss** cho hiệu quả tốt nhất

---

## 🎯 3. ENSEMBLE METHODS

### **Ý tưởng:**
Train multiple models và average predictions:

```python
prediction = weighted_mean([model1(x), model2(x), model3(x)])
```

### **Strategies:**

#### **3.1. Mean Ensemble**
```bash
python ensemble.py \
  --checkpoints model1.pth model2.pth model3.pth \
  --strategy mean \
  --test-annotation ./RAER/annotation/test.txt \
  --gpu mps
```

#### **3.2. Weighted Mean Ensemble**
```bash
python ensemble.py \
  --checkpoints model1.pth model2.pth model3.pth \
  --weights 0.5 0.3 0.2 \        # Weights cho từng model
  --strategy weighted_mean \
  --test-annotation ./RAER/annotation/test.txt \
  --gpu mps
```

#### **3.3. Voting Ensemble**
```bash
python ensemble.py \
  --checkpoints model1.pth model2.pth model3.pth \
  --strategy voting \             # Majority voting
  --test-annotation ./RAER/annotation/test.txt \
  --gpu mps
```

#### **3.4. Test-Time Augmentation (TTA)**
```bash
python ensemble.py \
  --checkpoints model1.pth model2.pth model3.pth \
  --strategy weighted_mean \
  --use-tta True \                # Enable TTA
  --num-augments 3 \              # Number of augmentations
  --test-annotation ./RAER/annotation/test.txt \
  --gpu mps
```

### **Best Practices:**

#### **Multi-seed Ensemble:**
Train cùng một config với different seeds:
```bash
# Train 3 models với seeds khác nhau
python main.py ... --seed 42 --exper-name exp3_seed42
python main.py ... --seed 123 --exper-name exp3_seed123
python main.py ... --seed 999 --exper-name exp3_seed999

# Ensemble
python ensemble.py \
  --checkpoints outputs/exp3_seed42/model_best.pth \
                outputs/exp3_seed123/model_best.pth \
                outputs/exp3_seed999/model_best.pth \
  --strategy mean
```

#### **Multi-config Ensemble:**
Train với configs khác nhau:
```bash
# Train với configs khác nhau
./train_exp1_focal_only.sh
./train_exp2_focal_mixup.sh
./train_exp3_focal_mixup_sampler.sh

# Ensemble
python ensemble.py \
  --checkpoints outputs/exp1_focal_only/model_best.pth \
                outputs/exp2_focal_mixup/model_best.pth \
                outputs/exp3_focal_mixup_sampler/model_best.pth \
  --weights 0.3 0.4 0.3          # Exp2 có weight cao nhất vì perform tốt nhất
```

### **File tạo mới:**
- `ensemble.py`: Script để ensemble multiple models

### **Kỳ vọng:**
- **3-5 models ensemble**: UAR = +3-6% so với single best model
- **With TTA**: UAR = +1-2% additional
- **Total với ensemble**: UAR = 72-76%

---

## 🐛 4. BUG FIX: WEIGHTED RANDOM SAMPLER

### **Bug:**
Flag `--use-weighted-sampler True` trong `train.sh` **KHÔNG có tác dụng**!

Code gốc trong `builders.py`:
```python
train_loader = torch.utils.data.DataLoader(
    train_data, batch_size=args.batch_size,
    shuffle=True,  # ← Chỉ shuffle bình thường, không có WeightedRandomSampler!
    ...
)
```

### **Fix:**
Implement đầy đủ `WeightedRandomSampler` trong `build_dataloaders()`:

```python
if use_weighted_sampler:
    # Calculate sample weights based on class frequency
    labels = [record.label - 1 for record in train_data.video_list]
    class_counts = np.bincount(labels)
    class_weights = num_samples / (len(class_counts) * (class_counts + 1e-6))
    class_weights = np.clip(class_weights, a_min=None, a_max=max_class_weight)

    sample_weights = [class_weights[label] for label in labels]
    train_sampler = torch.utils.data.WeightedRandomSampler(
        weights=sample_weights, num_samples=len(sample_weights), replacement=True
    )
```

### **Tại sao bug này gây model collapse trước đây:**
1. Weighted sampler KHÔNG hoạt động → Confusion class xuất hiện rất ít
2. Class weights trong loss = 10-15x
3. Khi model thỉnh thoảng gặp Confusion sample → Loss explosion → Model collapse

### **File đã sửa:**
- `utils/builders.py`: Implement đầy đủ WeightedRandomSampler

### **Kỳ vọng:**
- **Với fixed sampler**: Confusion class xuất hiện nhiều hơn trong training
- **Kết hợp với Focal Loss**: An toàn, không collapse
- **UAR improvement**: +2-4%

---

## 📊 EXPERIMENT ROADMAP

### **Experiment 1: Focal Loss Only**
```bash
chmod +x train_exp1_focal_only.sh
./train_exp1_focal_only.sh
```
- **Config**: Focal Loss (α=0.25, γ=2.0), NO Mixup, NO Sampler
- **Kỳ vọng**: UAR = 65-68%
- **Mục đích**: Test hiệu quả của Focal Loss đơn lẻ

### **Experiment 2: Focal Loss + Mixup**
```bash
chmod +x train_exp2_focal_mixup.sh
./train_exp2_focal_mixup.sh
```
- **Config**: Focal Loss + Mixup (α=0.2, prob=0.5), NO Sampler
- **Kỳ vọng**: UAR = 67-71%
- **Mục đích**: Test synergy giữa Focal Loss và Mixup

### **Experiment 3: Full Arsenal**
```bash
chmod +x train_exp3_focal_mixup_sampler.sh
./train_exp3_focal_mixup_sampler.sh
```
- **Config**: Focal Loss + Mixup + Fixed Weighted Sampler
- **Kỳ vọng**: UAR = 70-74%
- **Mục đích**: Test full combination

### **Experiment 4: Baseline (Fixed Sampler)**
```bash
chmod +x train_exp4_baseline_fixed.sh
./train_exp4_baseline_fixed.sh
```
- **Config**: Original train.sh + Fixed Weighted Sampler
- **Kỳ vọng**: UAR = 62-65%
- **Mục đích**: Baseline để so sánh với new methods

---

## 🚀 QUICK START

### **Step 1: Run Experiments**
```bash
# Chạy tất cả experiments song song (nếu có multi-GPU)
./train_exp1_focal_only.sh &
./train_exp2_focal_mixup.sh &
./train_exp3_focal_mixup_sampler.sh &
wait

# Hoặc chạy từng cái một
./train_exp1_focal_only.sh  # Chạy trước (nhanh nhất)
```

### **Step 2: Check Results**
```bash
# Xem logs
tail -100 outputs/exp1_focal_only-*/log.txt
tail -100 outputs/exp2_focal_mixup-*/log.txt
tail -100 outputs/exp3_focal_mixup_sampler-*/log.txt

# Xem UAR tốt nhất
grep "Best Valid UAR" outputs/exp*/log.txt
```

### **Step 3: Ensemble Top Models**
```bash
# Giả sử exp2 và exp3 perform tốt nhất
python ensemble.py \
  --checkpoints outputs/exp2_focal_mixup-[timestamp]/model_best.pth \
                outputs/exp3_focal_mixup_sampler-[timestamp]/model_best.pth \
  --weights 0.5 0.5 \
  --strategy weighted_mean \
  --test-annotation ./RAER/annotation/test.txt \
  --gpu mps
```

### **Step 4: With TTA for Final Boost**
```bash
python ensemble.py \
  --checkpoints [models] \
  --weights [weights] \
  --strategy weighted_mean \
  --use-tta True \
  --num-augments 3 \
  --test-annotation ./RAER/annotation/test.txt \
  --gpu mps
```

---

## 📈 EXPECTED RESULTS SUMMARY

| Method | UAR (Expected) | Improvement | Risk | Speed |
|--------|----------------|-------------|------|-------|
| Baseline (train.sh) | 59.6% | - | Low | 1x |
| Fixed Sampler (Exp4) | 62-65% | +2-5% | Low | 1x |
| Focal Only (Exp1) | 65-68% | +6-9% | **Very Low** | 1x |
| Focal + Mixup (Exp2) | 67-71% | +8-12% | **Low** | 1.1x |
| Full (Exp3) | 70-74% | +11-15% | Low | 1.1x |
| Ensemble (3 models) | 72-76% | +13-17% | Very Low | 3x inference |
| Ensemble + TTA | 73-78% | +14-19% | Very Low | 9x inference |

---

## 🎯 RECOMMENDATIONS

### **Chạy thử nghiệm theo thứ tự:**

1. **Experiment 1 (Focal Only)** ← START HERE
   - Nhanh nhất, safest
   - Nếu UAR >65% → Success! Tiếp tục Exp2
   - Nếu UAR <65% → Điều chỉnh focal-gamma (thử 1.5 hoặc 2.5)

2. **Experiment 2 (Focal + Mixup)**
   - Nếu Exp1 thành công
   - Mixup cần thêm 10-20% training time
   - Target: UAR >68%

3. **Experiment 3 (Full)**
   - Khi muốn push >70%
   - Có slight risk nếu sampler weight quá cao
   - Monitor epochs đầu: nếu UAR<30% ở epoch 3 → giảm max-class-weight

4. **Ensemble**
   - Sau khi có 2-3 good models
   - Guaranteed improvement
   - Chỉ tốn thời gian inference

### **Hyperparameter Tuning:**

Nếu kết quả chưa đạt expectations, thử:

**Focal Loss:**
- `focal-alpha`: 0.25 → 0.5 (tăng overall weighting)
- `focal-gamma`: 2.0 → 2.5 (focus mạnh hơn vào hard samples)

**Mixup:**
- `mixup-alpha`: 0.2 → 0.3 (stronger mixing)
- `mixup-prob`: 0.5 → 0.7 (apply more frequently)

**Weighted Sampler:**
- `max-class-weight`: 5 → 7 (oversample minority classes nhiều hơn)

---

## 🔧 TROUBLESHOOTING

### **Problem 1: Focal Loss không cải thiện UAR**
**Possible causes:**
- `focal-gamma` quá thấp (< 1.5)
- Learning rate quá cao

**Solutions:**
- Tăng `focal-gamma` lên 2.5 hoặc 3.0
- Giảm learning rate: `--lr 2e-4` và `--lr-prompt-learner 5e-4`

### **Problem 2: Mixup làm training loss tăng**
**Possible causes:**
- Đây là normal! Mixup tăng training difficulty
- Validation UAR mới là metric quan trọng

**Solutions:**
- Không cần fix, train tiếp
- Nếu validation UAR không tăng sau 20 epochs → giảm `mixup-alpha` xuống 0.1

### **Problem 3: Model collapse với Weighted Sampler**
**Possible causes:**
- `max-class-weight` quá cao (>10)
- Kết hợp với class weights trong loss

**Solutions:**
- Giảm `max-class-weight` xuống 3-5
- Đảm bảo `--use-class-weights False`
- Sử dụng Focal Loss thay vì class weights

### **Problem 4: Ensemble không improve**
**Possible causes:**
- Models quá giống nhau (cùng config, gần nhau seed)
- Models đều overfit trên cùng một pattern

**Solutions:**
- Train với configs đa dạng hơn (exp1, exp2, exp3)
- Sử dụng seeds rất khác nhau (42, 123, 999, 5678, 12345)
- Try TTA để tăng diversity

---

## 📝 FILES MODIFIED/CREATED

### **Modified:**
1. `utils/loss.py` - Added FocalLoss class
2. `trainer.py` - Added Mixup augmentation
3. `utils/builders.py` - Fixed WeightedRandomSampler bug
4. `main.py` - Added argparse flags

### **Created:**
1. `ensemble.py` - Ensemble evaluation script
2. `train_exp1_focal_only.sh` - Experiment 1 config
3. `train_exp2_focal_mixup.sh` - Experiment 2 config
4. `train_exp3_focal_mixup_sampler.sh` - Experiment 3 config
5. `train_exp4_baseline_fixed.sh` - Baseline config
6. `ADVANCED_TECHNIQUES.md` - This documentation

---

## 🎓 REFERENCES

- **Focal Loss**: [Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017](https://arxiv.org/abs/1708.02002)
- **Mixup**: [Zhang et al., "mixup: Beyond Empirical Risk Minimization", ICLR 2018](https://arxiv.org/abs/1710.09412)
- **Ensemble Methods**: [Dietterich, "Ensemble Methods in Machine Learning", 2000](https://link.springer.com/chapter/10.1007/3-540-45014-9_1)
- **WeightedRandomSampler**: [PyTorch Documentation](https://pytorch.org/docs/stable/data.html#torch.utils.data.WeightedRandomSampler)

---

**Good luck achieving UAR >70%!** 🚀
