# Chiến Lược Cải Thiện UAR > 70%
# (Tránh Model Collapse)

## 🚨 Vấn đề đã phát hiện
- **Train.sh gốc**: Valid UAR = 59.59%, Test UAR = 59.59%
- **Conservative approach**: UAR = 20% (MODEL COLLAPSE!)
  - Nguyên nhân: Class weights + Logit adjustment quá mạnh → Model chỉ predict 1 class

---

## 📊 So sánh các cấu hình

| Script | Weighted Sampler | Class Weights in Loss | Logit Adjust | Label Smoothing | Risk Level | Expected UAR |
|--------|------------------|----------------------|--------------|-----------------|------------|--------------|
| **train.sh (gốc)** | ✅ (max=5) | ❌ | ❌ | 0.05 | 🟢 Safe | 59% |
| **train_uar70_sampler_only.sh** | ✅ (max=10) | ❌ | ❌ | 0.05 | 🟢 Safe | 62-65% |
| **train_uar70_step1.sh** | ✅ (max=5) | ✅ | ❌ | 0.05 | 🟡 Low | 63-66% |
| **train_uar70_balanced.sh** | ✅ (max=5) | ✅ | ✅ (tau=0.6) | 0.05 | 🟡 Medium | 65-68% |
| **train_uar70_step2.sh** | ✅ (max=5) | ✅ | ✅ (tau=0.5) | 0.08 | 🟡 Medium | 66-70% |
| **train_uar70_conservative.sh** | ✅ (max=10) | ✅ | ✅ (tau=0.9) | 0.10 | 🔴 HIGH | ❌ COLLAPSE |

---

## ✅ Chiến Lược Đề Xuất (Theo thứ tự)

### **BƯỚC 1: Thử Sampler Only** (ĐỀ XUẤT THỬ ĐẦU TIÊN)
```bash
chmod +x train_uar70_sampler_only.sh
./train_uar70_sampler_only.sh
```

**Lý do:**
- Thay đổi NHỎ NHẤT từ train.sh (chỉ tăng max_class_weight: 5→10)
- KHÔNG thêm class weights vào loss → Tránh model collapse
- KHÔNG dùng logit adjustment → Ổn định
- **Rủi ro thấp nhất**, kỳ vọng UAR tăng 3-6%

**Kỳ vọng:** Valid UAR = 62-65%, Test UAR = 63-66%

---

### **BƯỚC 2: Thêm Class Weights** (Nếu Step 1 ổn định)
```bash
chmod +x train_uar70_step1.sh
./train_uar70_step1.sh
```

**Lý do:**
- Thêm `--use-class-weights True` với max=5 (không tăng)
- KHÔNG dùng logit adjustment
- Ổn định hơn conservative approach

**Kỳ vọng:** Valid UAR = 63-66%, Test UAR = 64-67%

---

### **BƯỚC 3: Thêm Logit Adjustment Nhẹ** (Nếu Step 2 tốt)
```bash
chmod +x train_uar70_balanced.sh
./train_uar70_balanced.sh
```

**Lý do:**
- Thêm logit adjustment với tau=0.6 (THẤP)
- Tăng epochs lên 60
- Gradient accumulation = 2

**Kỳ vọng:** Valid UAR = 65-68%, Test UAR = 66-69%

---

### **BƯỚC 4: Tối Ưu Cuối** (Nếu muốn đạt >70%)
```bash
chmod +x train_uar70_step2.sh
./train_uar70_step2.sh
```

**Lý do:**
- Logit adjustment với tau=0.5 (RẤT THẤP)
- Label smoothing tăng nhẹ 0.05→0.08
- Semantic smoothing tăng nhẹ 0.1→0.12

**Kỳ vọng:** Valid UAR = 66-70%, Test UAR = 67-71%

---

## 📋 Quy trình thực hiện

### 1. **Chạy Sampler Only** (An toàn nhất)
```bash
chmod +x train_uar70_sampler_only.sh
./train_uar70_sampler_only.sh
```

### 2. **Theo dõi log sau 5 epochs**
```bash
tail -50 outputs/m2max_uar70_sampler_only-*/log.txt
```

**Kiểm tra:**
- ✅ UAR > 30% ở epoch 0 → Good, model đang học nhiều classes
- ✅ UAR tăng dần qua các epochs → Good
- ❌ UAR < 25% ở epoch 0 → Warning, có thể collapse
- ❌ UAR không tăng sau 10 epochs → Cần điều chỉnh

### 3. **Nếu UAR ổn định nhưng < 65%**
→ Thử `train_uar70_step1.sh`

### 4. **Nếu UAR ổn định ở 63-66%**
→ Thử `train_uar70_balanced.sh`

### 5. **Nếu muốn push lên >70%**
→ Thử `train_uar70_step2.sh`

---

## 🎯 Giải thích các tham số

### **Weighted Sampler vs Class Weights in Loss**

**Weighted Sampler (`--use-weighted-sampler True --max-class-weight 10`):**
- Oversample minority classes trong training data
- Model thấy Confusion class nhiều hơn trong mỗi epoch
- **Ưu điểm:** An toàn, không ảnh hưởng gradient
- **Nhược điểm:** Có thể overfit trên minority classes

**Class Weights in Loss (`--use-class-weights True`):**
- Tăng penalty khi sai trên minority classes
- Loss_confusion = 10 * Loss_neutrality (nếu weight=10)
- **Ưu điểm:** Force model học minority classes tốt hơn
- **Nhược điểm:** Có thể gây gradient explosion → Collapse

**Kết hợp cả 2:**
- Cần cẩn thận với max_class_weight
- max=5 cho weighted sampler + class weights là AN TOÀN
- max=10 cho cả 2 là RỦI RO CAO

---

### **Logit Adjustment (`--logit-adjust True --logit-adjust-tau X`):**

**Công thức:** `adjusted_logit = original_logit - tau * log(class_prior)`

**Ví dụ với RAER:**
- Neutrality prior = 0.65 → adjustment = -tau * log(0.65) = +0.43*tau
- Confusion prior = 0.013 → adjustment = -tau * log(0.013) = +4.34*tau

**Với tau=0.9 (CONSERVATIVE APPROACH - QUÁ CAO):**
- Neutrality: +0.39 → Giảm logit của Neutrality
- Confusion: +3.91 → Tăng logit của Confusion RẤT MẠNH
→ **Model collapse:** Logit của minority classes quá cao, overpower majority

**Với tau=0.5 (BALANCED):**
- Neutrality: +0.22
- Confusion: +2.17
→ Cân bằng hơn, model vẫn học được cả 2 loại classes

**Với tau=0.6 (STEP 2):**
- Neutrality: +0.26
- Confusion: +2.60
→ Moderate adjustment

**Khuyến nghị:** Bắt đầu với tau=0.5-0.6, chỉ tăng nếu model ổn định

---

### **Label Smoothing (`--label-smoothing X`):**

**0.05 (train.sh):** Target = 0.95 * one_hot + 0.05 * uniform
- Safe, giảm overfitting nhẹ

**0.10 (conservative - QUÁ CAO):** Target = 0.90 * one_hot + 0.10 * uniform
- Kết hợp với class weights cao → Model confused
- Target distribution quá flat

**Khuyến nghị:** Giữ ở 0.05-0.08

---

## 🔍 Cách đọc log để phát hiện vấn đề

### **Model Collapse:**
```
Valid UAR: 20.00% (hoặc gần 100/num_classes %)
Valid WAR: 65.33% (gần với tỷ lệ majority class)
```
→ **Model chỉ predict 1 class**

### **Model đang học tốt:**
```
Epoch [0] UAR: 35-45% (nhiều classes được predict)
Epoch [5] UAR: 50-55% (UAR tăng)
Epoch [10] UAR: 55-60% (tiếp tục tăng)
```

### **Overfitting minority classes:**
```
Train UAR: 75%, Valid UAR: 55%
→ Gap quá lớn, cần giảm class weights
```

---

## ⚠️ Troubleshooting

### **Nếu UAR = 20% (Model Collapse):**
1. Giảm `--max-class-weight` xuống 3-5
2. Giảm `--logit-adjust-tau` xuống 0.3-0.5
3. Tắt class weights: `--use-class-weights False`
4. Giảm learning rate prompt learner: `--lr-prompt-learner 5e-4`

### **Nếu UAR tăng chậm (<60% sau 20 epochs):**
1. Tăng `--max-class-weight` lên 7-10
2. Bật class weights: `--use-class-weights True`
3. Thêm logit adjustment nhẹ: `--logit-adjust-tau 0.5`

### **Nếu WAR giảm mà UAR tăng:**
→ **Normal!** Đây là trade-off khi balance classes
→ Nếu WAR giảm >5%, xem xét giảm class weights

---

## 📊 Kỳ vọng kết quả cuối cùng

**Target: Test UAR > 70%**

| Approach | Test UAR | Test WAR | Per-class Recall |
|----------|----------|----------|------------------|
| **Sampler Only** | 63-66% | 58-61% | Neutrality: 55-60%, Confusion: 45-55% |
| **Step 1 (+ Class Weights)** | 64-67% | 57-60% | Neutrality: 58-63%, Confusion: 50-60% |
| **Balanced** | 66-69% | 56-59% | Neutrality: 60-65%, Confusion: 55-65% |
| **Step 2 (Full)** | 67-71% | 55-58% | Neutrality: 62-68%, Confusion: 60-70% |

**Lưu ý:** WAR có thể giảm nhẹ (1-3%) khi tối ưu UAR, đây là trade-off chấp nhận được.

---

## 🚀 Quick Start

```bash
# Bước 1: Thử cấu hình an toàn nhất
chmod +x train_uar70_sampler_only.sh
./train_uar70_sampler_only.sh

# Theo dõi real-time
tail -f outputs/m2max_uar70_sampler_only-*/log.txt

# Sau 5 epochs, check UAR
# Nếu UAR > 40% ở epoch 3-5 → Tốt, tiếp tục
# Nếu UAR < 35% → Stop và thử giảm max_class_weight xuống 7
```

**Good luck!** 🎉
