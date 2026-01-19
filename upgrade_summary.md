# Tổng hợp các thay đổi nâng cấp dự án CLIP-CAER (Mục tiêu: 70% UAR)

Tài liệu này tóm tắt các thay đổi đã thực hiện đối với mã nguồn gốc để cải thiện độ chính xác (UAR) trên tập Validation, hướng tới việc huấn luyện trên nền tảng Kaggle.

## 1. Nâng cấp Kiến trúc Mô hình (Model Architecture)
**File:** `models/Generate_Model.py`

*   **Thay đổi:** Thay thế phương pháp nối đặc trưng (concatenation) đơn giản bằng cơ chế **Cross-Attention Fusion**.
*   **Chi tiết:**
    *   Tạo class `CrossAttention`.
    *   Sử dụng đặc trưng khuôn mặt (`face_feat`) làm **Query**.
    *   Sử dụng đặc trưng cơ thể/ngữ cảnh (`body_feat`) làm **Key** và **Value**.
*   **Tác dụng:** Giúp mô hình học được mối quan hệ sâu sắc hơn giữa biểu cảm khuôn mặt và ngữ cảnh cơ thể. Thay vì chỉ ghép 2 vector lại, mô hình giờ đây biết "chú ý" vào phần nào của ngữ cảnh để giải thích cho biểu cảm khuôn mặt, từ đó nhận diện chính xác hơn các ca khó (như mất tập trung nhưng mặt vẫn nhìn thẳng).

## 2. Tăng cường Dữ liệu (Data Augmentation)
**File:** `dataloader/video_transform.py` & `dataloader/video_dataloader.py`

*   **Thay đổi:** Thêm kỹ thuật biến đổi màu sắc `ColorJitter`.
*   **Chi tiết:**
    *   Thêm class `GroupTransform` và `ColorJitter` vào `video_transform.py`.
    *   Áp dụng `ColorJitter(brightness=0.1, contrast=0.1, ...)` vào quy trình `train_transforms` trong `video_dataloader.py`.
*   **Tác dụng:** Giúp mô hình không bị phụ thuộc vào điều kiện ánh sáng cụ thể của video gốc. Mô hình sẽ học đặc trưng biểu cảm thực sự thay vì học vẹt màu sắc của môi trường, làm tăng khả năng tổng quát hóa (Generalization) trên tập Validation.

## 3. Tinh chỉnh Siêu tham số & Cấu hình Kaggle
**File:** `kaggle_train.sh` (File mới)

*   **Thay đổi:** Tạo script chuyên biệt cho môi trường Kaggle GPU (P100/T4).
*   **Chi tiết cấu hình:**
    *   `--clip-path ViT-B/16`: Chuyển từ ViT-B/32 sang ViT-B/16. Patch size nhỏ hơn (16x16) giúp mô hình "nhìn" rõ chi tiết mắt, miệng hơn.
    *   `--epochs 50`: Tăng từ 20 lên 50 để đảm bảo Prompt Tuning hội tụ hoàn toàn.
    *   `--batch-size 16`: Tăng batch size để tận dụng VRAM của Kaggle P100, giúp train ổn định hơn (Batch Norm/Layer Norm hoạt động tốt hơn).
    *   `--label-smoothing 0.2`: Tăng từ 0.1 lên 0.2 để giảm hiện tượng Overfitting, giúp mô hình bớt tự tin thái quá vào các nhãn nhiễu.
    *   `--root-dir /kaggle/input/raer-video-emotion-dataset/RAER`: Cập nhật đường dẫn đúng chuẩn Kaggle Dataset.

## 4. Xử lý Class Imbalance (QUAN TRỌNG NHẤT CHO UAR!)
**File:** `utils/loss.py`, `main.py`, `train_uar70_*.sh`

⚠️ **Đây là yếu tố QUAN TRỌNG NHẤT** để đẩy UAR lên >70%. Các nâng cấp kiến trúc (Cross-Attention, ViT-B/16) chỉ giúp tăng 5-9% UAR, nhưng **không giải quyết vấn đề class imbalance**.

### **Vấn đề:**
Dataset RAER bị mất cân bằng nghiêm trọng:
- **Neutrality**: 345 samples (65%)
- **Distraction**: 105 samples (20%)
- **Fatigue**: 39 samples (7%)
- **Enjoyment**: 32 samples (6%)
- **Confusion**: 7 samples (1%) ← **CỰC KỲ ÍT!**

→ Model bias về Neutrality, recall trên Confusion/Enjoyment rất thấp (~40-50%)

### **Giải pháp đã áp dụng:**

#### **4.1. Weighted Random Sampler (Đã có trong train.sh)**
```bash
--use-weighted-sampler True
--max-class-weight 5
```
**Tác dụng:** Oversample minority classes (Confusion, Enjoyment) trong mỗi epoch → Model thấy các class này nhiều hơn.

#### **4.2. Class Weights in Loss Function (THIẾU - CẦN BẬT!)**
```bash
--use-class-weights True  # Hiện đang False!
```
**Tác dụng:** Tăng penalty khi sai trên minority classes. Loss của Confusion sẽ được nhân với weight cao hơn (5-10x) so với Neutrality.

**⚠️ LƯU Ý:** Nếu bật cả 2 (weighted sampler + class weights) với `max-class-weight` quá cao (>10), có thể gây **model collapse** (UAR=20%). Cần tăng dần:
- **Bước 1:** Chỉ tăng weighted sampler (max=10) - SAFE
- **Bước 2:** Thêm class weights với max=5 - MODERATE RISK
- **Bước 3:** Tăng max=7-10 - HIGHER RISK

#### **4.3. Logit Adjustment (THIẾU - CẦN BẬT!)**
```bash
--logit-adjust True
--logit-adjust-tau 0.5  # Bắt đầu với tau thấp
```
**Tác dụng:** Điều chỉnh logits theo class frequency trước khi tính softmax:
```
adjusted_logit = original_logit - tau * log(class_prior)
```
→ Neutrality (prior=0.65) bị giảm logit, Confusion (prior=0.013) được tăng logit → Cân bằng prediction.

**⚠️ LƯU Ý:** `tau` quá cao (>0.8) có thể gây model collapse. Khuyến nghị: 0.5-0.6.

#### **4.4. Semantic Label Smoothing (Đã có - Tốt!)**
```bash
--semantic-smoothing True
--label-smoothing 0.05
--smoothing-temp 0.1
```
**Tác dụng:** Thay vì dùng one-hot [0,0,1,0,0], model học soft target dựa trên similarity giữa các classes trong CLIP embedding space. Ví dụ: Distraction có thể overlap với Neutrality → Target = [0.1, 0, 0.8, 0.1, 0].

### **Training Configs mới:**
Đã tạo 4 training scripts với các level tăng dần:
1. **train_uar70_sampler_only.sh** - SAFE (chỉ tăng weighted sampler)
2. **train_uar70_step1.sh** - Thêm class weights
3. **train_uar70_balanced.sh** - Thêm logit adjustment (tau=0.6)
4. **train_uar70_step2.sh** - Full optimization (tau=0.5)

Xem chi tiết trong `STRATEGY.md`.

---

## Tổng kết - Công thức đạt UAR >70%

### **Mô hình mạnh (Architecture) - Tăng 5-9% UAR:**
✅ **ViT-B/16** (chi tiết hơn B/32)
✅ **Cross-Attention Fusion** (học context tốt hơn)
✅ **ColorJitter Augmentation** (generalization tốt hơn)
✅ **50 Epochs** (convergence đầy đủ)

### **Xử lý Class Imbalance (CRITICAL!) - Tăng 8-15% UAR:**
✅ **Weighted Random Sampler** (max=5-10)
🔴 **Class Weights in Loss** ← **CẦN BẬT!** (`--use-class-weights True`)
🔴 **Logit Adjustment** ← **CẦN BẬT!** (`--logit-adjust True --logit-adjust-tau 0.5`)
✅ **Semantic Label Smoothing** (đã có)

**Kỳ vọng cuối cùng:**
- **Baseline (train.sh):** UAR = 59.6%
- **+ Architecture upgrades:** UAR = 64-68%
- **+ Class imbalance handling:** UAR = **70-74%** ✅

**⚠️ QUAN TRỌNG:** Phải áp dụng class imbalance techniques một cách INCREMENTAL (từng bước) để tránh model collapse!
