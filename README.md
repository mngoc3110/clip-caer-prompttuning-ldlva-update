# CLIP-based Context-aware Academic Emotion Recognition

This repo is the official implementation for CLIP-based Context-aware Academic Emotion Recognition[[arXiv](https://arxiv.org/abs/2507.00586)]. The paper has been accepted to ICCV 2025.

## Introduction
In this paper, we propose CLIP-CAER, a context-aware academic emotion recognition method based on CLIP. By leveraging contextual information from learning scenarios, our method significantly improves the model’s ability to recognize students’ learning states (i.e., focused or distracted). Notably, it achieves an approximately 20% improvement in accuracy for the distraction category.<br>
Our framework, similar to the vision-language model CLIP, primarily consists of two components: a text block and a visual block. In the text block, for each academic emotion category, a fixed text is pre-generated to describe the associated facial expressions and learning contexts, complemented by a learnable text prompt to capture additional relevant details during training. Subsequently, by inputting the fixed text and the learnable text prompt together into the CLIP text encoder, we obtain a text feature token for each emotion category. Given an input video, the visual block uses the CLIP image encoder to separately extract facial expression features and context features from each video frame. These visual features are then processed through a temporal encoder module to capture their sequential relationships, resulting in a visual feature token that effectively represents both the facial expression and context information within the video. Given the aligned visual and text feature spaces in the pre-trained CLIP model, we classify the input video by calculating the similarity between its visual feature token and the text feature tokens for each academic emotion category.
![image-20250702095507999](./imgs/pipeline.png)
## Weights Download
We provide the model weights trained by the method in this paper, which can be downloaded [here](https://drive.google.com/file/d/1mNYBKJ-vlsGf1QTN0tySs0-7sp-f7flb/view?usp=sharing).

**Important**: By downloading, accessing, or using the model weights, you agree to be bound by the terms and conditions of the license agreement located in the file weights/LICENSE-WEIGHTS.md, which permits use **only for non-commercial research purposes**. Please read the license carefully before downloading or using the weights.

If you do not agree to the non-commercial use terms of the license, please do not download or use the model weights.
## Performance
![image-20250702095507999](./imgs/performance.png)
## Visualizations

![image-20250702095507999](./imgs/vsualizations.png)

## Environment

The code is developed and tested under the following environment:

- Python 3.8

- PyTorch 2.2.2

- CUDA 12.4

```bash
conda create -n clip-caer python=3.8
conda activate clip-caer
pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu121
```

## Usage

### Training
```bash
bash train.sh
```

### Evaluation
```bash
bash valid.sh
```

## Citations

If you find our paper useful in your research, please consider citing:

```bash
@InProceedings{Zhao_2025_ICCV,
    author    = {Zhao, Luming and Xuan, Jingwen and Lou, Jiamin and Yu, Yonghui and Yang, Wenwu},
    title     = {Context-Aware Academic Emotion Dataset and Benchmark},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    year      = {2025}
}
```

## Acknowledgment
Our codes are mainly based on [DFER-CLIP](https://github.com/zengqunzhao/DFER-CLIP/tree/main). Many thanks to the authors!

## Lịch sử thử nghiệm (Experiment History)

Phần này ghi lại cấu hình và kết quả của các lần chạy thử nghiệm khác nhau.

### Thử nghiệm V1: Huấn luyện Baseline (Từ `train.sh`)

Đây là lần chạy ban đầu để đánh giá hiệu suất của mã nguồn gốc.

**Cấu hình chính:**
*   `exper-name`: `m2max_prompttuning_vitb32_wrs_effbs8`
*   `lr`: `3e-4`
*   `lr-image-encoder`: `1e-6`
*   `lr-prompt-learner`: `1e-3`
*   `use_weighted_sampler`: `True`
*   `semantic_smoothing`: `True`
*   `logit_adjust`: `False` (Không được kích hoạt)
*   `use_class_weights`: `False` (Không được kích hoạt)

**Thiết lập Huấn luyện & Đánh giá:**
*   Dữ liệu huấn luyện: `RAER/annotation/train_80.txt`
*   **Lưu ý quan trọng:** Do một lỗi trong `utils/builders.py`, quá trình xác thực trong khi huấn luyện (validation) đã sử dụng **tập test** (`RAER/annotation/test.txt`) thay vì tập validation (`RAER/annotation/val_20.txt`).

**Kết quả:**
*   Dựa trên phân tích tệp log `outputs/m2max_prompttuning_vitb32_wrs_effbs8-[01-13]-[18:53]/log.txt`:
*   **Valid UAR (Unweighted Average Recall) cao nhất đạt được: 59.64%** tại epoch 21.

**Phân tích & Vấn đề phát hiện:**
1.  **Rò rỉ dữ liệu (Data Leakage):** Việc xác thực trên tập test khiến chỉ số UAR không phản ánh đúng hiệu suất trên dữ liệu chưa từng thấy.
2.  **Bỏ qua các tính năng quan trọng:** Các tham số `--logit-adjust` và `--use-class-weights` không có hiệu lực do lỗi triển khai trong mã nguồn gốc.
3.  **Overfitting:** Có sự chênh lệch lớn giữa `Train UAR` (~80%) và `Valid UAR` (~59%), cho thấy mô hình học vẹt trên tập huấn luyện.

---

### Thử nghiệm V2: Huấn luyện Cải tiến (Từ `train_improved.sh`)

Lần chạy này nhằm mục đích sửa các lỗi đã phát hiện và áp dụng đúng các kỹ thuật xử lý mất cân bằng dữ liệu.

**Các thay đổi trong cấu hình và mã nguồn:**
*   **Sửa lỗi mã nguồn:**
    *   `utils/loss.py`: Đã sửa lỗi để tham số `--use-class-weights` hoạt động đúng.
    *   `main.py` & `utils/loss.py`: Đã triển khai đầy đủ logic cho `--logit-adjust`.
    *   `utils/builders.py`: **Cần sửa lỗi** để sử dụng đúng tập validation (`val_20.txt`) cho việc xác thực.
*   **Cấu hình chính (`train_improved.sh`):**
    *   `exper-name`: `m2max_la_cw_test`
    *   `logit_adjust`: `True` (Đã kích hoạt)
    *   `use_class_weights`: `True` (Đã kích hoạt)
    *   `max_class_weight`: `10` (Tăng từ 5)
    *   `mi-warmup` & `dc-warmup`: `12` (Áp dụng regularization muộn hơn)

**Mục tiêu:**
*   Cải thiện đáng kể chỉ số `Valid UAR` bằng cách xử lý hiệu quả sự mất cân bằng lớp và overfitting.
*   Đảm bảo quy trình xác thực được thực hiện đúng trên tập validation.

**Kết quả:**
*   *Chưa có kết quả.*
