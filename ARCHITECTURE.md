# Mô tả Kiến trúc Mô hình và Công nghệ sử dụng

Tài liệu này mô tả chi tiết kiến trúc đầy đủ của mô hình, bao gồm các công nghệ và kỹ thuật chính được áp dụng.

## Tổng quan

Kiến trúc tổng thể là một mô hình học đa phương thức (multi-modal) dựa trên nền tảng CLIP. Nó được thiết kế để phân loại cảm xúc học thuật từ video bằng cách phân tích đồng thời hai luồng thông tin hình ảnh (view) và đối chiếu với thông tin văn bản được tạo ra một cách linh hoạt.

---

## 1. Khối Thị giác (Visual Branch): Xử lý Đa luồng (Multi-View)

Khối này chịu trách nhiệm trích xuất một véc-tơ đặc trưng duy nhất đại diện cho toàn bộ nội dung hình ảnh của video.

*   **Đầu vào:** Một video clip.

*   **Sử dụng như thế nào:** Quá trình xử lý được chia thành hai luồng song song để tận dụng các "view" khác nhau của dữ liệu:
    1.  **Tách luồng:** Video được lấy mẫu thành N khung hình. Từ mỗi khung hình, hệ thống tạo ra hai ảnh riêng biệt:
        *   **View 1: Mặt (Face):** Ảnh chỉ chứa khuôn mặt được cắt ra.
        *   **View 2: Cơ thể/Ngữ cảnh (Body/Context):** Ảnh chứa toàn bộ cơ thể hoặc khung cảnh xung quanh.
    2.  **Trích xuất đặc trưng song song:** Cả hai chuỗi ảnh (mặt và cơ thể) được đưa qua **cùng một `CLIP Image Encoder (ViT-B/32)`**. Điều này tạo ra hai chuỗi véc-tơ đặc trưng tương ứng, một cho mặt và một cho cơ thể.
    3.  **Học thông tin thời gian:** Mỗi chuỗi đặc trưng sau đó được đưa vào một **`Temporal Model`** riêng biệt. Mô hình này (thường là một Transformer) học cách kết hợp thông tin từ các khung hình khác nhau để nắm bắt các mối quan hệ động.
    4.  **Kết hợp (Fusion):** Hai véc-tơ đặc trưng cuối cùng (một từ luồng mặt, một từ luồng cơ thể) được kết hợp lại với nhau (ví dụ: bằng phép cộng) để tạo thành một véc-tơ duy nhất: **`Final Visual Feature`**.

*   **Công dụng:**
    *   **View Mặt:** Giúp mô hình tập trung vào các đặc điểm vi mô, chi tiết của biểu cảm khuôn mặt, là tín hiệu chính cho cảm xúc.
    *   **View Cơ thể/Ngữ cảnh:** Cung cấp thông tin bổ sung về tư thế, hành động và môi trường xung quanh, giúp mô hình phân biệt các cảm xúc có biểu cảm mặt tương tự nhau (ví dụ: "mệt mỏi" và "buồn chán").

---

## 2. Khối Văn bản (Textual Branch) & Công nghệ Prompt Tuning

Khối này không dùng một lớp phân loại cố định, mà tạo ra các trọng số phân loại một cách "động" thông qua văn bản.

*   **Đầu vào:** Tên của các lớp cảm xúc (ví dụ: 'Enjoyment', 'Confusion',...).

*   **Sử dụng như thế nào (Cách hoạt động của Prompt Tuning):**
    1.  **Tạo câu mẫu:** Mỗi tên lớp được chèn vào một câu mẫu (template), ví dụ: "a photo of a [CLASS] student" -> "a photo of a focused student".
    2.  **Tạo Prompt có thể học:** Module **`Prompt Learner`** tạo ra một chuỗi các véc-tơ có thể học được, gọi là "context vectors" (ví dụ: `[P1], [P2], ..., [PK]`).
    3.  **Kết hợp:** Các context vector này được ghép vào trước hoặc sau các token của câu mẫu đã được tạo ở bước 1.
    4.  **Mã hóa văn bản:** Chuỗi kết hợp cuối cùng được đưa vào **`CLIP Text Encoder`** (đã bị đóng băng) để tạo ra một véc-tơ đặc trưng văn bản duy nhất cho mỗi lớp cảm xúc. Tập hợp các véc-tơ này chính là **`Text Features`**, đóng vai trò là các trọng số của lớp phân loại.

*   **Công dụng:**
    *   Thay vì chỉ học một véc-tơ trọng số cố định cho mỗi lớp, mô hình học cách "điều chỉnh" các câu mô tả để tạo ra các véc-tơ đặc trưng tốt nhất cho việc phân loại. Kỹ thuật này linh hoạt hơn và đặc biệt hiệu quả khi tinh chỉnh các mô hình ngôn ngữ-hình ảnh lớn như CLIP.

---

## 3. Khối Phân loại & Công nghệ LDLVA

Đây là nơi đặc trưng hình ảnh và đặc trưng văn bản được kết hợp để đưa ra dự đoán, đồng thời áp dụng các kỹ thuật loss tiên tiến.

*   **Sử dụng như thế nào:**
    1.  **Tính Logits:** Đầu ra của Khối Thị giác (`Final Visual Feature`) được so sánh với đầu ra của Khối Văn bản (`Text Features`) bằng cách tính **độ tương đồng Cosine**. Kết quả là một véc-tơ `Logits` thể hiện điểm số cho mỗi lớp.
    2.  **Áp dụng LDLVA (Làm mịn nhãn có hướng dẫn ngữ nghĩa):**
        *   Thay vì so sánh `Logits` với một nhãn cứng (ví dụ: `[0, 1, 0, 0, 0]`), hệ thống tạo ra một **nhãn "mềm" (soft label)**.
        *   Nó tính toán ma trận tương đồng ngữ nghĩa giữa tất cả các `Text Features` của các lớp.
        *   Dựa trên ma trận này, nó tạo ra một phân phối xác suất (ví dụ: nếu một mẫu có nhãn là "Mệt mỏi", nhãn mềm có thể là `[Fatigue=0.85, Confusion=0.1, Distraction=0.05, ...]`).
        *   Hàm **Cross-Entropy Loss** cuối cùng được tính giữa `Logits` của mô hình và các nhãn mềm này.

*   **Công dụng (của LDLVA):** Kỹ thuật này giúp mô hình hiểu được sự mơ hồ và mối quan hệ ngữ nghĩa giữa các lớp. Nó dạy cho mô hình rằng một biểu cảm có thể không hoàn toàn 100% thuộc về một loại duy nhất, từ đó giúp mô hình khái quát hóa tốt hơn và tránh bị quá tự tin (overconfident) vào các dự đoán của mình.

---

## 4. Các Công nghệ xử lý Mất cân bằng Dữ liệu

Ngoài LDLVA, các kỹ thuật sau cũng được triển khai để cải thiện hiệu suất trên các lớp có ít dữ liệu.

*   **Class Weighting (Trọng số Lớp):**
    *   **Sử dụng:** Áp dụng một trọng số lớn hơn trong hàm Cross-Entropy Loss cho các mẫu thuộc lớp thiểu số.
    *   **Công dụng:** Khiến cho việc dự đoán sai một mẫu thuộc lớp hiếm trở nên "tốn kém" hơn cho mô hình, buộc mô hình phải nỗ lực học cách nhận diện chúng.
*   **Logit Adjustment (Điều chỉnh Logit):**
    *   **Sử dụng:** Trước khi tính loss, `Logits` của mô hình được điều chỉnh bằng cách trừ đi một giá trị dựa trên tần suất xuất hiện của mỗi lớp trong tập huấn luyện (`logits = logits - tau * log(priors)`).
    *   **Công dụng:** Đây là một kỹ thuật bù trừ trực tiếp cho sự thiên vị của mô hình. Nó làm giảm "lợi thế" của các lớp đa số, buộc mô hình phải đưa ra quyết định dựa trên nội dung hình ảnh thay vì chỉ dựa vào tần suất thống kê.
