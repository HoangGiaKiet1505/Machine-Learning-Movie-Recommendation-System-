# Báo cáo thuật toán K-Nearest Neighbors (KNN) — Lợi (Thành viên 1)

**Môn học:** Machine Learning  
**Dự án:** Movie Recommendation System  
**Thành viên phụ trách:** Quách Tài Lợi (Thành viên 1)  
**File triển khai:** [`src/knn_loi.py`](../src/knn_loi.py), [`src/train_knn_loi.py`](../src/train_knn_loi.py)  
**Dữ liệu sử dụng:** [`dataset/movies_tmdb_clean.csv`](../dataset/movies_tmdb_clean.csv) (4.803 phim × 1.049 cột).

---

## 1. Cơ sở lý thuyết

**K-Nearest Neighbors (KNN)** là thuật toán học có giám sát theo hướng **Lazy Learning**: mô hình lưu trữ tập mẫu huấn luyện $(X_{\text{train}}, y_{\text{train}})$ và phân loại mẫu mới dựa trên $K$ mẫu gần nhất trong không gian đặc trưng.

Quy trình dự đoán cho một bộ phim $x$ gồm 4 bước:
1. **Bước 1:** Lưu trữ ma trận đặc trưng đã chuẩn hóa $X_{\text{train}}$ và nhãn $y_{\text{train}}$.
2. **Bước 2:** Tính khoảng cách từ $x$ đến mọi mẫu $x_i \in X_{\text{train}}$ theo một trong ba độ đo:
   - **Euclidean ($L_2$):** $d(x, z) = \sqrt{\sum_{j=1}^{d}(x_j - z_j)^2}$
   - **Manhattan ($L_1$):** $d(x, z) = \sum_{j=1}^{d}|x_j - z_j|$
   - **Cosine:** $d(x, z) = 1 - \frac{x^\top z}{\|x\|_2 \|z\|_2}$
3. **Bước 3:** Sắp xếp khoảng cách tăng dần và chọn $K$ láng giềng gần nhất $\mathcal{N}_K(x)$.
4. **Bước 4:** Bầu chọn phân lớp theo trọng số đồng đều (`uniform`: $w_i = 1$) hoặc nghịch đảo khoảng cách (`distance`: $w_i = 1 / d_i$), chuẩn hóa thành xác suất từng lớp và chọn lớp đạt xác suất cao nhất.

---

## 2. Dữ liệu và tiền xử lý cho mô hình KNN

### 2.1. Cấu trúc dữ liệu & nhãn mục tiêu
Sử dụng chung `dataset/movies_tmdb_clean.csv` với Decision Tree (Kiệt) và Random Forest (Vĩ):
- Loại bỏ 6 cột thông tin mô tả `META_COLS` (`id`, `title`, `original_title`, `original_language`, `status`, `release_date`) và 4 cột điểm/nhãn `LABEL_COLS` (`vote_average`, `vote_count`, `vote_bin`, `vote_class`) khỏi ma trận `X` để chống rò rỉ nhãn.
- Ma trận `X` gồm **1.039 đặc trưng**: **7 cột số liên tục** (`runtime`, `budget_log`, `revenue_log`, `popularity_log`, `release_year`, `release_month`, `overview_len`) và **1.032 cột nhị phân `0/1`** (thể loại, từ khóa, hãng phim, quốc gia, ngôn ngữ...).
- Hai bài toán phân loại được huấn luyện độc lập:
  - **`vote_bin` (2 lớp):** `vote_average >= 6,20` (median) → `Thấp (0)` / `Cao (1)` (`2.248` / `2.555` phim).
  - **`vote_class` (3 lớp):** chia theo tertile `5,8` và `6,6` → `Thấp (0)` / `Trung bình (1)` / `Cao (2)` (`1.635` / `1.635` / `1.533` phim).

### 2.2. Chia tập & chuẩn hóa Min-Max
- Chia dữ liệu bằng `np.random.default_rng(42).permutation(4803)` theo tỷ lệ **70% Train (`3.362`) / 15% Validation (`720`) / 15% Test (`721`)** — trùng khớp hoàn toàn chỉ số dòng với Kiệt và Vĩ.
- Điền giá trị thiếu bằng `SimpleImputer(strategy="median")` và chuẩn hóa 7 cột liên tục về đoạn $[0, 1]$ bằng `MinMaxScaler()` (**chỉ `fit` trên tập Train**); giữ nguyên `0/1` cho các cột nhị phân.
- **Vai trò đối với KNN:** Nếu không chuẩn hóa, các cột có miền giá trị lớn như `release_year` ($\approx 2000$) và `overview_len` ($[0, 1000]$) sẽ lấn át hoàn toàn các cột thể loại `0/1`. Thực nghiệm tại $K = 15$ (Cosine) cho thấy chuẩn hóa Min-Max giúp tăng độ chính xác Test của `vote_bin` từ **63,80%** lên **66,30%** (+2,50%).

---

## 3. Tinh chỉnh tham số & kết quả thực nghiệm

Mô hình dò lưới **60 cấu hình** trên tập Validation cho mỗi bài toán:
- $K \in \{3, 5, 7, 9, 11, 15, 21, 25, 31, 41\}$
- `metric` $\in \{\text{euclidean}, \text{manhattan}, \text{cosine}\}$
- `weights` $\in \{\text{uniform}, \text{distance}\}$
- Tiêu chí chọn mô hình: **Validation Macro-F1** cao nhất; tập Test chỉ dùng đánh giá một lần cuối.

### 3.1. So sánh ba độ đo khoảng cách trên Validation

| Bài toán | Độ đo tốt nhất | Cấu hình tối ưu | Val Accuracy | Val Macro-F1 |
|---|---|---|---:|---:|
| **`vote_bin` (2 lớp)** | **Cosine** | **`K = 41`, `uniform`** | **68,06%** | **0,6735** |
| `vote_bin` (2 lớp) | Manhattan | `K = 7`, `distance` | 64,86% | 0,6424 |
| `vote_bin` (2 lớp) | Euclidean | `K = 5`, `uniform` | 64,86% | 0,6421 |
| **`vote_class` (3 lớp)** | **Cosine** | **`K = 9`, `distance`** | **49,17%** | **0,4748** |
| `vote_class` (3 lớp) | Manhattan | `K = 5`, `distance` | 47,08% | 0,4504 |
| `vote_class` (3 lớp) | Euclidean | `K = 7`, `distance` | 46,81% | 0,4397 |

Khoảng cách **Cosine** cho kết quả vượt trội nhất vì vector đặc trưng phim có hơn 1.000 chiều One-hot thưa; Cosine chuẩn hóa theo độ dài vector nên đo đúng mức độ tương đồng nội dung mà không bị lệch bởi số lượng từ khóa dài/ngắn của từng phim.

### 3.2. Kết quả đánh giá trên tập Test (721 phim)

| Bài toán | Bộ tham số tốt nhất | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Đối chiếu `sklearn` |
|---|---|---:|---:|---:|---:|---|
| **`vote_bin` (2 lớp)** | `K = 41`, `cosine`, `uniform` | **66,99%** | **0,6900** | **0,6840** | **0,6691** | **Khớp 100% (`721/721`)** |
| **`vote_class` (3 lớp)** | `K = 9`, `cosine`, `distance` | **47,02%** | **0,4886** | **0,4745** | **0,4613** | **Khớp 100% (`721/721`)** |

- **Confusion Matrix (`vote_bin`):** `[[259, 61], [177, 224]]` (Precision lớp `Cao` đạt **78,60%**).
- **Confusion Matrix (`vote_class`):** `[[162, 55, 16], [102, 96, 38], [68, 103, 81]]`.

---

## 4. Nhận xét & vai trò trong hệ thống gợi ý phim

- So với Decision Tree (`72,26%`) và Random Forest (`71,43%`) trên bài toán 2 lớp, KNN đạt độ chính xác phân lớp thấp hơn khoảng `~4,5%–5,3%` do chịu ảnh hưởng của **lời nguyền số chiều** khi tất cả `1.039` cột (bao gồm hơn 900 cột từ khóa và hãng phim thưa) đều tham gia tính khoảng cách với trọng số ngang nhau, trong khi mô hình cây chỉ chọn các đặc trưng có mức giảm impurity cao nhất.
- Bù lại, KNN có ưu thế tự nhiên nhất cho hệ thống gợi ý phim thông qua hàm `recommend_similar_movies` trong `src/knn_loi.py`: tìm trực tiếp **Top-K bộ phim có nội dung gần nhất** với phim người dùng chọn (ví dụ *The Dark Knight* → *The Dark Knight Rises*, *Batman Begins*; *Toy Story* → *Toy Story 2*, *Monsters, Inc.*, *Up*).

## 5. File kết quả xuất ra
- `models/knn/knn_vote_bin.joblib` & `models/knn/evaluation_vote_bin.json`
- `models/knn/knn_vote_class.joblib` & `models/knn/evaluation_vote_class.json`
