# Báo cáo thuật toán Random Forest — Vĩ (Thành viên 3)

**Môn học:** Machine Learning  
**Dự án:** Movie Recommendation System  
**Thành viên phụ trách:** Vĩ (24110387)  
**Notebook cài đặt:** [`src/PhamVi_24110387_RandomForest.ipynb`](../src/PhamVi_24110387_RandomForest.ipynb)  
**Dữ liệu chính:** [TMDB 5000 Movie Dataset — Kaggle](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) → bảng sạch [`dataset/movies_tmdb_clean.csv`](../dataset/movies_tmdb_clean.csv) (4.803 phim, 1.039 đặc trưng đầu vào).

---

## 1. Cơ sở lý thuyết

Random Forest là phương pháp **Ensemble / Bagging**: xây dựng `K` cây quyết định trên các tập mẫu **Bootstrap có hoàn lại** và tại mỗi bước tách chỉ xét ngẫu nhiên `m` trong `d` đặc trưng. Nhờ hai lớp ngẫu nhiên hóa (mẫu + đặc trưng), các cây ít tương quan với nhau, giúp **giảm variance** và **hạn chế overfitting** so với một cây quyết định đơn lẻ.

- Phân loại: **Bầu chọn đa số (Majority Voting)** trên `K` cây.
- Hồi quy: lấy trung bình dự đoán của `K` cây.
- Mẫu không xuất hiện trong Bootstrap của một cây gọi là **OOB (Out-Of-Bag)**, chiếm xấp xỉ \(1 - (1 - 1/n)^n \approx 36{,}8\%\).

---

## 2. Dữ liệu phim & nghiên cứu cách sử dụng đặc trưng

### 2.1. Nguồn dữ liệu
Chọn **TMDB 5000 Movie Dataset** (link thứ 2 trong README) làm dữ liệu chính vì có đầy đủ đặc trưng phim phục vụ bài toán gợi ý: thể loại, từ khóa, hãng sản xuất, quốc gia, ngôn ngữ, thời lượng, năm phát hành, ngân sách, doanh thu, độ phổ biến và điểm `vote_average`.

Từ `tmdb_5000_movies.csv` + `tmdb_5000_credits.csv`, tiền xử lý thành `movies_tmdb_clean.csv`:

| Nhóm đặc trưng | Cách xử lý | Số cột |
|---|---|---|
| Số liên tục | `runtime`, `log1p(budget)`, `log1p(revenue)`, `log1p(popularity)`, `release_year`, `release_month`, `overview_len`, `has_homepage`, `has_tagline` | 7 liên tục + 2 nhị phân |
| `genres` (JSON) | tách `name`, giữ nhóm xuất hiện ≥ 5 phim → One-hot `0/1` | 20 |
| `keywords` (JSON) | tách `name`, giữ nhóm ≥ 10 phim → One-hot `0/1` | 708 |
| `production_companies` | tách `name`, giữ ≥ 10 phim → One-hot `0/1` | 188 |
| `production_countries` | tách `name`, giữ ≥ 5 phim → One-hot `0/1` | 38 |
| `spoken_languages` | tách `name`, giữ ≥ 5 phim → One-hot `0/1` | 36 |
| `original_language`, `status` | `pd.get_dummies` → One-hot `0/1` | nhiều cột |

Tổng cộng **1.039 đặc trưng đầu vào** (7 liên tục + 1.032 nhị phân/One-hot). Metadata `id, title, original_title, release_date` chỉ giữ để hiển thị tên phim gợi ý, **không đưa vào `X`**.

### 2.2. Nhãn & chống rò rỉ dữ liệu
- **`vote_average` và `vote_count` KHÔNG nằm trong `X`**, chỉ dùng để tạo nhãn:
  - 2 lớp: `vote_bin = (vote_average >= median).astype(int)` → `Thấp (0) / Cao (1)`, median = **6,20**, phân bố `[2248, 2555]`.
  - 3 lớp: `vote_class` theo tertile `q33 = 5,8`, `q67 = 6,6` → `Thấp / Trung bình / Cao`, phân bố `[1635, 1635, 1533]`.
- Chia **Train 70% / Validation 15% / Test 15%** với `np.random.default_rng(42)` → `3362 / 720 / 721` phim; Min–Max **chỉ fit trên Train**, cột One-hot giữ nguyên `0/1`.

### 2.3. Vai trò của đặc trưng & Feature Importance
Cây quyết định làm việc trực tiếp với cả cột số liên tục (mọi **điểm giữa** `t = (xᵢ+xᵢ₊₁)/2` đều được xét) lẫn cột One-hot (điểm giữa duy nhất `t = 0,5`), không bắt buộc chuẩn hóa. Độ quan trọng đặc trưng được tính bằng tổng mức giảm impurity có trọng số \(\frac{n_{\text{nút}}}{n_{\text{tổng}}}\cdot Gain\) trên toàn bộ `K` cây → biết đặc trưng phim nào quyết định mức độ yêu thích.

---

## 3. Đồng bộ các bước xử lý với bài chạy tay

Notebook được xây **đúng trình tự chạy tay** (Bài 12/13/14); mỗi hàm có comment `# BƯỚC Bx — ...` + `# Chức năng: ...`.

| Bước | Nội dung | Hàm tương ứng |
|---|---|---|
| **B1** | Chọn số cây `K` và số đặc trưng ngẫu nhiên `m` (vở minh họa `K = 3, m = 2`) | `RandomForestManual.__init__` |
| **B2.a** | Lấy `n` mẫu **Bootstrap có hoàn lại** cho mỗi cây | `bootstrap_sample` |
| **B2.b** | Chọn ngẫu nhiên `m` đặc trưng: `per_tree` (cố định cả cây, đúng vở) hoặc `per_node` (mỗi nút, chuẩn RF) | `select_random_features` |
| **B2.1** | Tính `Entropy`/`Gini`, xét mọi ngưỡng **midpoint**, chọn `(feature*, t*)` cho `IG`/`GG` lớn nhất, tách `≤ t*` / `> t*` | `entropy_from_counts`, `gini_from_counts`, `impurity_from_counts`, `find_best_threshold_vectorized` |
| **B2.2** | Xây cây đệ quy; điều kiện dừng `max_depth`, `min_samples_split`, nút thuần; 3 cây vở xen kẽ `IG → GG → IG` | `DecisionTreeManual.fit` / `_build`, `print_tree` |
| **B3** | Bầu chọn đa số trên `K` cây | `RandomForestManual.predict_all_trees`, `RandomForestManual.predict` |
| **B4** | Dò `K`, `m`, `criterion`, `feature_mode`, `max_depth` trên **Validation** | vòng `tune_configs` |
| **B5** | Đánh giá trên **Test**: Accuracy/Precision/Recall/F1/CM, Feature Importance, 3 lớp, đối chiếu `sklearn` | `classification_metrics`, biểu đồ |

**Công thức chạy tay:**

\[
Entropy(S) = -\sum_c p_c \log_2(p_c), \qquad IG(S,A) = Entropy(S) - \sum_v \frac{|S_v|}{|S|} Entropy(S_v)
\]

\[
Gini(S) = 1 - \sum_c p_c^2, \qquad GG(S,A) = Gini(S) - \sum_v \frac{|S_v|}{|S|} Gini(S_v)
\]

---

## 4. Huấn luyện, điều chỉnh tham số & kết quả kiểm thử

Tất cả kết quả dưới đây được **chạy thực tế** và lưu sẵn trong notebook.

### 4.1. Nút gốc trên 5 đặc trưng phim (`E(S) = 0.9970`, `G(S) = 0.4979`)

| Đặc trưng phim | `t*` (IG) | `IG` | `t*` (GG) | `GG` |
|---|---|---|---|---|
| `runtime` | 110,5 | **0,0667** | 110,5 | **0,0446** |
| `popularity_log` | 3,193 | 0,0454 | 3,193 | 0,0305 |
| `revenue_log` | 11,865 | 0,0223 | 11,865 | 0,0153 |
| `release_year` | 1995,5 | 0,0173 | 1995,5 | 0,0116 |
| `budget_log` | 13,227 | 0,0076 | 13,227 | 0,0053 |

### 4.2. Minh họa chạy tay `K = 3, m = 2` (`per_tree`, `mixed IG → GG → IG`)

| Cây | Tiêu chí | `m = 2` đặc trưng phim | Mẫu duy nhất (OOB) | Val Acc |
|---|---|---|---|---|
| 1 | Entropy (IG) | `runtime`, `popularity_log` | 2131/3362 (36,6%) | 65,56% |
| 2 | Gini (GG) | `runtime`, `release_year` | 2124/3362 (36,8%) | 64,72% |
| 3 | Entropy (IG) | `revenue_log`, `popularity_log` | 2098/3362 (37,6%) | 56,53% |

**Sau bầu chọn đa số (B3): Validation Accuracy = 66,25%** — cao hơn từng cây đơn lẻ, minh họa lợi ích của ensemble.

### 4.3. Điều chỉnh tham số trên Validation (B4) & đánh giá Test (B5)

`d = 1039` đặc trưng phim → `m = √d ≈ 32`.

| Cấu hình | Val Acc (%) | Test Acc (%) | Test F1 |
|---|---|---|---|
| `per_tree \| mixed \| K=3` | 50,42 | 56,45 | 0,72 |
| `per_tree \| mixed \| K=15` | 50,56 | 55,62 | 0,71 |
| `per_node \| entropy \| K=15 \| depth=8` | 68,61 | 69,76 | 0,75 |
| `per_node \| gini \| K=15 \| depth=8` | 68,33 | 71,15 | 0,75 |
| **`per_node \| gini \| K=25 \| m=32 \| depth=8`** | **70,28** | **71,43** | **0,7261** |
| `per_node \| gini \| K=25 \| m=32 \| depth=12` | 70,28 | 73,09 | 0,73 |

**Mô hình chọn theo Validation:** `per_node | gini | K=25 | m=32 | max_depth=8 | min_samples_split=10`.  
**Test (2 lớp):** Accuracy **71,43%**, Precision **0,7778**, Recall **0,6808**, F1 **0,7261**, Confusion Matrix `[[242, 78], [128, 273]]`.  
**Đối chiếu `sklearn.RandomForestClassifier(K=25, max_depth=8, max_features='sqrt')`:** 71,84% (gần sát cài đặt tay → kiểm chứng đúng thuật toán).  
**Bài toán 3 lớp:** 52,57%.

### 4.4. Top 15 đặc trưng phim quan trọng nhất

`runtime 21,58%` · `genres_Drama 9,03%` · `popularity_log 7,92%` · `revenue_log 6,64%` · `release_year 4,29%` · `budget_log 3,58%` · `genres_Comedy 1,54%` · `genres_Documentary 1,37%` · `keywords_biography 1,33%` · `production_countries_United Kingdom 1,05%` · `genres_Action 0,99%` · `original_language_en 0,94%` · `spoken_languages_Français 0,93%` · `release_month 0,89%` · `genres_History 0,84%`.

---

## 5. Kết luận & đóng góp vào hệ thống gợi ý phim

Random Forest khắc phục overfitting của Decision Tree đơn nhờ Bootstrap + chọn ngẫu nhiên đặc trưng; độ chính xác tăng ổn định khi tăng số cây `K` và kết quả cài đặt tay sát với `sklearn` (~71,4% so với 71,8% trên dữ liệu phim TMDB). Feature Importance chỉ ra `thời lượng`, `thể loại Drama/Comedy`, `độ phổ biến`, `doanh thu`, `năm phát hành` là những đặc trưng phim ảnh hưởng mạnh nhất — rất hữu ích để giải thích kết quả gợi ý.

Trong dự án chung, trên **cùng bộ đặc trưng phim và nhãn** với KNN (Lợi) và Decision Tree (Kiệt), mô hình này đóng vai trò một trong ba bộ dự đoán được hiển thị và so sánh trên giao diện Streamlit.
