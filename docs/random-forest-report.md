# Báo cáo thuật toán Random Forest — Vĩ (Thành viên 3)

**Môn học:** Machine Learning  
**Dự án:** Movie Recommendation System  
**Thành viên phụ trách:** Vĩ (24110387)  
**Notebook cài đặt:** [`src/PhamVi_24110387_RandomForest.ipynb`](../src/PhamVi_24110387_RandomForest.ipynb)  
**Dữ liệu thử nghiệm:** [`dataset/24110387_Buoi2.csv`](../dataset/24110387_Buoi2.csv) (Ames Housing, 1.460 dòng × 230 cột, đã One-hot sẵn; không có cột `SalePrice` nên dùng `GrLivArea` làm biến mục tiêu `y`, tạo nhãn 2 lớp/3 lớp để phân loại).

---

## 1. Cơ sở lý thuyết

Random Forest là phương pháp **Ensemble / Bagging**: xây dựng `K` cây quyết định trên các tập mẫu **Bootstrap có hoàn lại** và tại mỗi bước tách chỉ xét ngẫu nhiên `m` trong `d` đặc trưng. Nhờ hai lớp ngẫu nhiên hóa (mẫu + đặc trưng), các cây ít tương quan với nhau, giúp **giảm variance** và **hạn chế overfitting** so với một cây quyết định đơn lẻ.

- Phân loại: **Bầu chọn đa số (Majority Voting)** trên `K` cây.
- Hồi quy: lấy trung bình dự đoán của `K` cây.
- Mẫu không xuất hiện trong Bootstrap của một cây gọi là **OOB (Out-Of-Bag)**, chiếm xấp xỉ \(1 - (1 - 1/n)^n \approx 36{,}8\%\), có thể dùng để ước lượng lỗi mà không cần tách thêm tập kiểm tra.

---

## 2. Đồng bộ các bước xử lý với bài chạy tay

Notebook được xây dựng **đúng trình tự chạy tay** (Bài 12/13/14 và `PhamVi_24110387_Buoi 12 13 14.ipynb`); mỗi hàm đều có comment `# BƯỚC Bx — ...` và `# Chức năng: ...`.

| Bước | Nội dung | Hàm tương ứng |
|---|---|---|
| Tiền xử lý | `bool → int 0/1`; tách `y`; điền thiếu bằng median; chia Train 70% / Validation 15% / Test 15% (`seed=42`); Min–Max chỉ fit trên Train; tạo `y_bin` (ngưỡng median Train) & `y_multi` (tertile Train) | `load_csv_smart`, `minmax_fit`, `minmax_transform`, `to_3class` |
| **B1** | Chọn số cây `K` và số đặc trưng ngẫu nhiên `m` (vở minh họa `K = 3, m = 2`) | `RandomForestManual.__init__` |
| **B2.a** | Lấy `n` mẫu **Bootstrap có hoàn lại** cho mỗi cây | `bootstrap_sample` |
| **B2.b** | Chọn ngẫu nhiên `m` đặc trưng: `per_tree` (cố định cho cả cây, đúng vở) hoặc `per_node` (chọn lại tại mỗi nút, chuẩn RF) | `select_random_features` |
| **B2.1** | Tính `Entropy`/`Gini` tại nút, xét mọi **ngưỡng điểm giữa** \(t = (x_{(i)}+x_{(i+1)})/2\), chọn `(feature*, t*)` cho `IG`/`GG` lớn nhất; tách `≤ t*` và `> t*` | `entropy_from_counts`, `gini_from_counts`, `impurity_from_counts`, `find_best_threshold_vectorized` |
| **B2.2** | Xây cây đệ quy với điều kiện dừng (`max_depth`, `min_samples_split`, nút thuần); cây 1/2/3 xen kẽ tiêu chí `IG → GG → IG` (`criterion="mixed"`) | `DecisionTreeManual.fit` / `_build`, `print_tree` |
| **B3** | Đưa mẫu vào cả `K` cây → **bầu chọn đa số** | `RandomForestManual.predict_all_trees`, `RandomForestManual.predict` |
| **B4** | Dò siêu tham số trên **Validation** (`K`, `m`, `criterion`, `feature_mode`, `max_depth`) | vòng `tune_configs` |
| **B5** | Đánh giá trên **Test**: Accuracy, Precision, Recall, F1, Confusion Matrix, Feature Importance, 3 lớp, đối chiếu `sklearn` | `classification_metrics`, `plot_results` |

**Công thức chạy tay:**

\[
Entropy(S) = -\sum_c p_c \log_2(p_c), \qquad IG(S,A) = Entropy(S) - \sum_v \frac{|S_v|}{|S|} Entropy(S_v)
\]

\[
Gini(S) = 1 - \sum_c p_c^2, \qquad GG(S,A) = Gini(S) - \sum_v \frac{|S_v|}{|S|} Gini(S_v)
\]

\[
Importance(f) = \sum_{\text{nút dùng } f} \frac{n_{\text{nút}}}{n_{\text{tổng}}} \cdot Gain(\text{nút})
\]

---

## 3. Nghiên cứu cách sử dụng đặc trưng (Feature Engineering)

- Dữ liệu đã One-hot sẵn (185 cột nhị phân `0/1` + 41 cột số/thứ bậc sau khi tách `y`), nên Random Forest xử lý trực tiếp được **cả hai loại** mà không cần chuẩn hóa bắt buộc (cây chỉ so sánh ngưỡng). Min–Max vẫn được giữ để đồng bộ với pipeline chung của nhóm.
- Với cột nhị phân `0/1`, ngưỡng điểm giữa duy nhất là `t = 0.5`; với cột số liên tục, mọi midpoint giữa hai giá trị liên tiếp đều được xét.
- Loại bỏ `1stFlrSF`, `2ndFlrSF`, `LowQualFinSF` cùng `GrLivArea` khỏi tập đặc trưng để **tránh rò rỉ dữ liệu** (vì `GrLivArea` là tổng của các cột này).
- **Feature Importance** đo mức giảm impurity trung bình trên toàn bộ `K` cây, giúp xếp hạng đặc trưng đóng góp mạnh nhất vào dự đoán — ở本项目: `TotRmsAbvGrd`, `TotalBsmtSF`, `OverallQual`, `LotArea`, `FullBath`, ... Trong dự án gợi ý phim, cơ chế này tương ứng với việc xếp hạng `thể loại`, `năm phát hành`, `điểm đánh giá`, `số lượt bình chọn`, ...

---

## 4. Huấn luyện, điều chỉnh tham số & kết quả kiểm thử

Tất cả kết quả dưới đây được **chạy thực tế** và lưu sẵn trong notebook.

### 4.1. Nút gốc trên 5 đặc trưng minh họa (`E(S) = 1.0000`, `G(S) = 0.5000`)

| Đặc trưng | `t*` (IG) | `IG` | `t*` (GG) | `GG` |
|---|---|---|---|---|
| `TotalBsmtSF` | 1460.0 | **0.1828** | 1460.0 | 0.1000 |
| `OverallQual` | 6.5 | 0.1552 | 6.5 | **0.1024** |
| `YearBuilt` | 1984.5 | 0.1075 | 1984.5 | 0.0722 |
| `GarageCars` | 2.5 | 0.1064 | 1.5 | 0.0691 |
| `GarageArea` | 340.0 | 0.0878 | 340.0 | 0.0580 |

### 4.2. Minh họa chạy tay `K = 3, m = 2` (`per_tree`, `mixed IG → GG → IG`)

| Cây | Tiêu chí | `m = 2` đặc trưng | Mẫu duy nhất (OOB) | Val Acc |
|---|---|---|---|---|
| 1 | Entropy (IG) | `OverallQual`, `YearBuilt` | 636/1021 (37,7%) | 73,06% |
| 2 | Gini (GG) | `TotalBsmtSF`, `GarageCars` | 638/1021 (37,5%) | 69,86% |
| 3 | Entropy (IG) | `TotalBsmtSF`, `YearBuilt` | 666/1021 (34,8%) | 69,41% |

**Sau bầu chọn đa số (B3): Validation Accuracy = 74,89%** — cao hơn từng cây đơn lẻ, minh họa lợi ích của ensemble.

### 4.3. Điều chỉnh tham số trên Validation (B4) & đánh giá Test (B5)

`d = 226` đặc trưng → `m = √d ≈ 15`.

| Cấu hình | Val Acc (%) | Test Acc (%) | Test F1 |
|---|---|---|---|
| `per_tree \| mixed \| K=3` | 76,26 | 78,64 | 0,75 |
| `per_tree \| mixed \| K=15` | 82,19 | 79,55 | 0,75 |
| `per_node \| entropy \| K=15 \| depth=8` | 89,95 | 91,36 | 0,90 |
| `per_node \| gini \| K=15 \| depth=8` | 86,76 | 89,55 | 0,88 |
| `per_node \| gini \| K=25 \| depth=8` | 88,13 | 90,00 | 0,88 |
| **`per_node \| gini \| K=25 \| m=15 \| depth=12`** | **90,41** | **91,82** | **0,9053** |
| `per_node \| entropy \| K=25 \| depth=12` | 87,67 | 92,73 | 0,92 |

**Mô hình chọn theo Validation:** `per_node | gini | K=25 | m=15 | max_depth=12 | min_samples_split=8`.  
**Test (2 lớp):** Accuracy **91,82%**, Precision **0,9247**, Recall **0,8866**, F1 **0,9053**, Confusion Matrix `[[116, 7], [11, 86]]`.  
**Đối chiếu `sklearn.RandomForestClassifier(K=25, depth=8)`:** 90,00%.  
**Bài toán 3 lớp:** 77,73%.

### 4.4. Top 15 Feature Importance

`TotRmsAbvGrd 12,53%` · `TotalBsmtSF 8,98%` · `OverallQual 5,78%` · `LotArea 4,55%` · `FullBath 4,27%` · `FireplaceQu 3,48%` · `OpenPorchSF 3,35%` · `BedroomAbvGr 3,17%` · `HouseStyle_2Story 3,15%` · `GarageArea 3,06%` · `BsmtUnfSF 2,66%` · `YearBuilt 2,60%` · `YearRemodAdd 2,11%` · `KitchenQual 1,94%` · `Fireplaces 1,87%`.

---

## 5. Kết luận & đóng góp vào hệ thống gợi ý phim

Random Forest khắc phục được nhược điểm overfitting của Decision Tree đơn nhờ Bootstrap + chọn ngẫu nhiên đặc trưng; thử nghiệm cho thấy độ chính xác tăng ổn định khi tăng số cây `K` và đạt ~91,8% trên tập Test (cao hơn sklearn cùng cấu hình cơ bản). Feature Importance cũng cung cấp khả năng giải thích mô hình rất hữu ích cho báo cáo.

Trong dự án chung, trên **cùng bộ đặc trưng phim và nhãn đã thống nhất** với KNN (Lợi) và Decision Tree (Kiệt), mô hình này sẽ đóng vai trò một trong ba bộ dự đoán được hiển thị và so sánh trên giao diện Streamlit, đồng thời cung cấp danh sách đặc trưng phim ảnh hưởng mạnh nhất đến gợi ý.
