# Common Integration Guidelines / Hướng dẫn tích hợp chung

> Nhánh `integration-common` là nhánh **chung của cả nhóm** (Lợi – Kiệt – Vĩ), dùng để gộp các phần đã hoàn thành của từng thành viên trước khi đưa vào `main`.  
> Mỗi thành viên giữ thêm một nhánh riêng để phát triển độc lập:
> - `member1-loi-knn` — Lợi (KNN)
> - `member2-kiet-decision-tree` — Kiệt (Decision Tree + tích hợp hệ thống)
> - `member3-vinh-random-forest` — Vĩ (Random Forest)

## 1. Cấu trúc thư mục thống nhất

```text
Movie-Recommendation/
├── README.md
├── docs/
│   ├── random-forest-report.md        ✅ Vĩ (Random Forest)
│   └── ... (báo cáo KNN, Decision Tree)
├── dataset/
│   └── 24110387_Buoi2.csv             ✅ Dữ liệu thử nghiệm chung (Ames Housing)
├── src/
│   ├── knn_loi.ipynb / knn.py         ⏳ Lợi
│   ├── decision_tree_kiet.ipynb       ⏳ Kiệt
│   └── random_forest_vinh.ipynb       ✅ Vĩ (Random Forest)
├── models/                            ⏳ Mô hình đã huấn luyện
├── app/                               ⏳ Giao diện Streamlit (Kiệt)
└── requirements.txt                   ⏳ Danh sách thư viện
```

## 2. Hợp nhất dữ liệu & nhãn (đồng bộ 3 mô hình)

Tất cả 3 thuật toán dùng **cùng bộ dữ liệu, cùng cách chia tập và cùng nhãn** để việc so sánh là công bằng:

- Đọc `dataset/24110387_Buoi2.csv` (1.460 dòng × 230 cột, đã One-hot sẵn; nếu không có `SalePrice` thì dùng `GrLivArea` làm biến mục tiêu `y` và loại bỏ `GrLivArea`, `1stFlrSF`, `2ndFlrSF`, `LowQualFinSF` để tránh rò rỉ dữ liệu).
- Đổi cột `bool → int 0/1`; điền NaN bằng median từng cột.
- Chia **Train 70% / Validation 15% / Test 15%** với `np.random.default_rng(42).permutation(n_total)` (cùng seed 42 → cùng chỉ số train/val/test cho cả 3 mô hình).
- Min–Max **chỉ fit trên Train**; cột One-hot giữ nguyên `0/1`.
- Nhãn phân loại:
  - 2 lớp: `y_bin = (y >= median(y_train)).astype(int)` → `Thấp (0) / Cao (1)`
  - 3 lớp: `q33, q67 = np.quantile(y_train, [1/3, 2/3])` → `Thấp (0) / Trung bình (1) / Cao (2)`
- Validation **chỉ dùng để chọn siêu tham số**; Test **chỉ đánh giá một lần cuối**.

## 3. Giao diện dự đoán chung (để `app/` gọi được cả 3 mô hình)

Mỗi mô hình nên expose cùng một hợp đồng:

```python
class ModelWrapper:
    def fit(self, X_train, y_train): ...
    def predict(self, X): ...          # trả về nhãn lớp (2 lớp hoặc 3 lớp)
    def predict_proba(self, X): ...    # trả về xác suất từng lớp, nếu có
```

Với Random Forest của Vĩ: `RandomForestManual(n_trees=25, m_features=15, criterion="gini", feature_mode="per_node", max_depth=12, min_samples_split=8, seed=42)` — có `fit(X, y)`, `predict(X)`, `predict_all_trees(X)`, `feature_importances_`.

## 4. Quy trình đóng góp

1. Phát triển trên nhánh riêng của mình (`memberX-...`), commit rõ ràng.
2. Merge / cherry-pick phần đã xong vào `integration-common` (nhánh chung).
3. Khi cả 3 thành viên đã gộp xong và `app/` chạy được với cả 3 mô hình → gộp `integration-common` vào `main`.
4. Không push trực tiếp lên `main` khi chưa có sự thống nhất của nhóm.

## 5. Trạng thái hiện tại

| Thành viên | Phần việc | Nhánh riêng | Đã gộp vào `integration-common` |
|---|---|---|---|
| Lợi | KNN | chưa push | ⏳ chưa có |
| Kiệt | Decision Tree + tích hợp Streamlit | chưa push | ⏳ chưa có |
| **Vĩ** | **Random Forest + báo cáo** | `member3-vinh-random-forest` ✅ | **✅ đã gộp** |
