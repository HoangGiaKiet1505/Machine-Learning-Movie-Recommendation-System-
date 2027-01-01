# Common Integration Guidelines / Hướng dẫn tích hợp chung

> Nhánh `integration-common` là nhánh **chung của cả nhóm** (Lợi – Kiệt – Vĩ), dùng để gộp các phần đã hoàn thành của từng thành viên trước khi đưa vào `main`.  
> Mỗi thành viên giữ thêm một nhánh riêng để phát triển độc lập:
> - `member1-loi-knn` — Lợi (KNN)
> - `member2-kiet-decision-tree` — Kiệt (Decision Tree + tích hợp hệ thống)
> - `member3-vinh-random-forest` — Vĩ (Random Forest)

## 1. Dữ liệu chính của cả nhóm

**Nguồn đã chọn:** [TMDB 5000 Movie Dataset (Kaggle)](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) — link thứ 2 trong README.  
**File dùng chung:** `dataset/movies_tmdb_clean.csv` (4.803 phim × 1.049 cột: 6 metadata + 1.039 đặc trưng + 4 cột nhãn/thông tin điểm).

Tiền xử lý từ `tmdb_5000_movies.csv` + `tmdb_5000_credits.csv`:
- Tách JSON `genres`, `keywords`, `production_companies`, `production_countries`, `spoken_languages` thành One-hot `0/1` (ngưỡng tần suất: genres/countries/languages ≥ 5, keywords/companies ≥ 10).
- `budget`, `revenue`, `popularity` → `log1p`; trích `release_year`, `release_month`; `overview_len`, `has_homepage`, `has_tagline`.
- `original_language`, `status` → One-hot.

## 2. Cấu trúc thư mục thống nhất

```text
Movie-Recommendation/
├── README.md
├── docs/
│   ├── knn-report.md                  ✅ Lợi (KNN)
│   ├── decision-tree-report.md        ✅ Kiệt (Decision Tree)
│   ├── random-forest-report.md        ✅ Vĩ (Random Forest)
│   └── integration-guide.md           ✅ Hướng dẫn chung
├── dataset/
│   └── movies_tmdb_clean.csv          ✅ Dữ liệu phim chính (TMDB)
├── src/
│   ├── knn_loi.py & train_knn_loi.py                     ✅ Lợi
│   ├── decision_tree_kiet.py & train_decision_tree_kiet.py ✅ Kiệt
│   └── random_forest_vinh.py & train_random_forest_vinh.py ✅ Vĩ
├── models/                            ✅ 6 file .joblib + 6 file evaluation_*.json
├── app/
│   └── app.py                         ✅ Giao diện Streamlit (Kiệt)
└── requirements.txt                   ✅ Danh sách thư viện
```

## 3. Hợp nhất dữ liệu & nhãn (đồng bộ 3 mô hình)

Tất cả 3 thuật toán dùng **cùng bộ dữ liệu, cùng cách chia tập và cùng nhãn** để so sánh công bằng:

- Đọc `dataset/movies_tmdb_clean.csv`.
- `X` = tất cả cột **trừ** `META_COLS = ["id", "title", "original_title", "original_language", "status", "release_date"]` và `LABEL_COLS = ["vote_average", "vote_count", "vote_bin", "vote_class"]`.
  - ⚠️ **Không đưa `vote_average`, `vote_count` vào `X`** để tránh rò rỉ nhãn. `id, title, release_date` chỉ để hiển thị tên phim gợi ý.
- Chia **Train 70% / Validation 15% / Test 15%** với `np.random.default_rng(42).permutation(n_total)` → `3362 / 720 / 721` phim (cùng seed → cùng chỉ số cho cả 3 mô hình).
- Min–Max **chỉ fit trên Train**; cột One-hot giữ nguyên `0/1`.
- Nhãn phân loại (có sẵn trong CSV):
  - 2 lớp `vote_bin`: `vote_average >= 6,20` (median) → `Thấp (0) / Cao (1)`.
  - 3 lớp `vote_class`: tertile `q33 = 5,8`, `q67 = 6,6` → `Thấp (0) / Trung bình (1) / Cao (2)`.
- Validation **chỉ dùng để chọn siêu tham số**; Test **chỉ đánh giá một lần cuối**.

## 4. Giao diện dự đoán chung (để `app/` gọi được cả 3 mô hình)

```python
class ModelWrapper:
    def fit(self, X_train, y_train): ...
    def predict(self, X): ...          # trả về nhãn lớp (2 lớp hoặc 3 lớp)
    def predict_proba(self, X): ...    # trả về xác suất từng lớp, nếu có
```

Với Random Forest của Vĩ: `RandomForestManual(n_trees=25, m_features=32, criterion="gini", feature_mode="per_node", max_depth=8, min_samples_split=10, seed=42)` — có `fit(X, y)`, `predict(X)`, `predict_all_trees(X)`, `feature_importances_`.

## 5. Quy trình đóng góp

1. Phát triển trên nhánh riêng (`memberX-...`), commit rõ ràng.
2. Merge / cherry-pick phần đã xong vào `integration-common`.
3. Khi cả 3 thành viên đã gộp xong và `app/` chạy được với cả 3 mô hình → gộp `integration-common` vào `main`.
4. Không push trực tiếp lên `main` khi chưa có thống nhất của nhóm.

## 6. Trạng thái hiện tại

| Thành viên | Phần việc | Nhánh riêng | Đã gộp vào `main` |
|---|---|---|---|
| **Lợi** | **KNN + báo cáo (TMDB)** | `member1-loi-knn` ✅ | **✅ đã gộp** |
| **Kiệt** | **Decision Tree + tích hợp Streamlit + báo cáo** | `member2-kiet-decision-tree-manual` ✅ | **✅ đã gộp** |
| **Vĩ** | **Random Forest + báo cáo (TMDB)** | `member3-vinh-random-forest` ✅ | **✅ đã gộp** |
