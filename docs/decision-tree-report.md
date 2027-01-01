# Báo cáo thuật toán Decision Tree — Kiệt

## 1. Mục tiêu
Triển khai Decision Tree cho bài toán phân loại dựa trên dữ liệu TMDB đã được nhóm tiền xử lý. Mô hình được đánh giá trên cùng tập dữ liệu, cùng cách chia tập và cùng nhãn với các thành viên còn lại.

## 2. Dữ liệu và nhãn
Sử dụng `dataset/movies_tmdb_clean.csv`.

Hai bài toán phân loại được triển khai riêng:
- `vote_bin`: 2 lớp, điểm đánh giá thấp/cao theo ngưỡng đã thống nhất trong tài liệu tích hợp.
- `vote_class`: 3 lớp, thấp/trung bình/cao theo các ngưỡng đã thống nhất.

Các cột metadata và nhãn bị loại khỏi ma trận đặc trưng `X`. Đặc biệt, `vote_average` và `vote_count` không được đưa vào `X` để tránh rò rỉ nhãn.

## 3. Thuật toán
Decision Tree tự cài đặt bằng NumPy (`DecisionTreeModel` trong `src/decision_tree_kiet.py`), xây dựng cây phân chia nhị phân theo tiêu chí giảm độ hỗn loạn (Gini Impurity hoặc Entropy / Information Gain), tìm ngưỡng midpoint tốt nhất bằng duyệt vector hóa, dự đoán nhãn và xác suất tại nút lá, đồng thời tính độ quan trọng đặc trưng (`feature_importances_`).

Các siêu tham số được thử nghiệm (24 cấu hình cho mỗi bài toán):
- `criterion`: `gini` hoặc `entropy`.
- `max_depth`: `5`, `8`, `12` hoặc `None` (không giới hạn).
- `min_samples_leaf`: `2`, `5` hoặc `10`.
- `min_samples_split`: `10`.
- `random_state`: `42`.

Siêu tham số được lựa chọn dựa trên Macro-F1 của tập Validation (`720` phim).

## 4. Tiền xử lý và chia tập
- Dùng seed `42` và một phép hoán vị chỉ số chung (`np.random.default_rng(42).permutation(4803)`).
- Chia dữ liệu theo tỷ lệ 70% Train (`3.362`), 15% Validation (`720`), 15% Test (`721`).
- Điền giá trị thiếu bằng median, chỉ fit trên Train.
- Min-Max Scaling chỉ fit trên Train cho 7 cột liên tục; 1.032 cột nhị phân `0/1` được giữ nguyên.
- Tập Test chỉ được dùng để đánh giá cuối cùng sau khi chọn siêu tham số.

## 5. Đánh giá
Chương trình xuất:
- Accuracy, Precision macro, Recall macro, F1-score macro.
- Confusion matrix và Classification report theo từng lớp.

### Kết quả thực nghiệm trên tập Test (`721` phim)

| Bài toán | Cấu hình tốt nhất (Validation) | Val Macro-F1 | Test Accuracy | Test Precision (Macro) | Test Recall (Macro) | Test Macro-F1 |
|---|---|---:|---:|---:|---:|---:|
| **`vote_bin` (2 lớp)** | `entropy`, `max_depth=12`, `min_samples_leaf=5`, `min_samples_split=10` | **0.7305** | **72.26%** | **0.7212** | **0.7238** | **0.7212** |
| **`vote_class` (3 lớp)** | `gini`, `max_depth=8`, `min_samples_leaf=10`, `min_samples_split=10` | **0.5582** | **53.81%** | **0.5374** | **0.5375** | **0.5371** |

- **Confusion Matrix (`vote_bin`):** `[[235, 85], [115, 286]]`
- **Confusion Matrix (`vote_class`):** `[[145, 68, 20], [69, 96, 71], [32, 73, 147]]`
- **File kết quả:** `models/decision_tree/decision_tree_vote_bin.joblib`, `models/decision_tree/decision_tree_vote_class.joblib`, `models/decision_tree/evaluation_vote_bin.json`, `models/decision_tree/evaluation_vote_class.json`.

## 6. Hạn chế và hướng cải thiện
Decision Tree đơn lẻ có thể nhạy với thay đổi dữ liệu và dễ overfit nếu cây quá sâu. Có thể cải thiện bằng cách giới hạn độ sâu, tăng số mẫu tối thiểu ở lá và so sánh với Random Forest.

## 7. File triển khai
- `src/decision_tree_kiet.py`
- `src/train_decision_tree_kiet.py`
