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
Decision Tree xây dựng các nút phân chia dữ liệu theo đặc trưng, nhằm tạo ra các nhóm có nhãn tương đối đồng nhất. Trong triển khai này, mô hình sử dụng `DecisionTreeClassifier` của Scikit-learn.

Các siêu tham số được thử nghiệm:
- `criterion`: Gini hoặc Entropy.
- `max_depth`: 5, 8, 12 hoặc không giới hạn.
- `min_samples_leaf`: 2, 5 hoặc 10.
- `min_samples_split`: 10.

Siêu tham số được lựa chọn dựa trên macro-F1 của tập validation.

## 4. Tiền xử lý và chia tập
- Dùng seed 42 và một phép hoán vị chỉ số chung.
- Chia dữ liệu theo tỷ lệ 70% train, 15% validation, 15% test.
- Điền giá trị thiếu bằng median, chỉ fit trên train.
- Min-Max Scaling chỉ fit trên train; cột nhị phân 0/1 được giữ nguyên.
- Tập test chỉ được dùng để đánh giá cuối cùng sau khi chọn siêu tham số.

## 5. Đánh giá
Chương trình xuất:
- Accuracy.
- Precision macro.
- Recall macro.
- F1-score macro.
- Confusion matrix.
- Classification report theo từng lớp.

**Kết quả thực nghiệm:** Chưa điền. Cần chạy chương trình trên đúng file `movies_tmdb_clean.csv` của nhóm rồi cập nhật số liệu thực tế vào đây.

## 6. Hạn chế và hướng cải thiện
Decision Tree đơn lẻ có thể nhạy với thay đổi dữ liệu và dễ overfit nếu cây quá sâu. Có thể cải thiện bằng cách giới hạn độ sâu, tăng số mẫu tối thiểu ở lá và so sánh với Random Forest.

## 7. File triển khai
- `src/decision_tree_kiet.py`
- `src/train_decision_tree_kiet.py`
