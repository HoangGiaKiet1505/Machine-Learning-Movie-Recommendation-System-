
#  MOVIE RECOMMENDATION SYSTEM
### Hệ thống gợi ý phim sử dụng Machine Learning
**Course:** Machine Learning

**Project:** Movie Recommendation System

**Team Members:** Lợi – Kiệt – Vĩ

## 1. Giới thiệu dự án

Movie Recommendation System là dự án xây dựng hệ thống gợi ý phim ứng dụng Machine Learning.

Hệ thống hướng đến việc hỗ trợ người dùng tìm kiếm và khám phá những bộ phim phù hợp thông qua dữ liệu phim và kết quả phân tích của các thuật toán học máy.

Đây là dự án cuối kỳ môn Machine Learning, được thực hiện bởi nhóm gồm 3 thành viên.

## 2. Mục tiêu dự án

- Tìm hiểu cách ứng dụng Machine Learning vào hệ thống gợi ý.
- Thu thập và tiền xử lý dữ liệu phim.
- Xây dựng 3 mô hình Machine Learning.
- Đánh giá và so sánh kết quả của các mô hình.
- Phát triển ứng dụng web cho phép người dùng tìm kiếm và nhận gợi ý phim.

## 3. Các thuật toán sử dụng

| STT | Thuật toán | Mô tả |
|---|---|---|
| 1 | K-Nearest Neighbors (KNN) | Tìm các bộ phim hoặc dữ liệu có đặc điểm gần nhau. |
| 2 | Decision Tree | Dự đoán sở thích dựa trên các đặc trưng đầu vào. |
| 3 | Random Forest | Kết hợp nhiều cây quyết định để đưa ra dự đoán. |

Nhóm sẽ triển khai các thuật toán trên cùng bài toán và bộ dữ liệu để đánh giá, so sánh kết quả.

## 4. Công nghệ sử dụng

- **Python:** Ngôn ngữ lập trình chính.
- **Pandas, NumPy:** Xử lý và phân tích dữ liệu.
- **Scikit-learn:** Xây dựng và huấn luyện mô hình.
- **Streamlit:** Xây dựng giao diện ứng dụng web.
- **Matplotlib, Seaborn:** Trực quan hóa dữ liệu.

## 5. Phân công thành viên

| Thành viên | Nhiệm vụ |
|---|---|
| **Lợi** | Nghiên cứu, triển khai và đánh giá thuật toán KNN. |
| **Kiệt** | Nghiên cứu, triển khai Decision Tree và phụ trách tích hợp hệ thống. |
| **Vĩ** | Nghiên cứu, triển khai và đánh giá thuật toán Random Forest. |

### Công việc chung

Cả 3 thành viên cùng phối hợp:
- Lựa chọn và xử lý bộ dữ liệu.
- Thống nhất dữ liệu đầu vào cho các mô hình.
- Kiểm thử và so sánh kết quả.
- Hoàn thiện giao diện ứng dụng.
- Viết báo cáo và chuẩn bị thuyết trình.

## 6. Sản phẩm dự kiến

Nhóm hướng đến xây dựng một ứng dụng web có các chức năng:

1. Tìm kiếm phim theo tên.
2. Hiển thị thông tin phim.
3. Gợi ý các bộ phim phù hợp.
4. Hiển thị kết quả từ 3 thuật toán.
5. So sánh kết quả giữa các mô hình.

## 7. Cấu trúc thư mục

```text
Movie-Recommendation/
│
├── README.md
│
├── docs/
│   ├── integration-guide.md
│   ├── knn-report.md
│   ├── decision-tree-report.md
│   └── random-forest-report.md
│
├── dataset/
│
├── src/
│
├── models/
│
├── app/
│
└── requirements.txt
```

| Thư mục | Chức năng |
|---|---|
| `docs/` | Tài liệu và phân công dự án |
| `dataset/` | Lưu trữ dữ liệu phim |
| `src/` | Mã nguồn các thuật toán |
| `models/` | Lưu các mô hình đã huấn luyện |
| `app/` | Mã nguồn giao diện ứng dụng |

## 8. Trạng thái dự án

**Current Status:** Integrated & Tested

Nhóm đã hoàn thiện tiền xử lý dữ liệu TMDB (`4.803` phim × `1.039` đặc trưng), triển khai 3 thuật toán tự cài đặt bằng NumPy (KNN, Decision Tree, Random Forest) cho 2 bài toán (`vote_bin` và `vote_class`), lưu đầy đủ mô hình/báo cáo đánh giá và tích hợp vào ứng dụng Streamlit (`app/app.py`).

## 9. Nguồn dữ liệu tham khảo

- [MovieLens Dataset](https://grouplens.org/datasets/movielens/)
- [TMDB Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)

---

