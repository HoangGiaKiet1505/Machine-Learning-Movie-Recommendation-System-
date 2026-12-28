
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from sklearn.tree import DecisionTreeClassifier


class DecisionTreeModel:
    """
    Lớp xây dựng mô hình Cây quyết định (Decision Tree).
    Sử dụng DecisionTreeClassifier từ thư viện sklearn.
    """

    def __init__(
        self,
        criterion: str = "gini",           # Tiêu chí đánh giá độ tốt khi chia nhánh
        max_depth: Optional[int] = 8,      # Độ sâu tối đa của cây
        min_samples_split: int = 10,       # Số mẫu tối thiểu để một nút được phép chia
        min_samples_leaf: int = 5,         # Số mẫu tối thiểu tại mỗi nút lá
        random_state: int = 42,            # Cố định kết quả ngẫu nhiên để dễ tái lập
        class_weight: Any = None,          # Trọng số các lớp, dùng khi dữ liệu mất cân bằng
    ) -> None:

        # Khởi tạo mô hình Decision Tree với các tham số đã cấu hình
        self.model = DecisionTreeClassifier(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            class_weight=class_weight,
        )

        # Lưu danh sách các nhãn lớp mà mô hình học được sau khi huấn luyện
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X_train, y_train):
        """
        Huấn luyện mô hình bằng dữ liệu đầu vào và nhãn tương ứng.

        X_train: Dữ liệu đặc trưng dùng để huấn luyện.
        y_train: Nhãn mục tiêu cần dự đoán.
        """

        # Chuyển dữ liệu đầu vào thành mảng NumPy kiểu số thực
        X_array = np.asarray(X_train, dtype=float)

        # Chuyển nhãn mục tiêu thành mảng NumPy
        y_array = np.asarray(y_train)

        # Tiến hành huấn luyện cây quyết định
        self.model.fit(X_array, y_array)

        # Lưu lại các lớp mà mô hình đã học
        self.classes_ = self.model.classes_

        # Trả về mô hình sau khi huấn luyện để có thể gọi nối tiếp
        return self

    def predict(self, X):
        """
        Dự đoán nhãn lớp cho dữ liệu mới.

        Ví dụ:
        - vote_bin: Dự đoán phim thuộc nhóm đánh giá thấp hoặc cao.
        - vote_class: Dự đoán phim thuộc nhóm thấp, trung bình hoặc cao.
        """

        # Chuyển dữ liệu đầu vào sang NumPy rồi thực hiện dự đoán
        return self.model.predict(np.asarray(X, dtype=float))

    def predict_proba(self, X):
        """
        Dự đoán xác suất một mẫu thuộc từng lớp.

        Kết quả trả về là ma trận xác suất.
        Mỗi hàng tương ứng với một mẫu dữ liệu,
        mỗi cột tương ứng với một lớp trong model.classes_.
        """

        # Tính xác suất dự đoán cho từng lớp
        return self.model.predict_proba(np.asarray(X, dtype=float))

    @property
    def feature_importances_(self):
        """
        Trả về mức độ quan trọng của từng đặc trưng.

        Giá trị càng lớn thì đặc trưng đó càng đóng góp
        nhiều vào quá trình phân chia của cây quyết định.
        """

        return self.model.feature_importances_

    @property
    def classes(self):
        """
        Trả về danh sách các nhãn lớp mà mô hình đã học.
        """

        return self.model.classes_

    def get_params(self, deep: bool = True):
        """
        Lấy danh sách tham số cấu hình hiện tại của mô hình.

        deep=True: Lấy cả tham số của các thành phần bên trong
        nếu mô hình có các thành phần lồng nhau.
        """

        return self.model.get_params(deep=deep)
