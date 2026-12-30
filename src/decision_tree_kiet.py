
from __future__ import annotations

from typing import Any, Optional

import numpy as np


class DecisionTreeModel:
    """
    Mô hình Cây quyết định được tự cài đặt bằng NumPy.

    Hỗ trợ:
    - Gini Impurity
    - Entropy
    - Information Gain
    - Tìm ngưỡng chia tốt nhất
    - Xây dựng cây bằng đệ quy
    - Dự đoán nhãn và xác suất
    - Tính độ quan trọng của đặc trưng
    """

    def __init__(
        self,
        criterion: str = "gini",
        max_depth: Optional[int] = 8,
        min_samples_split: int = 10,
        min_samples_leaf: int = 5,
        random_state: int = 42,
        class_weight: Any = None,
    ) -> None:

        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion phải là 'gini' hoặc 'entropy'.")

        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.class_weight = class_weight

        self.classes_: Optional[np.ndarray] = None
        self.n_features_in_: Optional[int] = None
        self.tree_: Optional[dict] = None
        self.feature_importances_ = None

    # Bước 1: Tính Gini Impurity
    def gini(self, y):
        if len(y) == 0:
            return 0.0

        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)

        return 1.0 - np.sum(probabilities ** 2)

    # Bước 2: Tính Entropy
    def entropy(self, y):
        if len(y) == 0:
            return 0.0

        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)

        return -np.sum(
            probabilities * np.log2(probabilities + 1e-12)
        )

    # Chọn tiêu chí đánh giá độ hỗn loạn
    def _impurity(self, y, sample_weight):
        if len(y) == 0:
            return 0.0

        class_counts = np.bincount(
            y,
            weights=sample_weight,
            minlength=len(self.classes_)
        )

        probabilities = class_counts / np.sum(class_counts)

        if self.criterion == "gini":
            return 1.0 - np.sum(probabilities ** 2)

        probabilities = probabilities[probabilities > 0]

        return -np.sum(
            probabilities * np.log2(probabilities)
        )

    # Bước 3: Tính Information Gain hoặc Gini Gain
    def calculate_information_gain(
        self,
        y,
        y_left,
        y_right,
        weights,
        weights_left,
        weights_right,
    ):
        total_weight = np.sum(weights)

        left_ratio = np.sum(weights_left) / total_weight
        right_ratio = np.sum(weights_right) / total_weight

        parent_impurity = self._impurity(y, weights)

        left_impurity = self._impurity(
            y_left, weights_left
        )

        right_impurity = self._impurity(
            y_right, weights_right
        )

        gain = (
            parent_impurity
            - left_ratio * left_impurity
            - right_ratio * right_impurity
        )

        return gain

    # Bước 4: Tìm đặc trưng và ngưỡng chia tốt nhất
    def find_best_split(self, X, y, sample_weight):
        n_samples, n_features = X.shape

        best_gain = 0.0
        best_feature = None
        best_threshold = None

        n_classes = len(self.classes_)

        for feature_index in range(n_features):

            feature_values = X[:, feature_index]

            # Sắp xếp dữ liệu theo giá trị của đặc trưng
            sorted_indices = np.argsort(feature_values)

            sorted_values = feature_values[sorted_indices]
            sorted_y = y[sorted_indices]
            sorted_weights = sample_weight[sorted_indices]

            # Chỉ xét vị trí mà giá trị đặc trưng thay đổi
            boundaries = np.where(
                sorted_values[:-1] < sorted_values[1:]
            )[0]

            if len(boundaries) == 0:
                continue

            # Mã hóa nhãn thành chỉ số lớp
            encoded_y = np.searchsorted(
                self.classes_, sorted_y
            )

            # Tính tổng trọng số của từng lớp ở phía trái
            weighted_labels = np.zeros(
                (n_samples, n_classes)
            )

            weighted_labels[
                np.arange(n_samples), encoded_y
            ] = sorted_weights

            cumulative_counts = np.cumsum(
                weighted_labels, axis=0
            )

            total_counts = cumulative_counts[-1]

            left_counts = cumulative_counts[boundaries]
            right_counts = total_counts - left_counts

            left_weights = np.sum(left_counts, axis=1)
            right_weights = np.sum(right_counts, axis=1)

            # Loại bỏ cách chia không đủ số mẫu tại nút lá
            valid = (
                (boundaries + 1 >= self.min_samples_leaf)
                & (
                    n_samples - boundaries - 1
                    >= self.min_samples_leaf
                )
            )

            if not np.any(valid):
                continue

            valid_boundaries = boundaries[valid]
            left_counts = left_counts[valid]
            right_counts = right_counts[valid]
            left_weights = left_weights[valid]
            right_weights = right_weights[valid]

            # Tính độ hỗn loạn của nút cha
            parent_counts = total_counts
            parent_weight = np.sum(parent_counts)

            parent_prob = parent_counts / parent_weight

            if self.criterion == "gini":
                parent_impurity = (
                    1.0 - np.sum(parent_prob ** 2)
                )
            else:
                positive = parent_prob > 0
                parent_impurity = -np.sum(
                    parent_prob[positive]
                    * np.log2(parent_prob[positive])
                )

            # Tính độ hỗn loạn của các nút con
            left_prob = (
                left_counts
                / left_weights[:, np.newaxis]
            )

            right_prob = (
                right_counts
                / right_weights[:, np.newaxis]
            )

            if self.criterion == "gini":
                left_impurity = (
                    1.0 - np.sum(left_prob ** 2, axis=1)
                )
                right_impurity = (
                    1.0 - np.sum(right_prob ** 2, axis=1)
                )
            else:
                left_log = np.zeros_like(left_prob)
                right_log = np.zeros_like(right_prob)

                np.log2(
                    left_prob,
                    out=left_log,
                    where=left_prob > 0
                )

                np.log2(
                    right_prob,
                    out=right_log,
                    where=right_prob > 0
                )

                left_impurity = -np.sum(
                    left_prob * left_log, axis=1
                )

                right_impurity = -np.sum(
                    right_prob * right_log, axis=1
                )

            # Tính mức giảm độ hỗn loạn
            gains = (
                parent_impurity
                - (left_weights / parent_weight)
                * left_impurity
                - (right_weights / parent_weight)
                * right_impurity
            )

            best_position = np.argmax(gains)
            gain = gains[best_position]

            if gain > best_gain:
                boundary = valid_boundaries[best_position]

                best_gain = gain
                best_feature = feature_index

                # Ngưỡng nằm giữa hai giá trị liên tiếp
                best_threshold = (
                    sorted_values[boundary]
                    + sorted_values[boundary + 1]
                ) / 2.0

        return best_feature, best_threshold, best_gain

    # Bước 5: Xây dựng cây quyết định bằng đệ quy
    def _build_tree(
        self,
        X,
        y,
        sample_weight,
        depth,
    ):
        n_samples = len(y)

        # Tính số lượng mẫu của từng lớp
        class_counts = np.bincount(
            y,
            weights=sample_weight,
            minlength=len(self.classes_)
        )

        predicted_class = self.classes_[
            np.argmax(class_counts)
        ]

        # Điều kiện dừng 1: Nút chỉ còn một lớp
        if len(np.unique(y)) == 1:
            return {
                "is_leaf": True,
                "class": predicted_class,
                "probabilities": class_counts / np.sum(class_counts),
            }

        # Điều kiện dừng 2: Đạt độ sâu tối đa
        if (
            self.max_depth is not None
            and depth >= self.max_depth
        ):
            return {
                "is_leaf": True,
                "class": predicted_class,
                "probabilities": class_counts / np.sum(class_counts),
            }

        # Điều kiện dừng 3: Không đủ mẫu để chia
        if n_samples < self.min_samples_split:
            return {
                "is_leaf": True,
                "class": predicted_class,
                "probabilities": class_counts / np.sum(class_counts),
            }

        # Tìm đặc trưng và ngưỡng chia tốt nhất
        feature, threshold, gain = self.find_best_split(
            X, y, sample_weight
        )

        # Không tìm được cách chia tốt hơn
        if feature is None or gain <= 1e-12:
            return {
                "is_leaf": True,
                "class": predicted_class,
                "probabilities": class_counts / np.sum(class_counts),
            }

        # Chia dữ liệu thành hai nhánh
        left_mask = X[:, feature] <= threshold
        right_mask = ~left_mask

        # Tính mức đóng góp của đặc trưng
        total_weight = np.sum(sample_weight)

        self.feature_importances_[feature] += (
            total_weight * gain
        )

        # Xây dựng cây con bên trái
        left_child = self._build_tree(
            X[left_mask],
            y[left_mask],
            sample_weight[left_mask],
            depth + 1,
        )

        # Xây dựng cây con bên phải
        right_child = self._build_tree(
            X[right_mask],
            y[right_mask],
            sample_weight[right_mask],
            depth + 1,
        )

        return {
            "is_leaf": False,
            "feature": feature,
            "threshold": threshold,
            "class": predicted_class,
            "left": left_child,
            "right": right_child,
        }

    # Bước 6: Huấn luyện mô hình
    def fit(self, X_train, y_train):
        X = np.asarray(X_train, dtype=float)
        y_original = np.asarray(y_train)

        if X.ndim != 2:
            raise ValueError("X_train phải là ma trận 2 chiều.")

        if len(X) != len(y_original):
            raise ValueError("X_train và y_train không cùng số mẫu.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X_train còn chứa NaN hoặc vô cực.")

        if len(X) == 0:
            raise ValueError("Dữ liệu huấn luyện đang rỗng.")

        self.classes_, y = np.unique(
            y_original, return_inverse=True
        )

        self.n_features_in_ = X.shape[1]

        # Khởi tạo trọng số ban đầu
        sample_weight = np.ones(len(y), dtype=float)

        # Hỗ trợ cân bằng trọng số các lớp
        if self.class_weight == "balanced":
            class_counts = np.bincount(y)

            class_weights = len(y) / (
                len(self.classes_) * class_counts
            )

            sample_weight = class_weights[y]

        elif isinstance(self.class_weight, dict):
            sample_weight = np.array([
                self.class_weight.get(label, 1.0)
                for label in y_original
            ], dtype=float)

        self.feature_importances_ = np.zeros(
            self.n_features_in_, dtype=float
        )

        # Bắt đầu xây dựng cây từ nút gốc
        self.tree_ = self._build_tree(
            X,
            y,
            sample_weight,
            depth=0,
        )

        # Chuẩn hóa độ quan trọng của đặc trưng
        total_importance = np.sum(
            self.feature_importances_
        )

        if total_importance > 0:
            self.feature_importances_ /= total_importance

        return self

    # Bước 7: Dự đoán một mẫu dữ liệu
    def predict_one(self, sample):
        node = self.tree_

        while not node["is_leaf"]:

            feature = node["feature"]
            threshold = node["threshold"]

            if sample[feature] <= threshold:
                node = node["left"]
            else:
                node = node["right"]

        return node["class"]

    # Bước 8: Dự đoán nhiều mẫu
    def predict(self, X):
        X = np.asarray(X, dtype=float)

        return np.array([
            self.predict_one(sample)
            for sample in X
        ])

    # Tính xác suất dự đoán tại nút lá
    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)

        probabilities = []

        for sample in X:
            node = self.tree_

            while not node["is_leaf"]:
                if (
                    sample[node["feature"]]
                    <= node["threshold"]
                ):
                    node = node["left"]
                else:
                    node = node["right"]

            probabilities.append(node["probabilities"])

        return np.asarray(probabilities)

    @property
    def classes(self):
        return self.classes_

    def get_params(self, deep: bool = True):
        return {
            "criterion": self.criterion,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "random_state": self.random_state,
            "class_weight": self.class_weight,
        }
