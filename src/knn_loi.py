from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

SUPPORTED_METRICS = ("euclidean", "manhattan", "cosine")
SUPPORTED_WEIGHTS = ("uniform", "distance")


def compute_distances(X_query, X_ref, metric: str = "cosine") -> np.ndarray:
    """
    Tính ma trận khoảng cách kích thước (n_query, n_ref) bằng NumPy vector hóa:
    - euclidean: sqrt(||x||^2 + ||z||^2 - 2 * x.z^T)
    - cosine   : 1 - (x.z^T) / (||x|| * ||z||)
    - manhattan: sum_j |x_j - z_j| (tối ưu nhân ma trận cho các cột nhị phân 0/1)
    """
    Q = np.ascontiguousarray(np.asarray(X_query, dtype=np.float64))
    R = np.ascontiguousarray(np.asarray(X_ref, dtype=np.float64))
    if Q.ndim == 1:
        Q = Q.reshape(1, -1)

    metric_key = metric.strip().lower()
    if metric_key == "euclidean":
        q_sq = np.sum(Q * Q, axis=1, keepdims=True)
        r_sq = np.sum(R * R, axis=1, keepdims=True).T
        return np.sqrt(np.maximum(0.0, q_sq + r_sq - 2.0 * (Q @ R.T)))

    if metric_key == "cosine":
        q_norm = np.linalg.norm(Q, axis=1, keepdims=True)
        r_norm = np.linalg.norm(R, axis=1, keepdims=True).T
        sim = np.clip((Q @ R.T) / np.maximum(q_norm * r_norm, 1e-12), -1.0, 1.0)
        return np.maximum(0.0, 1.0 - sim)

    if metric_key == "manhattan":
        bin_mask = np.all((Q == 0.0) | (Q == 1.0), axis=0) & np.all(
            (R == 0.0) | (R == 1.0), axis=0
        )
        dist = np.zeros((Q.shape[0], R.shape[0]), dtype=np.float64)
        if np.any(bin_mask):
            Qb, Rb = Q[:, bin_mask], R[:, bin_mask]
            dist += np.maximum(
                0.0,
                np.sum(Qb, axis=1, keepdims=True)
                + np.sum(Rb, axis=1, keepdims=True).T
                - 2.0 * (Qb @ Rb.T),
            )
        if np.any(~bin_mask):
            Qc, Rc = Q[:, ~bin_mask], R[:, ~bin_mask]
            for s in range(0, Qc.shape[0], 64):
                e = min(s + 64, Qc.shape[0])
                dist[s:e] += np.sum(np.abs(Qc[s:e, None, :] - Rc[None, :, :]), axis=2)
        return dist

    raise ValueError(f"Độ đo '{metric}' không hợp lệ. Chọn trong {SUPPORTED_METRICS}.")


class KNNModel:
    """
    Lớp xây dựng mô hình K-Nearest Neighbors (KNN) cài đặt thuần NumPy.
    Đồng bộ giao diện (fit, predict, predict_proba, classes, get_params) với DecisionTreeModel.
    """

    def __init__(
        self,
        n_neighbors: int = 15,
        metric: str = "cosine",
        weights: str = "distance",
        batch_size: int = 256,
    ) -> None:
        if int(n_neighbors) < 1:
            raise ValueError("n_neighbors phải >= 1.")
        if metric.lower() not in SUPPORTED_METRICS:
            raise ValueError(f"metric phải thuộc {SUPPORTED_METRICS}.")
        if weights.lower() not in SUPPORTED_WEIGHTS:
            raise ValueError(f"weights phải thuộc {SUPPORTED_WEIGHTS}.")

        self.n_neighbors = int(n_neighbors)
        self.metric = metric.lower()
        self.weights = weights.lower()
        self.batch_size = max(1, int(batch_size))

        self.X_train_: Optional[np.ndarray] = None
        self.y_train_: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None

    def fit(self, X_train, y_train) -> "KNNModel":
        """Bước 1 (Lazy Learning): Lưu trữ tập mẫu huấn luyện và danh sách lớp."""
        X_arr = np.ascontiguousarray(np.asarray(X_train, dtype=np.float64))
        y_arr = np.asarray(y_train).ravel()
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("Số dòng X_train và y_train không khớp.")
        if self.n_neighbors > X_arr.shape[0]:
            raise ValueError("n_neighbors vượt quá số lượng mẫu huấn luyện.")

        self.X_train_ = X_arr
        self.y_train_ = y_arr
        self.classes_ = np.unique(y_arr)
        return self

    def kneighbors(
        self, X, n_neighbors: Optional[int] = None, return_distance: bool = True
    ) -> Tuple[np.ndarray, np.ndarray] | np.ndarray:
        """Bước 2 & 3: Tính khoảng cách và chọn K láng giềng gần nhất."""
        if self.X_train_ is None:
            raise RuntimeError("Mô hình chưa được gọi .fit().")

        k = self.n_neighbors if n_neighbors is None else int(n_neighbors)
        X_q = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
        if X_q.ndim == 1:
            X_q = X_q.reshape(1, -1)

        neigh_dist = np.empty((X_q.shape[0], k), dtype=np.float64)
        neigh_ind = np.empty((X_q.shape[0], k), dtype=np.int64)

        for start in range(0, X_q.shape[0], self.batch_size):
            end = min(start + self.batch_size, X_q.shape[0])
            d_batch = compute_distances(X_q[start:end], self.X_train_, self.metric)
            order = np.argsort(d_batch, axis=1, kind="stable")[:, :k]
            neigh_ind[start:end] = order
            neigh_dist[start:end] = np.take_along_axis(d_batch, order, axis=1)

        return (neigh_dist, neigh_ind) if return_distance else neigh_ind

    def predict_proba(self, X) -> np.ndarray:
        """Bước 4a: Tính xác suất thuộc từng lớp dựa trên phiếu bầu của K láng giềng."""
        if self.y_train_ is None or self.classes_ is None:
            raise RuntimeError("Mô hình chưa được gọi .fit().")

        neigh_dist, neigh_ind = self.kneighbors(X, return_distance=True)
        neigh_labels = self.y_train_[neigh_ind]

        if self.weights == "uniform":
            w = np.ones_like(neigh_dist, dtype=np.float64)
        else:
            zero_mask = neigh_dist <= 1e-12
            has_zero = np.any(zero_mask, axis=1)
            w = np.empty_like(neigh_dist, dtype=np.float64)
            if np.any(has_zero):
                w[has_zero] = zero_mask[has_zero].astype(np.float64)
            if np.any(~has_zero):
                w[~has_zero] = 1.0 / neigh_dist[~has_zero]

        proba = np.zeros((neigh_dist.shape[0], len(self.classes_)), dtype=np.float64)
        for idx, cls in enumerate(self.classes_):
            proba[:, idx] = np.sum(w * (neigh_labels == cls), axis=1)

        row_sums = np.sum(proba, axis=1, keepdims=True)
        return np.divide(
            proba,
            row_sums,
            out=np.full_like(proba, 1.0 / len(self.classes_)),
            where=row_sums > 0.0,
        )

    def predict(self, X) -> np.ndarray:
        """Bước 4b: Chọn nhãn lớp có xác suất bầu chọn lớn nhất."""
        if self.classes_ is None:
            raise RuntimeError("Mô hình chưa được gọi .fit().")
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    @property
    def classes(self) -> np.ndarray:
        return self.classes_

    def get_params(self, deep: bool = True) -> Dict:
        return {
            "n_neighbors": self.n_neighbors,
            "metric": self.metric,
            "weights": self.weights,
        }


def recommend_similar_movies(
    X_scaled: pd.DataFrame,
    df_meta: pd.DataFrame,
    movie_index: int,
    top_k: int = 10,
    metric: str = "cosine",
) -> pd.DataFrame:
    """Tìm Top-K bộ phim có đặc trưng nội dung gần nhất với bộ phim tại vị trí movie_index."""
    X_arr = np.asarray(X_scaled, dtype=np.float64)
    dists = compute_distances(X_arr[movie_index : movie_index + 1], X_arr, metric).ravel()
    order = [int(i) for i in np.argsort(dists, kind="stable") if int(i) != movie_index][:top_k]

    cols = [c for c in ("id", "title", "release_year", "vote_average") if c in df_meta.columns]
    result = df_meta.iloc[order][cols].copy().reset_index(drop=True)
    result["distance"] = np.round(dists[order], 4)
    result["similarity"] = np.round(
        1.0 - dists[order] if metric == "cosine" else 1.0 / (1.0 + dists[order]), 4
    )
    return result
