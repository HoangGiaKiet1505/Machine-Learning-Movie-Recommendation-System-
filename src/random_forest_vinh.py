"""Random Forest th? c?ng - th?nh vi?n V?."""
import numpy as np

def entropy_from_counts(counts):
    total = np.sum(counts, axis=-1, keepdims=True)
    probs = np.divide(counts, total, out=np.zeros_like(counts, dtype=float), where=total > 0)
    log_p = np.where(probs > 0, np.log2(np.where(probs > 0, probs, 1.0)), 0.0)
    return -np.sum(probs * log_p, axis=-1)

def gini_from_counts(counts):
    total = np.sum(counts, axis=-1, keepdims=True)
    probs = np.divide(counts, total, out=np.zeros_like(counts, dtype=float), where=total > 0)
    return 1.0 - np.sum(probs ** 2, axis=-1)

def impurity_from_counts(counts, criterion="entropy"):
    return entropy_from_counts(counts) if criterion == "entropy" else gini_from_counts(counts)

def find_best_threshold_vectorized(x_col, y_idx, num_classes, criterion="entropy"):
    n = len(y_idx)
    if n <= 1:
        return None, -1.0, 0.0, 0.0
    order = np.argsort(x_col)          # B2.1.a: sắp xếp mẫu theo giá trị đặc trưng tăng dần
    x_s, y_s = x_col[order], y_idx[order]
    valid = x_s[:-1] != x_s[1:]        # B2.1.b: chỉ xét midpoint giữa 2 giá trị khác nhau
    if not np.any(valid):
        return None, -1.0, 0.0, 0.0
    # B2.1.c: đếm tích lũy số mẫu mỗi lớp bên trái / bên phải
    Y_oh = np.eye(num_classes, dtype=float)[y_s]
    left_counts = np.cumsum(Y_oh, axis=0)[:-1][valid]
    total_counts = np.sum(Y_oh, axis=0)
    right_counts = total_counts[None, :] - left_counts
    # B2.1.d: Gain = impurity cha - (tỷ lệ trái·imp trái + tỷ lệ phải·imp phải)
    parent_imp = float(impurity_from_counts(total_counts, criterion))
    left_imp = impurity_from_counts(left_counts, criterion)
    right_imp = impurity_from_counts(right_counts, criterion)
    n_left = np.sum(left_counts, axis=1)
    n_right = np.sum(right_counts, axis=1)
    weighted_imp = (n_left / n) * left_imp + (n_right / n) * right_imp
    gains = parent_imp - weighted_imp
    best_pos = int(np.argmax(gains))   # B2.1.e: chọn midpoint có Gain lớn nhất → t*
    thresholds = 0.5 * (x_s[:-1][valid] + x_s[1:][valid])
    return float(thresholds[best_pos]), float(gains[best_pos]), float(left_imp[best_pos]), float(right_imp[best_pos])

class DecisionTreeManual:
    def __init__(self, criterion="entropy", max_depth=5, min_samples_split=10,
                 max_features=None, feature_indices=None, seed=42):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features        # per_node: số đặc trưng chọn ngẫu nhiên tại mỗi nút
        self.feature_indices = feature_indices  # per_tree: tập cố định cho cả cây (đúng vở)
        self.rng = np.random.default_rng(seed)
        self.root = None
        self.num_classes = None
        self.feature_importances_ = None

    # Chức năng: khởi tạo và bắt đầu xây cây từ gốc (depth = 0)
    # Bước: B2.2.a — Huấn luyện cây trên tập Bootstrap
    def fit(self, X, y):
        self.classes_ = np.sort(np.unique(y))
        self.num_classes = len(self.classes_)
        self.n_features_ = X.shape[1]
        self.n_samples_total_ = len(y)
        self.feature_importances_ = np.zeros(self.n_features_, dtype=float)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[v] for v in y], dtype=int)
        self.root = self._build(X, y_idx, depth=0)
        return self

    # Chức năng: đệ quy xây nút / lá, trả về dict mô tả nút
    # Bước: B2.2.b — Chọn đặc trưng + ngưỡng tốt nhất, tách nhánh, dừng khi thỏa điều kiện
    def _build(self, X, y_idx, depth):
        counts = np.bincount(y_idx, minlength=self.num_classes)
        pred_idx = int(np.argmax(counts))       # nhãn nút = lớp đa số
        n_node = len(y_idx)

        # B2.2.b.1: Điều kiện dừng (thuần / quá sâu / quá ít mẫu)
        if (depth >= self.max_depth or n_node < self.min_samples_split or np.count_nonzero(counts) <= 1):
            return {"leaf": True, "pred": self.classes_[pred_idx], "counts": counts}

        # B2.2.b.2: Chọn tập đặc trưng ứng viên (per_tree cố định hoặc per_node ngẫu nhiên)
        if self.feature_indices is not None:
            cand_features = np.asarray(self.feature_indices)
        else:
            cand_features = np.arange(self.n_features_)
        if self.max_features is not None and self.max_features < len(cand_features):
            cand_features = self.rng.choice(cand_features, size=self.max_features, replace=False)

        # B2.2.b.3: Dò mọi đặc trưng ứng viên lấy (t*, Gain) tốt nhất bằng B2.1
        best_feat, best_thr, best_gain = None, None, 0.0
        for f in cand_features:
            thr, gain, _, _ = find_best_threshold_vectorized(X[:, f], y_idx, self.num_classes, self.criterion)
            if thr is not None and gain > best_gain + 1e-12:
                best_gain, best_feat, best_thr = gain, int(f), thr

        if best_feat is None:
            return {"leaf": True, "pred": self.classes_[pred_idx], "counts": counts}

        # B2.2.b.4: Tách dữ liệu theo ngưỡng ≤ t* / > t*
        left_mask = X[:, best_feat] <= best_thr
        right_mask = ~left_mask
        if not np.any(left_mask) or not np.any(right_mask):
            return {"leaf": True, "pred": self.classes_[pred_idx], "counts": counts}

        # B2.2.b.5: Cộng dồn mức giảm impurity có trọng số → Feature Importance
        self.feature_importances_[best_feat] += (n_node / self.n_samples_total_) * best_gain

        return {
            "leaf": False, "feature": best_feat, "threshold": best_thr, "gain": best_gain,
            "counts": counts,
            "left": self._build(X[left_mask], y_idx[left_mask], depth + 1),
            "right": self._build(X[right_mask], y_idx[right_mask], depth + 1),
        }

    # Chức năng: đi từ gốc tới lá để dự đoán 1 mẫu phim theo ngưỡng đã học
    # Bước: B3 (dự đoán của 1 cây, trước khi bầu chọn)
    def _predict_one(self, x, node):
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node["pred"]

    # Chức năng: dự đoán cho toàn bộ ma trận X bằng cây này
    # Bước: B3 — Trả về vector phiếu bầu của 1 cây
    def predict(self, X):
        return np.array([self._predict_one(x, self.root) for x in X])

def bootstrap_sample(X, y, rng):
    n = len(y)
    boot_idx = rng.integers(0, n, size=n)
    return X[boot_idx], y[boot_idx], boot_idx

def select_random_features(d, m, rng):
    return np.sort(rng.choice(d, size=min(m, d), replace=False))

class RandomForestManual:
    def __init__(self, n_trees=25, m_features=None, criterion="mixed",
                 feature_mode="per_node", max_depth=8, min_samples_split=10, seed=42):
        # B1: Chọn K = số cây, m = số đặc trưng ngẫu nhiên
        self.n_trees = n_trees
        self.m_features = m_features
        self.criterion = criterion
        self.feature_mode = feature_mode
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.seed = seed
        self.trees = []
        self.tree_info = []
        self.feature_importances_ = None

    # Chức năng: huấn luyện K cây trên K tập Bootstrap khác nhau
    # Bước: B1 + B2 — Lặp t = 1..K: Bootstrap → chọn m đặc trưng → xây cây
    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        m = self.m_features if self.m_features is not None else max(1, int(np.sqrt(d)))
        self.classes_ = np.sort(np.unique(y))
        self.trees, self.tree_info = [], []
        imp_sum = np.zeros(d, dtype=float)

        for t in range(self.n_trees):
            # B2.a: Lấy mẫu Bootstrap có hoàn lại cho cây thứ t
            X_boot, y_boot, boot_idx = bootstrap_sample(X, y, rng)

            # B2.b: Chọn tiêu chí tách nút (mixed → cây lẻ IG / cây chẵn GG)
            crit_t = ("entropy" if (t % 2 == 0) else "gini") if self.criterion == "mixed" else self.criterion

            # B2.c: Chọn m đặc trưng và xây cây quyết định (B2.2)
            if self.feature_mode == "per_tree":
                feat_idx = select_random_features(d, m, rng)
                tree = DecisionTreeManual(
                    criterion=crit_t, max_depth=self.max_depth,
                    min_samples_split=self.min_samples_split,
                    max_features=None, feature_indices=feat_idx,
                    seed=int(rng.integers(0, 1_000_000))
                ).fit(X_boot, y_boot)
            else:
                feat_idx = None
                tree = DecisionTreeManual(
                    criterion=crit_t, max_depth=self.max_depth,
                    min_samples_split=self.min_samples_split,
                    max_features=m, feature_indices=None,
                    seed=int(rng.integers(0, 1_000_000))
                ).fit(X_boot, y_boot)

            self.trees.append(tree)
            imp_sum += tree.feature_importances_
            unique_boot = len(np.unique(boot_idx))
            self.tree_info.append({
                "Cây": t + 1, "Tiêu chí": crit_t,
                "Mẫu duy nhất": unique_boot,
                "Tỷ lệ OOB (%)": (n - unique_boot) / n * 100.0,
                "Đặc trưng": feat_idx
            })

        # B2.d: Feature Importance = trung bình giảm impurity của tất cả K cây
        total_imp = imp_sum.sum()
        self.feature_importances_ = (imp_sum / total_imp) if total_imp > 0 else imp_sum
        return self

    # Chức năng: lấy ma trận phiếu bầu (K cây × n mẫu phim)
    # Bước: B3.a — Mỗi cây đưa ra 1 dự đoán cho mỗi mẫu
    def predict_all_trees(self, X):
        return np.array([tree.predict(X) for tree in self.trees])

    # Chức năng: bầu chọn đa số (Majority Voting) để ra nhãn cuối cùng
    # Bước: B3.b — Chọn nhãn có số phiếu lớn nhất trong K cây
    def predict(self, X):
        all_preds = self.predict_all_trees(X)
        final_preds = np.empty(X.shape[0], dtype=self.classes_.dtype)
        for i in range(X.shape[0]):
            vals, cnts = np.unique(all_preds[:, i], return_counts=True)
            final_preds[i] = vals[np.argmax(cnts)]
        return final_preds
