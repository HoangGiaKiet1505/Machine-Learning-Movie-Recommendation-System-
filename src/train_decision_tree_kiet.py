
from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import MinMaxScaler

# Lấy đường dẫn thư mục gốc của project
ROOT = Path(__file__).resolve().parents[1]

# Thêm thư mục gốc vào sys.path để Python tìm thấy các module trong project
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import lớp DecisionTreeModel do Kiệt xây dựng
from src.decision_tree_kiet import DecisionTreeModel

# Đường dẫn đến file dữ liệu phim
DATA_PATH = ROOT / "dataset" / "movies_tmdb_clean.csv"

# Thư mục lưu mô hình và kết quả đánh giá
OUTPUT_DIR = ROOT / "models" / "decision_tree"

# Các cột chứa thông tin mô tả phim, không sử dụng làm đặc trưng huấn luyện
META_COLS = [
    "id", "title", "original_title", "original_language", "status", "release_date"
]

# Các cột nhãn và thông tin đánh giá không được đưa vào X để tránh rò rỉ dữ liệu
LABEL_COLS = ["vote_average", "vote_count", "vote_bin", "vote_class"]

# Hai bài toán phân loại cần huấn luyện
TARGETS = ["vote_bin", "vote_class"]


# 1. CHIA TẬP DỮ LIỆU
def make_splits(n_rows: int):
    """
    Chia dữ liệu thành 3 tập:
    - Train: 70% dùng để huấn luyện mô hình.
    - Validation: 15% dùng để lựa chọn tham số.
    - Test: 15% dùng để đánh giá cuối cùng.

    Sử dụng random_state = 42 để có thể tái lập kết quả.
    """

    # Tạo thứ tự ngẫu nhiên của các dòng dữ liệu
    permutation = np.random.default_rng(42).permutation(n_rows)

    # Tính số lượng mẫu cho từng tập
    n_train = int(n_rows * 0.70)
    n_val = int(n_rows * 0.15)

    # Lấy chỉ số các dòng cho từng tập dữ liệu
    train_idx = permutation[:n_train]
    val_idx = permutation[n_train:n_train + n_val]
    test_idx = permutation[n_train + n_val:]

    return train_idx, val_idx, test_idx


# 2. CHUẨN BỊ ĐẶC TRƯNG ĐẦU VÀO
def prepare_features(df: pd.DataFrame):
    """
    Xây dựng ma trận đặc trưng X từ dữ liệu ban đầu.

    Loại bỏ các cột thông tin mô tả phim và các cột nhãn mục tiêu.
    Chỉ giữ lại các đặc trưng dạng số để huấn luyện mô hình.
    """

    # Kiểm tra dữ liệu có đầy đủ hai cột nhãn cần dự đoán không
    missing = [c for c in TARGETS if c not in df.columns]

    if missing:
        raise ValueError(
            f"Dataset is missing target column(s): {missing}. "
            "Please use the agreed movies_tmdb_clean.csv."
        )

    # Kết hợp các cột cần loại bỏ
    excluded = set(META_COLS + LABEL_COLS)

    # Lấy danh sách các cột còn lại làm đặc trưng đầu vào
    feature_cols = [c for c in df.columns if c not in excluded]

    if not feature_cols:
        raise ValueError("No feature columns remain after excluding metadata/labels.")

    # Tạo tập đặc trưng X
    X = df[feature_cols].copy()

    # Kiểm tra các cột có đúng kiểu dữ liệu số hay không
    non_numeric = X.select_dtypes(exclude=[np.number, "bool"]).columns.tolist()

    if non_numeric:
        raise TypeError(
            "Non-numeric feature columns found: "
            f"{non_numeric[:10]}. Please confirm the shared preprocessing."
        )

    # Thay các giá trị vô cực bằng NaN để xử lý ở bước tiền xử lý
    X = X.replace([np.inf, -np.inf], np.nan)

    # Chuyển toàn bộ đặc trưng sang kiểu số thực
    return X.astype(float), feature_cols


# 3. TIỀN XỬ LÝ DỮ LIỆU HUẤN LUYỆN
def fit_preprocessor(X_train: pd.DataFrame):
    """
    Tiền xử lý dữ liệu huấn luyện gồm:
    - Xác định cột nhị phân và cột liên tục.
    - Điền giá trị thiếu bằng trung vị.
    - Chuẩn hóa cột liên tục bằng Min-Max Scaling.

    Chỉ học tham số tiền xử lý từ tập Train để tránh rò rỉ dữ liệu.
    """

    # Xác định các cột chỉ chứa giá trị 0 và 1
    # Đây thường là các cột được tạo bằng One-Hot Encoding
    binary_cols = [
        c for c in X_train.columns
        if set(pd.Series(X_train[c].dropna().unique()).tolist()).issubset({0.0, 1.0})
    ]

    # Các cột còn lại được xem là đặc trưng liên tục
    continuous_cols = [c for c in X_train.columns if c not in binary_cols]

    # Khởi tạo phương pháp điền giá trị thiếu bằng trung vị
    imputer = SimpleImputer(strategy="median")

    # Tính trung vị trên tập Train và sử dụng để điền giá trị thiếu
    train_imputed = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )

    # Khởi tạo bộ chuẩn hóa Min-Max
    scaler = MinMaxScaler()

    # Chỉ chuẩn hóa các cột liên tục, giữ nguyên cột nhị phân 0/1
    if continuous_cols:
        train_imputed.loc[:, continuous_cols] = scaler.fit_transform(
            train_imputed[continuous_cols]
        )

    # Lưu lại các thông tin tiền xử lý để áp dụng cho Validation và Test
    state = {
        "imputer": imputer,
        "scaler": scaler,
        "binary_cols": binary_cols,
        "continuous_cols": continuous_cols,
        "feature_cols": list(X_train.columns),
    }

    return train_imputed, state


# 4. ÁP DỤNG TIỀN XỬ LÝ CHO DỮ LIỆU MỚI
def transform_features(X: pd.DataFrame, state: dict):
    """
    Áp dụng các bước tiền xử lý đã học từ tập Train
    lên dữ liệu Validation hoặc Test.

    Không gọi fit lại để tránh rò rỉ dữ liệu.
    """

    # Đảm bảo dữ liệu có đúng thứ tự các cột đã dùng khi huấn luyện
    X = X.reindex(columns=state["feature_cols"])

    # Thay các giá trị vô cực bằng NaN
    X = X.replace([np.inf, -np.inf], np.nan)

    # Điền giá trị thiếu bằng trung vị đã tính từ tập Train
    transformed = pd.DataFrame(
        state["imputer"].transform(X),
        columns=state["feature_cols"],
        index=X.index,
    )

    # Lấy danh sách các cột liên tục
    continuous_cols = state["continuous_cols"]

    # Chuẩn hóa bằng bộ Min-Max đã được fit trên tập Train
    if continuous_cols:
        transformed.loc[:, continuous_cols] = state["scaler"].transform(
            transformed[continuous_cols]
        )

    return transformed


# 5. ĐÁNH GIÁ MÔ HÌNH
def evaluate(y_true, y_pred):
    """
    Tính các chỉ số đánh giá kết quả dự đoán.

    y_true: Nhãn thực tế.
    y_pred: Nhãn mà mô hình dự đoán.
    """

    return {
        # Tỷ lệ dự đoán đúng trên tổng số mẫu
        "accuracy": float(accuracy_score(y_true, y_pred)),

        # Precision Macro: Trung bình Precision của các lớp
        "precision_macro": float(precision_score(
            y_true, y_pred, average="macro", zero_division=0
        )),

        # Recall Macro: Trung bình Recall của các lớp
        "recall_macro": float(recall_score(
            y_true, y_pred, average="macro", zero_division=0
        )),

        # F1 Macro: Trung bình F1-score của các lớp
        "f1_macro": float(f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )),

        # Ma trận nhầm lẫn giữa nhãn thực tế và nhãn dự đoán
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),

        # Báo cáo chi tiết Precision, Recall và F1-score của từng lớp
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }


# 6. TÌM BỘ THAM SỐ TỐT NHẤT
def tune_on_validation(X_train, y_train, X_val, y_val):
    """
    Thử nghiệm nhiều bộ tham số Decision Tree.

    Sử dụng tập Train để huấn luyện và tập Validation
    để lựa chọn bộ tham số có Macro-F1 cao nhất.

    Không sử dụng tập Test trong quá trình lựa chọn tham số.
    """

    candidates = []

    # Thử hai tiêu chí chia nhánh: Gini và Entropy
    for criterion in ("gini", "entropy"):

        # Thử các độ sâu khác nhau của cây
        for max_depth in (5, 8, 12, None):

            # Thử số lượng mẫu tối thiểu tại nút lá
            for min_samples_leaf in (2, 5, 10):

                # Khởi tạo mô hình với bộ tham số đang thử nghiệm
                model = DecisionTreeModel(
                    criterion=criterion,
                    max_depth=max_depth,
                    min_samples_split=10,
                    min_samples_leaf=min_samples_leaf,
                    random_state=42,
                )

                # Huấn luyện mô hình bằng tập Train
                model.fit(X_train, y_train)

                # Dự đoán trên tập Validation
                pred = model.predict(X_val)

                # Tính Macro-F1 để đánh giá bộ tham số
                score = f1_score(y_val, pred, average="macro", zero_division=0)

                # Lưu mô hình và thông tin bộ tham số
                candidates.append({
                    "model": model,
                    "criterion": criterion,
                    "max_depth": max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "validation_f1_macro": float(score),
                })

    # Sắp xếp các bộ tham số theo:
    # 1. Macro-F1 Validation cao nhất.
    # 2. Nếu bằng nhau, ưu tiên cây có độ sâu nhỏ hơn.
    # 3. Nếu tiếp tục bằng nhau, ưu tiên min_samples_leaf lớn hơn.
    candidates.sort(
        key=lambda item: (
            item["validation_f1_macro"],
            -(item["max_depth"] if item["max_depth"] is not None else 10**6),
            item["min_samples_leaf"],
        ),
        reverse=True,
    )

    # Trả về mô hình tốt nhất và danh sách kết quả thử nghiệm
    return candidates[0], [
        {k: v for k, v in item.items() if k != "model"}
        for item in candidates
    ]


# 7. HUẤN LUYỆN VÀ ĐÁNH GIÁ TỪNG NHÃN
def train_target(df, X, feature_cols, target, split_indices):
    """
    Huấn luyện và đánh giá Decision Tree cho một nhãn mục tiêu.

    target có thể là:
    - vote_bin: Phân loại thành 2 lớp.
    - vote_class: Phân loại thành 3 lớp.
    """

    # Nhận chỉ số dòng thuộc Train, Validation và Test
    train_idx, val_idx, test_idx = split_indices

    # Lấy cột nhãn cần dự đoán
    y = df[target]

    # Kiểm tra nhãn có bị thiếu hay không
    valid = y.notna()

    if not valid.all():
        raise ValueError(
            f"{target} contains missing labels. Shared CSV is expected to have "
            "complete vote_bin and vote_class labels."
        )

    # Chuyển nhãn về kiểu số nguyên
    y = y.astype(int)

    # Chia đặc trưng thành ba tập
    X_train_raw, X_val_raw, X_test_raw = (
        X.iloc[train_idx], X.iloc[val_idx], X.iloc[test_idx]
    )

    # Chia nhãn tương ứng với ba tập
    y_train, y_val, y_test = (
        y.iloc[train_idx], y.iloc[val_idx], y.iloc[test_idx]
    )

    # Tiền xử lý tập Train và lưu trạng thái tiền xử lý
    X_train, prep_state = fit_preprocessor(X_train_raw)

    # Áp dụng trạng thái tiền xử lý của Train lên Validation
    X_val = transform_features(X_val_raw, prep_state)

    # Áp dụng trạng thái tiền xử lý của Train lên Test
    X_test = transform_features(X_test_raw, prep_state)

    # Tìm bộ tham số tốt nhất dựa trên Validation Macro-F1
    best, tuning_results = tune_on_validation(
        X_train, y_train, X_val, y_val
    )

    # Lấy mô hình có kết quả Validation tốt nhất
    best_model = best["model"]

    # Sau khi chọn xong tham số mới đánh giá trên tập Test
    test_predictions = best_model.predict(X_test)

    # Tính các chỉ số đánh giá trên tập Test
    test_metrics = evaluate(y_test, test_predictions)

    # Tạo thư mục lưu mô hình nếu thư mục chưa tồn tại
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Đóng gói mô hình và thông tin tiền xử lý để lưu lại
    artifact = {
        "model": best_model,
        "preprocessor": prep_state,
        "feature_cols": feature_cols,
        "target": target,
        "classes": best_model.classes.tolist(),

        # Lưu lại bộ tham số tốt nhất đã tìm được
        "best_params": {
            "criterion": best["criterion"],
            "max_depth": best["max_depth"],
            "min_samples_split": 10,
            "min_samples_leaf": best["min_samples_leaf"],
            "random_state": 42,
        },
    }

    # Đặt tên file mô hình theo nhãn mục tiêu
    model_path = OUTPUT_DIR / f"decision_tree_{target}.joblib"

    # Lưu mô hình bằng thư viện Joblib
    joblib.dump(artifact, model_path)

    # Tổng hợp thông tin huấn luyện và đánh giá
    report = {
        "target": target,
        "rows": {
            "total": int(len(df)),
            "train": int(len(train_idx)),
            "validation": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "feature_count": len(feature_cols),
        "best_validation_params": artifact["best_params"],
        "validation_macro_f1": best["validation_f1_macro"],
        "test_metrics": test_metrics,
        "tuning_results": tuning_results,
        "model_file": str(model_path.relative_to(ROOT)),
    }

    # Lưu báo cáo đánh giá dưới dạng file JSON
    report_path = OUTPUT_DIR / f"evaluation_{target}.json"

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Hiển thị kết quả huấn luyện trên Terminal
    print(f"\n===== Decision Tree: {target} =====")
    print("Best parameters:", artifact["best_params"])
    print("Validation macro-F1:", round(best["validation_f1_macro"], 4))

    print("Test metrics:")
    print(json.dumps({
        k: v for k, v in test_metrics.items()
        if k != "classification_report"
    }, ensure_ascii=False, indent=2))

    # Thông báo vị trí lưu mô hình và báo cáo
    print("Saved model:", model_path)
    print("Saved report:", report_path)


# 8. HÀM CHẠY CHÍNH
def main():
    """
    Quy trình chính:
    1. Kiểm tra và đọc dữ liệu.
    2. Chuẩn bị đặc trưng.
    3. Chia dữ liệu.
    4. Huấn luyện hai mô hình vote_bin và vote_class.
    """

    # Kiểm tra file dữ liệu có tồn tại không
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place the group's agreed file at dataset/movies_tmdb_clean.csv."
        )

    # Đọc dữ liệu phim từ file CSV
    df = pd.read_csv(DATA_PATH)

    # In ra số dòng và số cột của dữ liệu
    print(f"Loaded dataset: {df.shape[0]} rows x {df.shape[1]} columns")

    # Tạo ma trận đặc trưng X và lấy danh sách tên cột
    X, feature_cols = prepare_features(df)

    # Chia dữ liệu thành Train, Validation và Test
    split_indices = make_splits(len(df))

    # Hiển thị số lượng mẫu trong từng tập
    print(
        "Split sizes:",
        len(split_indices[0]), len(split_indices[1]), len(split_indices[2])
    )

    # Lần lượt huấn luyện hai bài toán phân loại
    for target in TARGETS:
        train_target(df, X, feature_cols, target, split_indices)


# Chỉ thực thi hàm main khi chạy trực tiếp file này
# Không tự động chạy khi file được import từ module khác
if __name__ == "__main__":
    main()
