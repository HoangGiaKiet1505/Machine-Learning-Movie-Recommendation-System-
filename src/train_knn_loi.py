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
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.knn_loi import KNNModel, compute_distances

DATA_PATH = ROOT / "dataset" / "movies_tmdb_clean.csv"
OUTPUT_DIR = ROOT / "models" / "knn"

META_COLS = [
    "id", "title", "original_title", "original_language", "status", "release_date"
]
LABEL_COLS = ["vote_average", "vote_count", "vote_bin", "vote_class"]
TARGETS = ["vote_bin", "vote_class"]

K_CANDIDATES = (3, 5, 7, 9, 11, 15, 21, 25, 31, 41)
METRICS = ("euclidean", "manhattan", "cosine")
WEIGHT_MODES = ("uniform", "distance")


# 1. CHIA TẬP DỮ LIỆU ĐỒNG BỘ (70% TRAIN / 15% VAL / 15% TEST, SEED = 42)
def make_splits(n_rows: int):
    permutation = np.random.default_rng(42).permutation(n_rows)
    n_train = int(n_rows * 0.70)
    n_val = int(n_rows * 0.15)
    return (
        permutation[:n_train],
        permutation[n_train : n_train + n_val],
        permutation[n_train + n_val :],
    )


# 2. TÁCH MA TRẬN ĐẶC TRƯNG X (CHỐNG RÒ RỈ NHÃN)
def prepare_features(df: pd.DataFrame):
    excluded = set(META_COLS + LABEL_COLS)
    feature_cols = [c for c in df.columns if c not in excluded]
    X = df[feature_cols].copy().replace([np.inf, -np.inf], np.nan).astype(float)
    return X, feature_cols


# 3. TIỀN XỬ LÝ (CHỈ FIT TRÊN TẬP TRAIN)
def fit_preprocessor(X_train: pd.DataFrame):
    binary_cols = [
        c for c in X_train.columns
        if set(pd.Series(X_train[c].dropna().unique()).tolist()).issubset({0.0, 1.0})
    ]
    continuous_cols = [c for c in X_train.columns if c not in binary_cols]

    imputer = SimpleImputer(strategy="median")
    train_imputed = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )

    scaler = MinMaxScaler()
    if continuous_cols:
        train_imputed.loc[:, continuous_cols] = scaler.fit_transform(
            train_imputed[continuous_cols]
        )

    state = {
        "imputer": imputer,
        "scaler": scaler,
        "binary_cols": binary_cols,
        "continuous_cols": continuous_cols,
        "feature_cols": list(X_train.columns),
    }
    return train_imputed, state


def transform_features(X: pd.DataFrame, state: dict):
    X_aligned = X.reindex(columns=state["feature_cols"]).replace([np.inf, -np.inf], np.nan)
    transformed = pd.DataFrame(
        state["imputer"].transform(X_aligned),
        columns=state["feature_cols"],
        index=X_aligned.index,
    )
    continuous_cols = state["continuous_cols"]
    if continuous_cols:
        transformed.loc[:, continuous_cols] = state["scaler"].transform(
            transformed[continuous_cols]
        )
    return transformed


# 4. ĐÁNH GIÁ CÁC CHỈ SỐ PHÂN LOẠI
def evaluate(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }


# 5. DÒ SIÊU THAM SỐ TRÊN TẬP VALIDATION
def tune_on_validation(X_train, y_train, X_val, y_val):
    X_tr = np.asarray(X_train, dtype=np.float64)
    X_va = np.asarray(X_val, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=int)
    y_va = np.asarray(y_val, dtype=int)
    classes = np.unique(y_tr)
    max_k = max(K_CANDIDATES)

    candidates = []
    for metric in METRICS:
        dist_mat = compute_distances(X_va, X_tr, metric=metric)
        order = np.argsort(dist_mat, axis=1, kind="stable")[:, :max_k]
        sorted_dist = np.take_along_axis(dist_mat, order, axis=1)

        for weights in WEIGHT_MODES:
            for k in K_CANDIDATES:
                d_k = sorted_dist[:, :k]
                y_k = y_tr[order[:, :k]]
                if weights == "uniform":
                    w = np.ones_like(d_k)
                else:
                    zero_mask = d_k <= 1e-12
                    has_zero = np.any(zero_mask, axis=1)
                    w = np.empty_like(d_k)
                    if np.any(has_zero):
                        w[has_zero] = zero_mask[has_zero].astype(np.float64)
                    if np.any(~has_zero):
                        w[~has_zero] = 1.0 / d_k[~has_zero]

                scores = np.stack([np.sum(w * (y_k == c), axis=1) for c in classes], axis=1)
                val_pred = classes[np.argmax(scores, axis=1)]

                candidates.append({
                    "n_neighbors": k,
                    "metric": metric,
                    "weights": weights,
                    "validation_f1_macro": float(f1_score(y_va, val_pred, average="macro", zero_division=0)),
                    "validation_accuracy": float(accuracy_score(y_va, val_pred)),
                })

    candidates.sort(
        key=lambda item: (
            item["validation_f1_macro"],
            item["validation_accuracy"],
            item["n_neighbors"],
        ),
        reverse=True,
    )

    best_cfg = candidates[0]
    best_model = KNNModel(
        n_neighbors=best_cfg["n_neighbors"],
        metric=best_cfg["metric"],
        weights=best_cfg["weights"],
    ).fit(X_tr, y_tr)

    return {"model": best_model, **best_cfg}, candidates


# 6. HUẤN LUYỆN, ĐỐI CHIẾU SKLEARN & LƯU ARTIFACT CHO TỪNG BÀI TOÁN
def train_target(df, X, feature_cols, target, split_indices):
    train_idx, val_idx, test_idx = split_indices
    y = df[target].astype(int)

    X_train_raw, X_val_raw, X_test_raw = X.iloc[train_idx], X.iloc[val_idx], X.iloc[test_idx]
    y_train, y_val, y_test = y.iloc[train_idx], y.iloc[val_idx], y.iloc[test_idx]

    X_train, prep_state = fit_preprocessor(X_train_raw)
    X_val = transform_features(X_val_raw, prep_state)
    X_test = transform_features(X_test_raw, prep_state)

    best, tuning_results = tune_on_validation(X_train, y_train, X_val, y_val)
    best_model = best["model"]

    test_predictions = best_model.predict(X_test)
    test_metrics = evaluate(y_test, test_predictions)

    # Đối chiếu trực tiếp với KNeighborsClassifier của scikit-learn
    sk_knn = KNeighborsClassifier(
        n_neighbors=best["n_neighbors"],
        metric=best["metric"],
        weights=best["weights"],
        algorithm="brute",
    ).fit(X_train, y_train)
    sk_pred = sk_knn.predict(X_test)
    sklearn_agreement = float(np.mean(sk_pred == test_predictions))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    best_params = {
        "n_neighbors": best["n_neighbors"],
        "metric": best["metric"],
        "weights": best["weights"],
    }
    artifact = {
        "model": best_model,
        "preprocessor": prep_state,
        "feature_cols": feature_cols,
        "target": target,
        "classes": best_model.classes.tolist(),
        "best_params": best_params,
    }

    model_path = OUTPUT_DIR / f"knn_{target}.joblib"
    joblib.dump(artifact, model_path, compress=3)

    report = {
        "target": target,
        "rows": {
            "total": int(len(df)),
            "train": int(len(train_idx)),
            "validation": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "feature_count": len(feature_cols),
        "best_validation_params": best_params,
        "validation_macro_f1": best["validation_f1_macro"],
        "validation_accuracy": best["validation_accuracy"],
        "test_metrics": test_metrics,
        "sklearn_agreement": sklearn_agreement,
        "tuning_results": tuning_results,
        "model_file": str(model_path.relative_to(ROOT)),
    }

    report_path = OUTPUT_DIR / f"evaluation_{target}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n===== KNN: {target} =====")
    print("Best parameters:", best_params)
    print("Validation macro-F1:", round(best["validation_f1_macro"], 4))
    print("Test accuracy:", round(test_metrics["accuracy"], 4), "| Test macro-F1:", round(test_metrics["f1_macro"], 4))
    print(f"Sklearn agreement: {sklearn_agreement:.2%}")
    print("Saved model:", model_path)
    print("Saved report:", report_path)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu tại: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset: {df.shape[0]} rows x {df.shape[1]} columns")

    X, feature_cols = prepare_features(df)
    split_indices = make_splits(len(df))
    print("Split sizes:", len(split_indices[0]), len(split_indices[1]), len(split_indices[2]))

    for target in TARGETS:
        train_target(df, X, feature_cols, target, split_indices)


if __name__ == "__main__":
    main()
