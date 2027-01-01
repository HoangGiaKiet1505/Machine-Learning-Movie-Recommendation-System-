
from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decision_tree_kiet import DecisionTreeModel

DATA_PATH = ROOT / "dataset" / "movies_tmdb_clean.csv"
OUTPUT_DIR = ROOT / "models" / "decision_tree"

META_COLS = [
    "id", "title", "original_title",
    "original_language", "status", "release_date"
]

LABEL_COLS = [
    "vote_average", "vote_count", "vote_bin", "vote_class"
]

TARGETS = ["vote_bin", "vote_class"]


# Chia dữ liệu thành Train, Validation và Test
def make_splits(n_rows):
    permutation = np.random.default_rng(42).permutation(n_rows)

    n_train = int(n_rows * 0.70)
    n_val = int(n_rows * 0.15)

    train_idx = permutation[:n_train]
    val_idx = permutation[n_train:n_train + n_val]
    test_idx = permutation[n_train + n_val:]

    return train_idx, val_idx, test_idx


# Chuẩn bị dữ liệu đầu vào
def prepare_features(df):
    missing = [c for c in TARGETS if c not in df.columns]

    if missing:
        raise ValueError(f"Dataset thiếu cột nhãn: {missing}")

    excluded = set(META_COLS + LABEL_COLS)

    feature_cols = [
        c for c in df.columns
        if c not in excluded
    ]

    if not feature_cols:
        raise ValueError("Không tìm thấy đặc trưng đầu vào.")

    X = df[feature_cols].copy()

    non_numeric = X.select_dtypes(
        exclude=[np.number, "bool"]
    ).columns.tolist()

    if non_numeric:
        raise TypeError(
            f"Có cột không phải dữ liệu số: {non_numeric[:10]}"
        )

    X = X.replace([np.inf, -np.inf], np.nan)

    return X.astype(float), feature_cols


# Tiền xử lý dữ liệu Train
def fit_preprocessor(X_train):
    binary_cols = []

    for col in X_train.columns:
        values = set(X_train[col].dropna().unique())

        if values.issubset({0.0, 1.0}):
            binary_cols.append(col)

    continuous_cols = [
        col for col in X_train.columns
        if col not in binary_cols
    ]

    medians = pd.Series(
        X_train.median().fillna(0.0).to_numpy(dtype=float),
        index=pd.Index([str(c) for c in X_train.columns], dtype=object),
    )
    train_imputed = X_train.fillna(medians)

    min_values = pd.Series(
        train_imputed[continuous_cols].min().to_numpy(dtype=float),
        index=pd.Index([str(c) for c in continuous_cols], dtype=object),
    )
    max_values = pd.Series(
        train_imputed[continuous_cols].max().to_numpy(dtype=float),
        index=pd.Index([str(c) for c in continuous_cols], dtype=object),
    )

    ranges = (max_values - min_values).replace(0, 1.0)

    if continuous_cols:
        train_imputed.loc[:, continuous_cols] = (
            train_imputed[continuous_cols] - min_values
        ) / ranges

    state = {
        "medians": medians,
        "min_values": min_values,
        "ranges": ranges,
        "binary_cols": [str(c) for c in binary_cols],
        "continuous_cols": [str(c) for c in continuous_cols],
        "feature_cols": [str(c) for c in X_train.columns],
    }

    return train_imputed, state


# Áp dụng tiền xử lý cho dữ liệu mới
def transform_features(X, state):
    X = X.reindex(columns=state["feature_cols"])
    X = X.replace([np.inf, -np.inf], np.nan)

    transformed = X.fillna(state["medians"]).copy()

    continuous_cols = state["continuous_cols"]

    if continuous_cols:
        transformed.loc[:, continuous_cols] = (
            transformed[continuous_cols] - state["min_values"]
        ) / state["ranges"]

    return transformed


# Tính các chỉ số đánh giá mô hình
def calculate_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    classes = np.unique(
        np.concatenate([y_true, y_pred])
    )

    n_classes = len(classes)

    matrix = np.zeros(
        (n_classes, n_classes),
        dtype=int
    )

    for actual, predicted in zip(y_true, y_pred):
        actual_idx = np.where(classes == actual)[0][0]
        predicted_idx = np.where(classes == predicted)[0][0]

        matrix[actual_idx, predicted_idx] += 1

    total = len(y_true)

    accuracy = (
        np.trace(matrix) / total
        if total > 0 else 0.0
    )

    precision_list = []
    recall_list = []
    f1_list = []

    classification_report = {}

    for i, label in enumerate(classes):
        tp = matrix[i, i]
        fp = matrix[:, i].sum() - tp
        fn = matrix[i, :].sum() - tp

        precision = (
            tp / (tp + fp)
            if (tp + fp) > 0 else 0.0
        )

        recall = (
            tp / (tp + fn)
            if (tp + fn) > 0 else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )

        precision_list.append(precision)
        recall_list.append(recall)
        f1_list.append(f1)

        classification_report[str(label)] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1-score": float(f1),
            "support": int(matrix[i, :].sum()),
        }

    return {
        "accuracy": float(accuracy),
        "precision_macro": float(np.mean(precision_list)),
        "recall_macro": float(np.mean(recall_list)),
        "f1_macro": float(np.mean(f1_list)),
        "confusion_matrix": matrix.tolist(),
        "classes": classes.tolist(),
        "classification_report": classification_report,
    }


# Tìm bộ tham số tốt nhất bằng Validation
def tune_on_validation(X_train, y_train, X_val, y_val):
    candidates = []

    for criterion in ("gini", "entropy"):
        for max_depth in (5, 8, 12, None):
            for min_samples_leaf in (2, 5, 10):

                print(
                    f"Training: criterion={criterion}, "
                    f"max_depth={max_depth}, "
                    f"min_samples_leaf={min_samples_leaf}"
                )

                model = DecisionTreeModel(
                    criterion=criterion,
                    max_depth=max_depth,
                    min_samples_split=10,
                    min_samples_leaf=min_samples_leaf,
                    random_state=42,
                )

                model.fit(X_train, y_train)

                predictions = model.predict(X_val)

                metrics = calculate_metrics(y_val, predictions)

                candidates.append({
                    "model": model,
                    "criterion": criterion,
                    "max_depth": max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "validation_f1_macro": metrics["f1_macro"],
                })

                print(
                    "Validation Macro-F1:",
                    round(metrics["f1_macro"], 4)
                )

    candidates.sort(
        key=lambda item: (
            item["validation_f1_macro"],
            -(
                item["max_depth"]
                if item["max_depth"] is not None
                else 10**6
            ),
            item["min_samples_leaf"],
        ),
        reverse=True,
    )

    best = candidates[0]

    tuning_results = [
        {
            key: value
            for key, value in item.items()
            if key != "model"
        }
        for item in candidates
    ]

    return best, tuning_results


# Huấn luyện và đánh giá từng nhãn
def train_target(df, X, feature_cols, target, split_indices):
    train_idx, val_idx, test_idx = split_indices

    print(f"\n===== Decision Tree: {target} =====")

    y = df[target]

    if y.isna().any():
        raise ValueError(f"{target} chứa giá trị thiếu.")

    y = y.astype(int)

    X_train_raw = X.iloc[train_idx]
    X_val_raw = X.iloc[val_idx]
    X_test_raw = X.iloc[test_idx]

    y_train = y.iloc[train_idx].to_numpy()
    y_val = y.iloc[val_idx].to_numpy()
    y_test = y.iloc[test_idx].to_numpy()

    X_train, prep_state = fit_preprocessor(X_train_raw)

    X_val = transform_features(X_val_raw, prep_state)
    X_test = transform_features(X_test_raw, prep_state)

    X_train = X_train.to_numpy(dtype=float)
    X_val = X_val.to_numpy(dtype=float)
    X_test = X_test.to_numpy(dtype=float)

    best, tuning_results = tune_on_validation(
        X_train,
        y_train,
        X_val,
        y_val
    )

    best_model = best["model"]

    test_predictions = best_model.predict(X_test)

    test_metrics = calculate_metrics(
        y_test,
        test_predictions
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    classes = best_model.classes_.tolist()

    artifact = {
        "model": best_model,
        "preprocessor": prep_state,
        "feature_cols": feature_cols,
        "target": target,
        "classes": classes,
        "best_params": {
            "criterion": best["criterion"],
            "max_depth": best["max_depth"],
            "min_samples_split": 10,
            "min_samples_leaf": best["min_samples_leaf"],
            "random_state": 42,
        },
    }

    model_path = OUTPUT_DIR / f"decision_tree_{target}.joblib"

    joblib.dump(artifact, model_path)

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

    report_path = OUTPUT_DIR / f"evaluation_{target}.json"

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nBest parameters:", artifact["best_params"])
    print(
        "Validation Macro-F1:",
        round(best["validation_f1_macro"], 4)
    )

    print("\nTest metrics:")

    for metric in [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
    ]:
        print(f"{metric}: {test_metrics[metric]:.4f}")

    print("\nConfusion Matrix:")
    print(np.array(test_metrics["confusion_matrix"]))

    print("\nSaved model:", model_path)
    print("Saved report:", report_path)


# Chạy toàn bộ quá trình huấn luyện
def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dataset: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print(
        f"Loaded dataset: "
        f"{df.shape[0]} rows x {df.shape[1]} columns"
    )

    X, feature_cols = prepare_features(df)

    print("Feature count:", len(feature_cols))

    split_indices = make_splits(len(df))

    train_idx, val_idx, test_idx = split_indices

    print(
        f"Train = {len(train_idx)}, "
        f"Validation = {len(val_idx)}, "
        f"Test = {len(test_idx)}"
    )

    for target in TARGETS:
        train_target(
            df,
            X,
            feature_cols,
            target,
            split_indices
        )


if __name__ == "__main__":
    main()
