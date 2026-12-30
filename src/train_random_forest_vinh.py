
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from random_forest_vinh import RandomForestManual


# =========================================================
# 1. PATHS AND CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "movies_tmdb_clean.csv"
MODEL_DIR = ROOT / "models" / "random_forest"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

META_COLS = [
    "id",
    "title",
    "original_title",
    "original_language",
    "status",
    "release_date",
]

LABEL_COLS = [
    "vote_average",
    "vote_count",
    "vote_bin",
    "vote_class",
]


# =========================================================
# 2. LOAD DATA
# =========================================================

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy dataset: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    required_cols = META_COLS + LABEL_COLS
    missing = [col for col in required_cols if col not in df.columns]

    if missing:
        raise ValueError(f"Dataset thiếu các cột: {missing}")

    feature_cols = [
        col for col in df.columns
        if col not in META_COLS + LABEL_COLS
    ]

    X_df = df[feature_cols].copy()

    # Đảm bảo dữ liệu đầu vào là số
    X_df = X_df.replace([np.inf, -np.inf], np.nan)

    if X_df.isna().sum().sum() > 0:
        nan_cols = X_df.columns[X_df.isna().any()].tolist()
        raise ValueError(
            f"Đặc trưng có NaN, cần kiểm tra trước khi train: {nan_cols}"
        )

    X = X_df.to_numpy(dtype=float)

    y_bin = df["vote_bin"].to_numpy(dtype=int)
    y_multi = df["vote_class"].to_numpy(dtype=int)

    print("Dataset:", df.shape)
    print("Số đặc trưng:", len(feature_cols))
    print("X shape:", X.shape)
    print("NaN trong X:", np.isnan(X).sum())

    return df, X, y_bin, y_multi, feature_cols


# =========================================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# =========================================================

def split_data(X, y_bin, y_multi):
    n_total = len(X)

    rng = np.random.default_rng(RANDOM_STATE)
    perm = rng.permutation(n_total)

    n_train = int(0.70 * n_total)
    n_val = int(0.15 * n_total)

    idx_train = perm[:n_train]
    idx_val = perm[n_train:n_train + n_val]
    idx_test = perm[n_train + n_val:]

    return {
        "X_train": X[idx_train],
        "X_val": X[idx_val],
        "X_test": X[idx_test],

        "y_train_bin": y_bin[idx_train],
        "y_val_bin": y_bin[idx_val],
        "y_test_bin": y_bin[idx_test],

        "y_train_multi": y_multi[idx_train],
        "y_val_multi": y_multi[idx_val],
        "y_test_multi": y_multi[idx_test],
    }


# =========================================================
# 4. EVALUATION
# =========================================================

def evaluate_model(y_true, y_pred):
    labels = np.unique(np.concatenate([y_true, y_pred]))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=labels
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0
        ),
    }


# =========================================================
# 5. SAVE MODEL ARTIFACT
# =========================================================

def save_artifact(filename, model, feature_cols, target, best_params):
    artifact = {
        "model": model,
        "feature_cols": feature_cols,
        "target": target,
        "classes": model.classes_,
        "best_params": best_params,
        "preprocessor": {
            "type": "none",
            "description": (
                "Random Forest sử dụng đặc trưng dữ liệu thô "
                "giống notebook gốc của Vĩ."
            ),
        },
    }

    path = MODEL_DIR / filename
    joblib.dump(artifact, path)

    print("Đã lưu model:", path)


# =========================================================
# 6. TRAIN BINARY RANDOM FOREST
# =========================================================

def train_binary(data, feature_cols):
    X_train = data["X_train"]
    X_val = data["X_val"]
    X_test = data["X_test"]

    y_train = data["y_train_bin"]
    y_val = data["y_val_bin"]
    y_test = data["y_test_bin"]

    d = X_train.shape[1]
    m_default = max(1, int(np.sqrt(d)))

    tune_configs = [
        ("per_tree", "mixed", 3, m_default, 8),
        ("per_tree", "mixed", 15, m_default, 8),
        ("per_node", "entropy", 15, m_default, 8),
        ("per_node", "gini", 15, m_default, 8),
        ("per_node", "gini", 25, m_default, 8),
        ("per_node", "gini", 25, m_default, 12),
    ]

    results = []
    best_model = None
    best_params = None
    best_val_acc = -1

    print("\n========== RANDOM FOREST: VOTE BIN ==========")

    for index, config in enumerate(tune_configs, start=1):
        feature_mode, criterion, n_trees, m_features, max_depth = config

        params = {
            "feature_mode": feature_mode,
            "criterion": criterion,
            "n_trees": n_trees,
            "m_features": m_features,
            "max_depth": max_depth,
            "min_samples_split": 10,
            "seed": RANDOM_STATE,
        }

        print(f"\nTraining configuration {index}/{len(tune_configs)}")
        print(params)

        model = RandomForestManual(
            n_trees=n_trees,
            m_features=m_features,
            criterion=criterion,
            feature_mode=feature_mode,
            max_depth=max_depth,
            min_samples_split=10,
            seed=RANDOM_STATE,
        )

        model.fit(X_train, y_train)

        val_pred = model.predict(X_val)
        val_acc = accuracy_score(y_val, val_pred)

        test_pred = model.predict(X_test)
        test_metrics = evaluate_model(y_test, test_pred)

        results.append({
            "params": params,
            "validation_accuracy": float(val_acc),
            "test_metrics": test_metrics,
        })

        print(f"Validation Accuracy: {val_acc:.4f}")
        print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Test F1 Macro: {test_metrics['f1_macro']:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model = model
            best_params = params

    print("\nBest binary configuration:")
    print(best_params)
    print(f"Best Validation Accuracy: {best_val_acc:.4f}")

    best_test_pred = best_model.predict(X_test)
    best_metrics = evaluate_model(y_test, best_test_pred)

    save_artifact(
        "random_forest_vote_bin.joblib",
        best_model,
        feature_cols,
        "vote_bin",
        best_params,
    )

    evaluation = {
        "target": "vote_bin",
        "best_params": best_params,
        "validation_accuracy": float(best_val_acc),
        "test_metrics": best_metrics,
        "tuning_results": results,
        "split": {
            "train": len(X_train),
            "validation": len(X_val),
            "test": len(X_test),
        },
    }

    save_evaluation("evaluation_vote_bin.json", evaluation)

    return best_model


# =========================================================
# 7. TRAIN MULTICLASS RANDOM FOREST
# =========================================================

def train_multiclass(data, feature_cols):
    X_train = data["X_train"]
    X_test = data["X_test"]

    y_train = data["y_train_multi"]
    y_test = data["y_test_multi"]

    m_default = max(1, int(np.sqrt(X_train.shape[1])))

    params = {
        "n_trees": 25,
        "m_features": m_default,
        "criterion": "gini",
        "feature_mode": "per_node",
        "max_depth": 8,
        "min_samples_split": 10,
        "seed": RANDOM_STATE,
    }

    print("\n========== RANDOM FOREST: VOTE CLASS ==========")
    print(params)

    model = RandomForestManual(**params)
    model.fit(X_train, y_train)

    test_pred = model.predict(X_test)
    metrics = evaluate_model(y_test, test_pred)

    print("Test Accuracy:", metrics["accuracy"])
    print("Test F1 Macro:", metrics["f1_macro"])

    save_artifact(
        "random_forest_vote_class.joblib",
        model,
        feature_cols,
        "vote_class",
        params,
    )

    evaluation = {
        "target": "vote_class",
        "best_params": params,
        "test_metrics": metrics,
        "split": {
            "train": len(X_train),
            "test": len(X_test),
        },
    }

    save_evaluation("evaluation_vote_class.json", evaluation)

    return model


# =========================================================
# 8. SAVE EVALUATION JSON
# =========================================================

def save_evaluation(filename, result):
    path = MODEL_DIR / filename

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("Đã lưu evaluation:", path)


# =========================================================
# 9. VERIFY SAVED MODELS
# =========================================================

def verify_model(filename, X_sample):
    path = MODEL_DIR / filename
    artifact = joblib.load(path)

    model = artifact["model"]
    prediction = model.predict(X_sample)

    assert len(prediction) == len(X_sample)
    assert len(artifact["feature_cols"]) == X_sample.shape[1]

    print(f"\nVERIFY: {filename}")
    print("Target:", artifact["target"])
    print("Classes:", artifact["classes"])
    print("Prediction:", prediction[:5])
    print("Model load and predict: OK")


# =========================================================
# 10. MAIN
# =========================================================

def main():
    df, X, y_bin, y_multi, feature_cols = load_data()

    data = split_data(X, y_bin, y_multi)

    print("\nSplit sizes:")
    print("Train:", len(data["X_train"]))
    print("Validation:", len(data["X_val"]))
    print("Test:", len(data["X_test"]))

    binary_model = train_binary(data, feature_cols)
    multiclass_model = train_multiclass(data, feature_cols)

    verify_model(
        "random_forest_vote_bin.joblib",
        data["X_test"][:5],
    )

    verify_model(
        "random_forest_vote_class.joblib",
        data["X_test"][:5],
    )

    print("\n========== RANDOM FOREST TRAINING COMPLETED ==========")


if __name__ == "__main__":
    main()
