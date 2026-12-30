
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib


# =========================================================
# 1. PROJECT PATH
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_PATH = PROJECT_ROOT / "dataset" / "movies_tmdb_clean.csv"

MODEL_DIRS = {
    "KNN": PROJECT_ROOT / "models" / "knn",
    "Decision Tree": PROJECT_ROOT / "models" / "decision_tree",
    "Random Forest": PROJECT_ROOT / "models" / "random_forest",
}

MODEL_FILES = {
    "KNN": {
        "vote_bin": "knn_vote_bin.joblib",
        "vote_class": "knn_vote_class.joblib",
    },
    "Decision Tree": {
        "vote_bin": "decision_tree_vote_bin.joblib",
        "vote_class": "decision_tree_vote_class.joblib",
    },
    "Random Forest": {
        "vote_bin": "random_forest_vote_bin.joblib",
        "vote_class": "random_forest_vote_class.joblib",
    },
}

# Add src directory so Python can import Random Forest module
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from random_forest_vinh import RandomForestManual


# =========================================================
# 2. STREAMLIT CONFIG
# =========================================================

st.set_page_config(
    page_title="MovieMind | Cinema Edition",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# 3. CSS
# =========================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #111111;
        color: #F5F5F5;
    }

    [data-testid="stSidebar"] {
        background-color: #191919;
        border-right: 1px solid #333333;
    }

    .main-title {
        color: #F5B942;
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .sub-title {
        color: #AAAAAA;
        font-size: 15px;
        margin-bottom: 25px;
    }

    .movie-card {
        background-color: #1D1D1D;
        border: 1px solid #333333;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 12px;
    }

    .movie-name {
        color: #F5B942;
        font-size: 17px;
        font-weight: bold;
    }

    .movie-info {
        color: #BBBBBB;
        font-size: 13px;
    }

    .metric-card {
        background-color: #1D1D1D;
        padding: 20px;
        border-radius: 12px;
        border-left: 4px solid #F5B942;
    }

    h1, h2, h3 {
        color: #F5B942 !important;
    }

    div[data-baseweb="select"] {
        background-color: #292929;
    }

    .stButton button {
        background-color: #E66B27;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: bold;
    }

    .stButton button:hover {
        background-color: #F5B942;
        color: #111111;
    }

    footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 4. LOAD DATA
# =========================================================

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy dataset: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if "title" not in df.columns:
        raise ValueError("Dataset không có cột title.")

    df = df.dropna(subset=["title"]).reset_index(drop=True)

    return df


# =========================================================
# 5. LOAD MODEL
# =========================================================

@st.cache_resource
def load_artifact(algorithm, target):

    model_path = (
        MODEL_DIRS[algorithm]
        / MODEL_FILES[algorithm][target]
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy model: {model_path}"
        )

    return joblib.load(model_path)


# =========================================================
# 6. PREPROCESSING
# =========================================================

def transform_decision_tree(frame, artifact):

    state = artifact["preprocessor"]

    feature_cols = state["feature_cols"]

    X = frame.reindex(columns=feature_cols).copy()

    X = X.replace([np.inf, -np.inf], np.nan)

    medians = state["medians"]

    X = X.fillna(medians)

    continuous_cols = state["continuous_cols"]

    if continuous_cols:

        min_values = state["min_values"]

        ranges = state["ranges"].replace(0, 1)

        X.loc[:, continuous_cols] = (
            X[continuous_cols] - min_values
        ) / ranges

    return X.astype(float)


def transform_knn(frame, artifact):

    state = artifact["preprocessor"]

    feature_cols = state["feature_cols"]

    X = frame.reindex(columns=feature_cols).copy()

    X = X.replace([np.inf, -np.inf], np.nan)

    imputer = state["imputer"]

    X_imputed = imputer.transform(X)

    X = pd.DataFrame(
        X_imputed,
        columns=feature_cols,
        index=frame.index,
    )

    continuous_cols = state["continuous_cols"]

    if continuous_cols:

        scaler = state["scaler"]

        X.loc[:, continuous_cols] = scaler.transform(
            X[continuous_cols]
        )

    return X.astype(float)


def transform_random_forest(frame, artifact):

    feature_cols = artifact["feature_cols"]

    X = frame.reindex(columns=feature_cols).copy()

    X = X.replace([np.inf, -np.inf], np.nan)

    if X.isna().any().any():
        raise ValueError(
            "Random Forest nhận được dữ liệu NaN. "
            "Vui lòng kiểm tra dataset."
        )

    return X.astype(float)


def transform_data(frame, artifact, algorithm):

    if algorithm == "Decision Tree":
        return transform_decision_tree(frame, artifact)

    elif algorithm == "KNN":
        return transform_knn(frame, artifact)

    elif algorithm == "Random Forest":
        return transform_random_forest(frame, artifact)

    raise ValueError("Thuật toán không hợp lệ.")


# =========================================================
# 7. PREDICTION PROBABILITY
# =========================================================

def get_probabilities(model, X, classes, algorithm):

    classes = np.asarray(classes)

    # Random Forest Manual does not use predict_proba()
    if algorithm == "Random Forest":

        all_tree_preds = np.asarray(
            model.predict_all_trees(np.asarray(X))
        )

        probabilities = np.column_stack([
            np.mean(all_tree_preds == class_value, axis=0)
            for class_value in classes
        ])

        return probabilities

    # KNN and Decision Tree
    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(X)

        model_classes = np.asarray(
            getattr(model, "classes_", classes)
        )

        # Reorder columns to artifact classes
        if not np.array_equal(model_classes, classes):

            reordered = np.zeros(
                (len(X), len(classes)),
                dtype=float,
            )

            for i, class_value in enumerate(classes):

                matches = np.where(
                    model_classes == class_value
                )[0]

                if len(matches) > 0:
                    reordered[:, i] = probabilities[:, matches[0]]

            probabilities = reordered

        return probabilities

    predictions = model.predict(X)

    probabilities = np.zeros(
        (len(predictions), len(classes)),
        dtype=float,
    )

    for i, class_value in enumerate(classes):

        probabilities[:, i] = (
            predictions == class_value
        ).astype(float)

    return probabilities


# =========================================================
# 8. CLASS LABEL
# =========================================================

def get_class_label(value, target):

    if target == "vote_bin":

        if value == 0:
            return "Thấp"

        return "Cao"

    if value == 0:
        return "Thấp"

    elif value == 1:
        return "Trung bình"

    return "Cao"


# =========================================================
# 9. PREDICT ALL MOVIES
# =========================================================

def predict_all_movies(df, artifact, algorithm, target):

    model = artifact["model"]

    classes = np.asarray(artifact["classes"])

    feature_cols = artifact["feature_cols"]

    high_class = np.max(classes)

    results = []

    batch_size = 256

    for start in range(0, len(df), batch_size):

        end = min(start + batch_size, len(df))

        batch = df.iloc[start:end].copy()

        X = transform_data(
            batch,
            artifact,
            algorithm,
        )

        if algorithm == "Random Forest":

            X_input = np.asarray(X)

        else:

            X_input = X

        probabilities = get_probabilities(
            model,
            X_input,
            classes,
            algorithm,
        )

        high_index = np.where(
            classes == high_class
        )[0][0]

        high_probabilities = probabilities[:, high_index]

        predictions = classes[
            np.argmax(probabilities, axis=1)
        ]

        for i in range(len(batch)):

            results.append({
                "title": batch.iloc[i]["title"],
                "predicted_class": get_class_label(
                    predictions[i],
                    target,
                ),
                "high_probability": float(
                    high_probabilities[i]
                ),
            })

    result_df = pd.DataFrame(results)

    result_df = result_df.sort_values(
        by="high_probability",
        ascending=False,
    ).reset_index(drop=True)

    return result_df


# =========================================================
# 10. MAIN APPLICATION
# =========================================================

def main():

    # Header
    st.markdown(
        """
        <div class="main-title">
            🎬 MovieMind
        </div>
        <div class="sub-title">
            Khám phá thế giới điện ảnh bằng Machine Learning.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar
    st.sidebar.markdown(
        """
        <h2 style="color:#F5B942;">
            🎬 MovieMind
        </h2>
        <p style="color:#AAAAAA;">
            Cinema Edition
        </p>
        <hr>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown(
        "### Chọn thuật toán Machine Learning"
    )

    algorithm = st.sidebar.selectbox(
        "Thuật toán",
        [
            "KNN",
            "Decision Tree",
            "Random Forest",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.markdown(
        "### Chọn bài toán phân loại"
    )

    target_option = st.sidebar.selectbox(
        "Bài toán",
        [
            "2 lớp: Thấp / Cao",
            "3 lớp: Thấp / Trung bình / Cao",
        ],
        label_visibility="collapsed",
    )

    target = (
        "vote_bin"
        if target_option.startswith("2")
        else "vote_class"
    )

    st.sidebar.markdown("---")

    st.sidebar.caption(
        "MovieMind sử dụng ba thuật toán học máy "
        "để phân loại và khám phá phim."
    )

    # Load dataset
    try:

        df = load_data()

    except Exception as error:

        st.error(f"Lỗi tải dataset: {error}")
        st.stop()

    # Load selected model
    try:

        artifact = load_artifact(
            algorithm,
            target,
        )

    except Exception as error:

        st.error(f"Lỗi tải mô hình: {error}")
        st.stop()

    # Movie selection
    st.markdown("## 🔎 Khám phá phim")

    movie_titles = df["title"].astype(str).tolist()

    selected_title = st.selectbox(
        "Chọn một bộ phim",
        movie_titles,
    )

    selected_indices = df.index[
        df["title"].astype(str) == selected_title
    ].tolist()

    if not selected_indices:

        st.warning("Không tìm thấy phim.")
        st.stop()

    selected_index = selected_indices[0]

    selected_movie = df.iloc[[selected_index]].copy()

    # Predict selected movie
    try:

        X_selected = transform_data(
            selected_movie,
            artifact,
            algorithm,
        )

        if algorithm == "Random Forest":
            X_input = np.asarray(X_selected)
        else:
            X_input = X_selected

        classes = np.asarray(artifact["classes"])

        probabilities = get_probabilities(
            artifact["model"],
            X_input,
            classes,
            algorithm,
        )[0]

        predicted_class = classes[
            np.argmax(probabilities)
        ]

        high_class = np.max(classes)

        high_index = np.where(
            classes == high_class
        )[0][0]

        high_probability = probabilities[high_index]

    except Exception as error:

        st.error(f"Lỗi dự đoán: {error}")
        st.exception(error)
        st.stop()

    # Result
    st.markdown("---")

    st.markdown("## 🎯 Kết quả phân loại")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Tên phim",
            selected_title,
        )

    with col2:

        st.metric(
            "Dự đoán",
            get_class_label(
                predicted_class,
                target,
            ),
        )

    with col3:

        st.metric(
            "Xác suất lớp Cao",
            f"{high_probability * 100:.2f}%",
        )

    # Probability chart
    st.markdown("### 📊 Xác suất các lớp")

    probability_df = pd.DataFrame({
        "Lớp": [
            get_class_label(c, target)
            for c in classes
        ],
        "Xác suất (%)": probabilities * 100,
    })

    st.bar_chart(
        probability_df.set_index("Lớp")
    )

    # Recommendations
    st.markdown("---")

    st.markdown(
        "## 🍿 Top 10 phim được dự đoán có đánh giá cao"
    )

    try:

        with st.spinner(
            f"Đang phân tích dữ liệu bằng {algorithm}..."
        ):

            ranking_df = predict_all_movies(
                df,
                artifact,
                algorithm,
                target,
            )

        top_10 = ranking_df.head(10)

        for index, row in top_10.iterrows():

            st.markdown(
                f"""
                <div class="movie-card">
                    <div class="movie-name">
                        #{index + 1} - {row['title']}
                    </div>
                    <div class="movie-info">
                        Phân loại: {row['predicted_class']}
                        &nbsp; | &nbsp;
                        Xác suất lớp Cao:
                        {row['high_probability'] * 100:.2f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    except Exception as error:

        st.error(
            f"Lỗi khi tạo danh sách phim: {error}"
        )
        st.exception(error)

    st.markdown("---")

    st.caption(
        "MovieMind | Cinema Edition | Machine Learning Project"
    )


# =========================================================
# 11. RUN
# =========================================================

if __name__ == "__main__":
    main()
