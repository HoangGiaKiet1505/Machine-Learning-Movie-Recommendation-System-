
import sys
import textwrap
from pathlib import Path
from html import escape

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# 1. PROJECT PATHS & MODEL CONFIGURATION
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

for path_entry in (PROJECT_ROOT, SRC_DIR):
    path_str = str(path_entry)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

try:
    from random_forest_vinh import RandomForestManual
except ImportError:
    RandomForestManual = None


# =========================================================
# 2. STREAMLIT CONFIG & CSS
# =========================================================

st.set_page_config(
    page_title="MovieMind | Movie Recommendation",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.html(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

    .stApp {
        background:
            radial-gradient(circle at 80% 0%, rgba(112, 49, 22, .20), transparent 30%),
            #101012;
        color: #F4F0EA;
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stSidebar"] {
        background: #181719;
        border-right: 1px solid #302B2A;
    }

    .hero {
        padding: 34px 36px;
        border: 1px solid #493124;
        border-radius: 22px;
        background: linear-gradient(
            115deg,
            rgba(52,29,22,.96),
            rgba(25,24,27,.96)
        );
        margin: 8px 0 26px 0;
    }

    .hero-kicker {
        color: #E8A45C;
        letter-spacing: 3px;
        font-size: 11px;
        font-weight: 800;
    }

    .hero-title {
        font-family: 'Playfair Display', serif;
        color: #FFF8F0;
        font-size: clamp(32px, 5vw, 52px);
        font-weight: 800;
        line-height: 1.1;
        margin: 10px 0;
    }

    .hero-copy {
        color: #C9BDB5;
        font-size: 15px;
        max-width: 650px;
    }

    .movie-card {
        background: linear-gradient(160deg, #242124, #19181A);
        border: 1px solid #393235;
        border-radius: 15px;
        padding: 15px;
        min-height: 150px;
        margin-bottom: 12px;
    }

    .movie-rank {
        color: #E8A45C;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.5px;
    }

    .movie-title {
        color: #FFF7EF;
        font-size: 15px;
        font-weight: 700;
        margin: 8px 0;
    }

    .movie-meta {
        color: #AAA1A0;
        font-size: 12px;
    }

    .similarity {
        color: #E8A45C;
        font-size: 13px;
        font-weight: 700;
        margin-top: 10px;
    }

    h1, h2, h3 {
        color: #F2C18D !important;
    }

    div[data-baseweb="select"] {
        background-color: #242124;
    }

    footer {
        visibility: hidden;
    }
    </style>
    """
)


# =========================================================
# 3. LOAD DATA & MODELS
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

    return df.dropna(
        subset=["title"]
    ).reset_index(drop=True)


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
# 4. PREPROCESSING
# =========================================================

def transform_decision_tree(frame, artifact):
    state = artifact["preprocessor"]
    cols = state["feature_cols"]

    X = frame.reindex(columns=cols).copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(state["medians"])

    continuous = state["continuous_cols"]

    if continuous:
        min_values = state["min_values"]
        ranges = state["ranges"].replace(0, 1)

        X.loc[:, continuous] = (
            X[continuous] - min_values
        ) / ranges

    return X.astype(float)


def transform_knn(frame, artifact):
    state = artifact["preprocessor"]
    cols = state["feature_cols"]

    X = frame.reindex(columns=cols).copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    X_imputed = state["imputer"].transform(X)

    X = pd.DataFrame(
        X_imputed,
        columns=cols,
        index=frame.index,
    )

    continuous = state["continuous_cols"]

    if continuous:
        X.loc[:, continuous] = state["scaler"].transform(
            X[continuous]
        )

    return X.astype(float)


def transform_random_forest(frame, artifact):
    cols = artifact["feature_cols"]

    X = frame.reindex(columns=cols).copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    if X.isna().any().any():
        raise ValueError(
            "Random Forest nhận được dữ liệu NaN. "
            "Hãy kiểm tra dataset."
        )

    return X.astype(float)


def transform_data(frame, artifact, algorithm):
    if algorithm == "Decision Tree":
        return transform_decision_tree(frame, artifact)

    if algorithm == "KNN":
        return transform_knn(frame, artifact)

    if algorithm == "Random Forest":
        return transform_random_forest(frame, artifact)

    raise ValueError("Thuật toán không hợp lệ.")


def transform_for_similarity(frame, artifact, algorithm):
    X = transform_data(frame, artifact, algorithm)
    if algorithm != "Random Forest":
        return X

    # Random Forest dùng dữ liệu thô để dự đoán, nhưng Cosine Similarity
    # cần scale các cột liên tục về [0, 1] để không bị release_year lấn át.
    continuous_cols = [
        col for col in X.columns
        if not set(X[col].dropna().unique()).issubset({0.0, 1.0})
    ]
    if continuous_cols:
        min_values = X[continuous_cols].min()
        ranges = (X[continuous_cols].max() - min_values).replace(0, 1.0)
        X = X.copy()
        X.loc[:, continuous_cols] = (X[continuous_cols] - min_values) / ranges

    return X.astype(float)


# =========================================================
# 5. MODEL PREDICTION
# =========================================================

def get_probabilities(model, X, classes, algorithm):
    classes = np.asarray(classes)

    if algorithm == "Random Forest":
        all_tree_preds = np.asarray(
            model.predict_all_trees(np.asarray(X))
        )

        return np.column_stack([
            np.mean(
                all_tree_preds == class_value,
                axis=0,
            )
            for class_value in classes
        ])

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)

        model_classes = np.asarray(
            getattr(model, "classes_", classes)
        )

        if not np.array_equal(model_classes, classes):
            reordered = np.zeros(
                (len(X), len(classes)),
                dtype=float,
            )

            for i, value in enumerate(classes):
                match = np.where(
                    model_classes == value
                )[0]

                if len(match):
                    reordered[:, i] = probs[:, match[0]]

            probs = reordered

        return probs

    predictions = model.predict(X)

    return np.column_stack([
        (predictions == c).astype(float)
        for c in classes
    ])


def class_label(value, target):
    if target == "vote_bin":
        return "Cao" if value == 1 else "Thấp"

    return {
        0: "Thấp",
        1: "Trung bình",
        2: "Cao",
    }.get(int(value), str(value))


def predict_frame(frame, artifact, algorithm, target):
    X = transform_data(
        frame,
        artifact,
        algorithm,
    )

    X_input = (
        np.asarray(X)
        if algorithm == "Random Forest"
        else X
    )

    classes = np.asarray(artifact["classes"])

    probs = get_probabilities(
        artifact["model"],
        X_input,
        classes,
        algorithm,
    )

    predicted = classes[
        np.argmax(probs, axis=1)
    ]

    high_class = np.max(classes)

    high_idx = int(
        np.where(classes == high_class)[0][0]
    )

    return (
        predicted,
        probs,
        probs[:, high_idx],
    )


# =========================================================
# 6. CONTENT-BASED RECOMMENDATION
# =========================================================

def recommend_similar_movies(
    df,
    selected_index,
    artifact,
    algorithm,
    target,
    count=12,
):
    transformed = transform_for_similarity(
        df,
        artifact,
        algorithm,
    )

    matrix = transformed.to_numpy(
        dtype=np.float32
    )

    selected_vector = matrix[
        selected_index:selected_index + 1
    ]

    similarities = cosine_similarity(
        selected_vector,
        matrix,
    )[0]

    similarities[selected_index] = -1

    candidate_indices = np.argsort(
        similarities
    )[::-1][:count]

    recommendations = df.iloc[
        candidate_indices
    ].copy()

    recommendations["similarity"] = (
        similarities[candidate_indices]
    )

    predicted, _, high_probability = predict_frame(
        recommendations,
        artifact,
        algorithm,
        target,
    )

    recommendations["model_prediction"] = [
        class_label(value, target)
        for value in predicted
    ]

    recommendations["high_probability"] = (
        high_probability
    )

    return recommendations.reset_index(drop=True)


# =========================================================
# 7. DISPLAY HELPERS
# =========================================================

def movie_details(row):
    parts = []

    if pd.notna(row.get("release_date")):
        parts.append(
            str(row.get("release_date"))[:4]
        )

    if pd.notna(row.get("runtime")):
        try:
            parts.append(
                f"{int(float(row.get('runtime')))} phút"
            )
        except (TypeError, ValueError):
            pass

    if pd.notna(row.get("original_language")):
        parts.append(
            str(row.get("original_language")).upper()
        )

    return (
        " • ".join(parts)
        if parts
        else "Thông tin chi tiết chưa có"
    )


def render_movie_cards(recommendations):
    columns = st.columns(4)

    for i, (_, movie) in enumerate(
        recommendations.iterrows()
    ):
        with columns[i % 4]:
            title = escape(str(movie["title"]))
            details = escape(movie_details(movie))

            similarity = (
                float(movie["similarity"]) * 100
            )

            prediction = escape(
                str(movie["model_prediction"])
            )

            card_html = f"""
            <div class="movie-card">
                <div class="movie-rank">
                    RECOMMENDATION #{i + 1}
                </div>

                <div class="movie-title">
                    {title}
                </div>

                <div class="movie-meta">
                    {details}
                </div>

                <div class="similarity">
                    Độ tương đồng: {similarity:.1f}%
                </div>

                <div class="movie-meta">
                    Dự đoán ML: {prediction}
                </div>
            </div>
            """

            st.html(
                textwrap.dedent(card_html).strip()
            )


# =========================================================
# 8. MAIN APP
# =========================================================

def main():

    st.sidebar.html(
        """
        <h2 style="font-family:Playfair Display;color:#F2C18D;">
            🎬 MovieMind
        </h2>
        <p style="color:#A9A1A0;">
            Machine Learning Movie Recommendation
        </p>
        """
    )

    page = st.sidebar.radio(
        "Điều hướng",
        [
            "🏠 Discover Movies",
            "📊 Model Analytics",
        ],
    )

    st.sidebar.markdown("---")

    algorithm = st.sidebar.selectbox(
        "Thuật toán ML",
        [
            "KNN",
            "Decision Tree",
            "Random Forest",
        ],
    )

    target_option = st.sidebar.selectbox(
        "Bài toán phân loại",
        [
            "2 lớp: Thấp / Cao",
            "3 lớp: Thấp / Trung bình / Cao",
        ],
    )

    target = (
        "vote_bin"
        if target_option.startswith("2")
        else "vote_class"
    )

    try:
        df = load_data()

        artifact = load_artifact(
            algorithm,
            target,
        )

    except Exception as error:
        st.error(
            f"Không thể khởi tạo ứng dụng: {error}"
        )
        st.stop()

    # Hero banner
    hero_html = """
    <div class="hero">
        <div class="hero-kicker">
            YOUR PERSONAL CINEMA GUIDE
        </div>

        <div class="hero-title">
            Find your next<br>
            great movie.
        </div>

        <div class="hero-copy">
            Khám phá những bộ phim có nội dung và đặc trưng tương đồng,
            được phân tích bằng các thuật toán Machine Learning.
        </div>
    </div>
    """

    st.html(
        textwrap.dedent(hero_html).strip()
    )

    # Movie selector
    title_counts = df["title"].astype(str).value_counts()

    def format_movie_option(index):
        row = df.iloc[index]
        title = str(row["title"])
        if title_counts.get(title, 0) > 1:
            if pd.notna(row.get("release_date")):
                suffix = str(row["release_date"])[:4]
            elif pd.notna(row.get("id")):
                suffix = f"ID {row['id']}"
            else:
                suffix = f"#{index}"
            return f"{title} ({suffix})"
        return title

    selected_index = int(
        st.selectbox(
            "🔎 Tìm hoặc chọn bộ phim bạn yêu thích",
            list(range(len(df))),
            format_func=format_movie_option,
            key="selected_movie_index",
        )
    )

    selected_title = format_movie_option(selected_index)

    if page == "🏠 Discover Movies":

        st.subheader("Because you watched...")

        st.markdown(
            f"### **{selected_title}**"
        )

        st.caption(
            "Hệ thống tìm phim tương tự bằng Cosine Similarity "
            "trên vector đặc trưng đã tiền xử lý của dataset TMDB."
        )

        info1, info2, info3 = st.columns(3)

        with info1:
            st.metric(
                "Thuật toán dự đoán",
                algorithm,
            )

        with info2:
            st.metric(
                "Số phim trong dữ liệu",
                f"{len(df):,}",
            )

        with info3:
            st.metric(
                "Kiểu gợi ý",
                "Content-based",
            )

        try:
            with st.spinner(
                "Đang tìm những bộ phim tương tự..."
            ):
                recommendations = recommend_similar_movies(
                    df,
                    selected_index,
                    artifact,
                    algorithm,
                    target,
                    count=12,
                )

            st.subheader("Recommended for you")

            st.caption(
                "Danh sách được xếp theo độ tương đồng nội dung; "
                "nhãn ML là dự đoán mức đánh giá, "
                "không phải điểm đánh giá thực tế."
            )

            render_movie_cards(recommendations)

        except Exception as error:
            st.error(
                f"Không thể tạo danh sách gợi ý: {error}"
            )
            st.exception(error)

    else:

        st.subheader("Model Analytics")

        st.caption(
            "Phân tích dự đoán của mô hình đã chọn "
            "cho bộ phim hiện tại."
        )

        try:
            predicted, probabilities, high_probability = predict_frame(
                df.iloc[[selected_index]],
                artifact,
                algorithm,
                target,
            )

            classes = np.asarray(
                artifact["classes"]
            )

            cols = st.columns(3)

            cols[0].metric(
                "Phim đang phân tích",
                selected_title,
            )

            cols[1].metric(
                "Nhãn dự đoán",
                class_label(
                    predicted[0],
                    target,
                ),
            )

            cols[2].metric(
                "Xác suất lớp Cao",
                f"{high_probability[0] * 100:.2f}%",
            )

            probability_df = pd.DataFrame({
                "Lớp": [
                    class_label(c, target)
                    for c in classes
                ],
                "Xác suất (%)": (
                    probabilities[0] * 100
                ),
            })

            st.markdown(
                "### Xác suất dự đoán theo từng lớp"
            )

            st.bar_chart(
                probability_df.set_index("Lớp")
            )

            st.markdown(
                "### Cấu hình mô hình"
            )

            st.write({
                "Algorithm": algorithm,
                "Target": target,
                "Model classes": [
                    int(c) for c in classes
                ],
                "Features": len(
                    artifact["feature_cols"]
                ),
            })

        except Exception as error:
            st.error(
                f"Lỗi khi phân tích mô hình: {error}"
            )
            st.exception(error)

    st.markdown("---")

    st.caption(
        "MovieMind • Machine Learning Movie Recommendation System"
    )


# =========================================================
# 9. RUN
# =========================================================

if __name__ == "__main__":
    main()
