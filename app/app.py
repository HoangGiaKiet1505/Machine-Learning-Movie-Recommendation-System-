from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_PATH = ROOT / "dataset" / "movies_tmdb_clean.csv"
MODEL_DIR = ROOT / "models" / "decision_tree"

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="wide")


@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy dataset: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_artifact(target):
    path = MODEL_DIR / f"decision_tree_{target}.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"Chưa có model {path.name}. Hãy chạy: "
            "python src/train_decision_tree_kiet.py"
        )
    return joblib.load(path)


def transform_with_artifact(frame, artifact):
    """Apply only the preprocessing fitted on the training split."""
    state = artifact["preprocessor"]
    frame = frame.reindex(columns=artifact["feature_cols"])
    frame = frame.replace([np.inf, -np.inf], np.nan)
    values = state["imputer"].transform(frame)
    transformed = pd.DataFrame(
        values, columns=state["feature_cols"], index=frame.index
    )
    continuous = state["continuous_cols"]
    if continuous:
        transformed.loc[:, continuous] = state["scaler"].transform(
            transformed[continuous]
        )
    return transformed


def class_label(target, value):
    value = int(value)
    if target == "vote_bin":
        return {0: "Thấp", 1: "Cao"}.get(value, str(value))
    return {0: "Thấp", 1: "Trung bình", 2: "Cao"}.get(value, str(value))


st.title("🎬 Movie Recommendation System")
st.caption("Bản demo mô hình Decision Tree — phần triển khai của Kiệt")

try:
    df = load_data()
    target = st.sidebar.selectbox(
        "Chọn bài toán dự đoán",
        options=["vote_bin", "vote_class"],
        format_func=lambda x: "Phân loại 2 mức (Thấp / Cao)"
        if x == "vote_bin"
        else "Phân loại 3 mức (Thấp / Trung bình / Cao)",
    )
    artifact = load_artifact(target)
except Exception as exc:
    st.error(str(exc))
    st.info(
        "Kiểm tra dataset tại dataset/movies_tmdb_clean.csv và chạy "
        "src/train_decision_tree_kiet.py trước khi mở ứng dụng."
    )
    st.stop()

meta_cols = ["id", "title", "original_title", "original_language", "status", "release_date"]
label_cols = ["vote_average", "vote_count", "vote_bin", "vote_class"]
feature_cols = artifact["feature_cols"]

st.markdown(
    "Ứng dụng hiện dùng Decision Tree để dự đoán nhóm điểm đánh giá của phim. "
    "Danh sách khám phá được xếp hạng theo xác suất phim thuộc nhóm **Cao**; "
    "đây chưa phải gợi ý cá nhân hóa theo lịch sử sở thích của từng người."
)

titles = df["title"].fillna("Unknown").astype(str)
movie_indices = df.index.tolist()
selected_index = st.selectbox(
    "Tìm và chọn một bộ phim",
    options=movie_indices,
    format_func=lambda idx: f"{titles.iloc[idx]} (ID: {df.iloc[idx]['id']})",
)
selected_row = df.loc[[selected_index]]
X_selected = transform_with_artifact(selected_row[feature_cols], artifact)
prediction = int(artifact["model"].predict(X_selected)[0])
probabilities = artifact["model"].predict_proba(X_selected)[0]
classes = artifact["classes"]
prob_by_class = {int(c): float(p) for c, p in zip(classes, probabilities)}

high_class = max(classes)
high_probability = prob_by_class.get(int(high_class), 0.0)

left, right = st.columns([2, 1])
with left:
    st.subheader(str(selected_row.iloc[0]["title"]))
    st.write(f"**Năm phát hành:** {selected_row.iloc[0].get('release_year', 'Chưa rõ')}")
    st.write(f"**Ngôn ngữ gốc:** {selected_row.iloc[0].get('original_language', 'Chưa rõ')}")
with right:
    st.metric("Nhóm dự đoán", class_label(target, prediction))
    st.metric("Xác suất thuộc nhóm Cao", f"{high_probability:.1%}")

st.subheader("Xác suất theo từng lớp")
prob_df = pd.DataFrame({
    "Lớp": [class_label(target, c) for c in classes],
    "Xác suất": [prob_by_class[int(c)] for c in classes],
})
st.bar_chart(prob_df.set_index("Lớp"))

st.divider()
st.subheader("Khám phá phim được dự đoán có đánh giá cao")

# Predict all movies in manageable chunks to avoid unnecessary memory spikes.
all_X = df[feature_cols]
all_prob_high = []
batch_size = 512
for start in range(0, len(all_X), batch_size):
    batch = transform_with_artifact(all_X.iloc[start:start + batch_size], artifact)
    batch_probs = artifact["model"].predict_proba(batch)
    class_to_col = {int(c): i for i, c in enumerate(artifact["model"].classes_)}
    all_prob_high.extend(batch_probs[:, class_to_col[int(high_class)]].tolist())

ranked = df[["id", "title", "release_year"]].copy()
ranked["probability_high"] = all_prob_high
ranked = ranked[ranked.index != selected_index]
ranked = ranked.sort_values("probability_high", ascending=False).head(10)
ranked = ranked.rename(columns={
    "id": "Movie ID",
    "title": "Tên phim",
    "release_year": "Năm",
    "probability_high": "Xác suất nhóm Cao",
})
ranked["Xác suất nhóm Cao"] = ranked["Xác suất nhóm Cao"].map(lambda x: f"{x:.1%}")
st.dataframe(ranked.reset_index(drop=True), use_container_width=True, hide_index=True)

st.caption(
    "Lưu ý: Kết quả là dự đoán từ Decision Tree trên dữ liệu TMDB. "
    "Sau khi nhận module KNN của Lợi và Random Forest của Vĩ, nhóm sẽ bổ sung "
    "bộ so sánh ba mô hình vào ứng dụng tích hợp chung."
)
