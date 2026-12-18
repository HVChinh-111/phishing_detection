"""Streamlit interface for offline URL classification and model evaluation."""
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from phishing_detector.features import PSL_BACKEND, feature_frame

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
SOURCES = {
    "pooled": "Tổng hợp hai bộ dữ liệu",
    "url_phish": "URL-Phish",
    "comp_phish": "CompPhish",
}
EVALUATIONS = {
    ("pooled", "test"): "Tổng hợp · Test giữ riêng",
    ("url_phish", "test"): "URL-Phish · Test cùng nguồn",
    ("comp_phish", "test"): "CompPhish · Test cùng nguồn",
    ("url_phish", "external"): "URL-Phish → CompPhish · Test khác nguồn",
    ("comp_phish", "external"): "CompPhish → URL-Phish · Test khác nguồn",
}
MODEL_NAMES = {
    "LR_L1": "Logistic Regression L1",
    "LR_L2": "Logistic Regression L2",
    "DecisionTree": "Decision Tree",
    "RandomForest": "Random Forest",
    "HistGradientBoosting": "Histogram Gradient Boosting",
}
METRICS = {
    "pr_auc_ap": "AP (%)",
    "precision": "Precision (%)",
    "recall": "Recall (%)",
    "f1": "F1 (%)",
    "accuracy": "Accuracy (%)",
    "roc_auc": "ROC-AUC (%)",
}
EXAMPLE_URL = "https://example.org/"


@st.cache_resource
def load_model(path, modified_at):
    return joblib.load(path)


def use_example():
    st.session_state.scan_url = EXAMPLE_URL
    st.session_state.pop("scan_result", None)


def analyze(url, source):
    if not url:
        return {"error": "Hãy nhập URL bạn muốn kiểm tra."}

    try:
        features = feature_frame([url])
    except ValueError:
        return {"error": "URL chưa hợp lệ. Hãy kiểm tra địa chỉ và dùng định dạng HTTP hoặc HTTPS."}

    path = ARTIFACTS / f"model_{source}.joblib"
    try:
        bundle = load_model(path, path.stat().st_mtime_ns)
    except FileNotFoundError:
        return {"error": "Không tìm thấy mô hình đã chọn. Tải lại trang hoặc chạy python train.py."}

    if bundle.get("psl_backend") != PSL_BACKEND:
        return {"error": "Bộ phân tích tên miền khác môi trường huấn luyện. Chạy python train.py trên máy này."}

    features = features[bundle["features"]]
    model = bundle["model"]
    score = float(model.predict_proba(features)[0, list(model.classes_).index(1)])
    return {
        "url": url,
        "source": SOURCES[source],
        "model": MODEL_NAMES.get(bundle["model_name"], bundle["model_name"]),
        "score": score,
        "threshold": bundle["threshold"],
        "features": features,
    }


def render_result(result):
    if "error" in result:
        st.error(result["error"])
        return

    with st.container(border=True):
        st.subheader("Kết quả phân tích")
        st.text(result["url"])

        score = result["score"]
        threshold = result["threshold"]
        if score >= threshold:
            st.error("Có dấu hiệu phishing")
        else:
            st.success("Dưới ngưỡng cảnh báo")

        score_col, threshold_col = st.columns(2)
        score_col.metric("Điểm phishing", f"{score:.2%}")
        threshold_col.metric("Ngưỡng cảnh báo", f"{threshold:.2%}")
        st.markdown(
            f"""
            <div class="score-track{' flagged' if score >= threshold else ''}" aria-hidden="true">
              <span class="score-fill" style="width: {score:.4%}"></span>
              <span class="score-threshold" style="left: {threshold:.4%}"></span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(f'{result["model"]} · {result["source"]}')

        with st.expander("Xem đặc trưng trích xuất"):
            details = result["features"].iloc[0].rename_axis("Đặc trưng").reset_index(name="Giá trị")
            st.dataframe(details, hide_index=True)


def render_scanner():
    scan_col, guide_col = st.columns([1.85, 1], gap="medium")

    with scan_col:
        available = [key for key in SOURCES if (ARTIFACTS / f"model_{key}.joblib").is_file()]
        if available:
            with st.form("scan_url_form"):
                st.subheader("Kiểm tra liên kết")
                st.text_input("Địa chỉ URL", key="scan_url", placeholder=EXAMPLE_URL, max_chars=8192)
                with st.expander("Chọn mô hình"):
                    source = st.selectbox(
                        "Nguồn huấn luyện",
                        available,
                        format_func=SOURCES.__getitem__,
                    )
                analyze_col, example_col = st.columns([1.25, 1], gap="small")
                submitted = analyze_col.form_submit_button("Phân tích URL", type="primary")
                example_col.form_submit_button("Dùng URL mẫu", on_click=use_example)

            if submitted:
                st.session_state.scan_result = analyze(st.session_state.scan_url.strip(), source)
            if "scan_result" in st.session_state:
                render_result(st.session_state.scan_result)
        else:
            with st.container(border=True):
                st.subheader("Kiểm tra liên kết")
                st.info("Ứng dụng cần mô hình đã huấn luyện để phân tích URL.")
                st.code("python download.py\npython train.py", language="bash")
                st.caption("Tải lại trang sau khi huấn luyện xong.")

    with guide_col:
        st.markdown(
            """
            <aside class="result-guide" aria-label="Cách đọc kết quả">
              <h2>Cách đọc kết quả</h2>
              <div class="guide-item">
                <span class="guide-dot guide-dot--warning" aria-hidden="true"></span>
                <div>
                  <strong>Có dấu hiệu phishing</strong>
                  <p>Điểm đạt ngưỡng cảnh báo. Hãy xác minh địa chỉ trước khi truy cập.</p>
                </div>
              </div>
              <div class="guide-item">
                <span class="guide-dot" aria-hidden="true"></span>
                <div>
                  <strong>Dưới ngưỡng cảnh báo</strong>
                  <p>Mô hình ghi nhận ít dấu hiệu phishing hơn. Liên kết vẫn có thể rủi ro.</p>
                </div>
              </div>
              <p class="guide-note">Điểm mô hình chưa được hiệu chuẩn thành xác suất.</p>
            </aside>
            """,
            unsafe_allow_html=True,
        )


def render_comparison(metrics):
    pairs = set(zip(metrics["experiment"], metrics["split"]))
    choices = [pair for pair in EVALUATIONS if pair in pairs]
    if not choices:
        return

    experiment, split = st.selectbox("Tập đánh giá", choices, format_func=EVALUATIONS.__getitem__)
    rows = metrics.loc[(metrics["experiment"] == experiment) & (metrics["split"] == split)].copy()
    rows["Mô hình"] = rows["model"].map(MODEL_NAMES).fillna(rows["model"])
    rows = rows.sort_values("pr_auc_ap", ascending=False)
    st.caption(f'{int(rows["n"].iloc[0]):,} URL trong tập đánh giá.'.replace(",", "."))

    chart = (
        alt.Chart(rows)
        .mark_bar(color="#087e78", cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "pr_auc_ap:Q",
                title="Average Precision (AP)",
                axis=alt.Axis(format=".0%", values=[0, 0.25, 0.5, 0.75, 1]),
                scale=alt.Scale(domain=[0, 1]),
            ),
            y=alt.Y(
                "Mô hình:N", title=None, sort="-x", axis=alt.Axis(labelLimit=155, labelOverlap=False),
            ),
            tooltip=[
                alt.Tooltip("Mô hình:N"),
                alt.Tooltip("pr_auc_ap:Q", title="AP", format=".2%"),
            ],
        )
        .properties(height=max(100, len(rows) * 34), width="container")
    )
    st.altair_chart(chart)
    results = rows[["Mô hình", *METRICS]].copy()
    results[list(METRICS)] = results[list(METRICS)].mul(100).round(2)
    st.dataframe(
        results.rename(columns=METRICS),
        hide_index=True,
        column_config={name: st.column_config.NumberColumn(format="%.2f") for name in METRICS.values()},
    )

    with st.expander("Chỉ số chi tiết"):
        st.dataframe(rows.drop(columns="Mô hình"), hide_index=True)


def render_evaluation():
    st.subheader("Đánh giá mô hình")
    metrics = ARTIFACTS / "metrics.csv"
    ablation = ARTIFACTS / "feature_ablation.csv"
    samples = ARTIFACTS / "demo_samples.csv"

    if metrics.is_file():
        render_comparison(pd.read_csv(metrics))
    else:
        st.info("Chạy python train.py để tạo báo cáo đánh giá.")

    if ablation.is_file():
        with st.expander("So sánh bộ đặc trưng"):
            st.caption("Kết quả thực nghiệm với đặc trưng từ URL và các bộ đặc trưng công bố.")
            st.dataframe(pd.read_csv(ablation), hide_index=True)

    if samples.is_file():
        with st.expander("Mẫu minh họa"):
            st.caption("Các mẫu được chọn từ những dự đoán đúng và đã vô hiệu hóa liên kết.")
            st.dataframe(pd.read_csv(samples), hide_index=True)


def main():
    st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️", layout="wide")
    st.markdown(f"<style>{(ROOT / 'app.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="brand-bar">
          <span class="brand-name">Phishing URL Detector</span>
          <span class="offline-status">Phân tích ngoại tuyến</span>
        </div>
        <section class="scan-hero">
          <div class="hero-text">
            <h1>Kiểm tra URL đáng ngờ</h1>
            <p>Dán đường dẫn để phát hiện dấu hiệu phishing. Ứng dụng chỉ phân tích chuỗi URL trên máy của bạn.</p>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    scanner, evaluation = st.tabs(["Kiểm tra URL", "Đánh giá mô hình"])
    with scanner:
        render_scanner()
    with evaluation:
        render_evaluation()


if __name__ == "__main__":
    main()
