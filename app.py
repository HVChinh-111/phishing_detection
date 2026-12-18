"""Streamlit interface for offline URL classification and model evaluation."""
from html import escape
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from phishing_detector.conformal import ALPHAS
from phishing_detector.features import PSL_BACKEND, feature_frame
from predict import score_bundle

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
    "HistGradientBoosting_tuned": "Histogram Gradient Boosting (tuned)",
    "XGBoost_tuned": "XGBoost (tuned)",
    "LightGBM_tuned": "LightGBM (tuned)",
    "CatBoost_tuned": "CatBoost (tuned)",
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
CONFORMAL_STATES = {
    "Legitimate": ("clear", "Phù hợp với lớp URL hợp lệ",
                   "Tập dự đoán conformal chỉ gồm nhãn hợp lệ. Vẫn nên kiểm tra nguồn của liên kết."),
    "Phishing": ("danger", "Có dấu hiệu phishing",
                 "Tập dự đoán conformal chỉ gồm nhãn phishing. Hãy xác minh địa chỉ trước khi truy cập."),
    "Uncertain": ("caution", "Chưa chắc chắn",
                  "Conformal chưa chọn được một nhãn duy nhất. Hãy kiểm tra thêm trước khi truy cập."),
}


def report_directory(current, previous, *filenames):
    path = ARTIFACTS / current
    return path if all((path / filename).is_file() for filename in filenames) else ARTIFACTS / previous


@st.cache_resource
def load_model(path, modified_at):
    return joblib.load(path)


def use_example():
    st.session_state.scan_url = EXAMPLE_URL
    st.session_state.pop("scan_result", None)


def analyze(url, source, alpha=None):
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
    decision = score_bundle(bundle, features, alpha)

    return {
        "url": url,
        "source": SOURCES[source],
        "model": MODEL_NAMES.get(decision["model"], decision["model"]),
        "score": decision["phishing_score"],
        "threshold": decision["threshold"],
        "features": features[bundle["features"]],
        "conformal_status": decision.get("conformal_status"),
        "alpha": decision.get("conformal_alpha"),
    }


def render_result(result):
    score, threshold = result["score"], result["threshold"]
    flagged = score >= threshold
    status = result["conformal_status"]
    f2_label = "Có dấu hiệu phishing" if flagged else "Dưới ngưỡng cảnh báo"
    if status:
        tone, headline, description = CONFORMAL_STATES[status]
        policy = f"Conformal · α = {result['alpha']:.0%}"
    else:
        tone, headline = ("danger" if flagged else "clear"), f2_label
        description = "Điểm mô hình chưa được hiệu chuẩn. Hãy xác minh nguồn của liên kết."
        policy = "Phân loại theo ngưỡng F2"
    f2_detail = f"<span>Phân loại theo F2</span><strong>{f2_label}</strong>" if status else ""

    st.markdown(
        f"""
        <section class="scan-result tone-{tone}" role="status" aria-label="Kết quả phân tích">
          <header class="result-verdict">
            <span class="result-policy">{policy}</span>
            <h2>{headline}</h2>
            <p>{description}</p>
          </header>
          <div class="result-details">
            <div class="result-address"><span>URL đã phân tích</span><code>{escape(result["url"])}</code></div>
            <div class="result-metrics">
              <div><span>{"Điểm đã hiệu chuẩn" if status else "Điểm phishing"}</span><strong>{score:.2%}</strong></div>
              <div><span>Ngưỡng F2</span><strong>{threshold:.2%}</strong></div>
            </div>
            <div class="score-track" aria-hidden="true">
              <span class="score-fill" style="width: {score:.4%}"></span>
              <span class="score-threshold" style="left: {threshold:.4%}"></span>
            </div>
            <div class="score-legend" aria-hidden="true">
              <span><i class="legend-score"></i>Điểm phishing</span><span><i class="legend-threshold"></i>Ngưỡng F2</span>
            </div>
            <div class="result-meta">
              {f2_detail}
              <span>Mô hình</span><strong>{escape(result["model"])} · {escape(result["source"])}</strong>
            </div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    with st.expander("Xem đặc trưng trích xuất"):
        details = result["features"].iloc[0].rename_axis("Đặc trưng").reset_index(name="Giá trị")
        st.dataframe(details, hide_index=True)


def render_scanner():
    scan_col, result_col = st.columns([1, 1], gap="medium")

    with scan_col:
        available = [key for key in SOURCES if (ARTIFACTS / f"model_{key}.joblib").is_file()]
        if available:
            with st.form("scan_url_form"):
                st.subheader("Kiểm tra liên kết")
                st.text_input("Địa chỉ URL", key="scan_url", placeholder=EXAMPLE_URL, max_chars=8192)
                analyze_col, example_col = st.columns([1.3, 1], gap="small")
                submitted = analyze_col.form_submit_button("Phân tích URL", type="primary")
                example_col.form_submit_button("Dùng URL mẫu", on_click=use_example)
                with st.expander("Tùy chọn mô hình và mức α"):
                    source = st.selectbox(
                        "Nguồn huấn luyện",
                        available,
                        format_func=SOURCES.__getitem__,
                    )
                    alpha = st.selectbox("Mức sai số conformal (α)", ALPHAS, index=1,
                                         format_func=lambda value: f"{value:.0%}",
                                         help="Áp dụng cho mô hình đã có lớp conformal.")

            if submitted:
                st.session_state.scan_result = analyze(st.session_state.scan_url.strip(), source, alpha)
        else:
            with st.container(border=True):
                st.subheader("Kiểm tra liên kết")
                st.info("Ứng dụng cần mô hình đã huấn luyện để phân tích URL.")
                st.code("python download.py\npython train.py", language="bash")
                st.caption("Tải lại trang sau khi huấn luyện xong.")

        result = st.session_state.get("scan_result", {})
        if "error" in result:
            st.error(result["error"])

    with result_col:
        if result and "error" not in result:
            render_result(result)
        else:
            st.markdown(
                """
                <section class="scan-result empty-result" aria-label="Kết quả phân tích">
                  <div class="empty-symbol" aria-hidden="true"><i></i></div>
                  <h2>Kết quả phân tích</h2>
                  <p>Nhập URL để xem điểm phishing, ngưỡng F2 và kết luận conformal nếu mô hình hỗ trợ.</p>
                </section>
                """,
                unsafe_allow_html=True,
            )
        with st.expander("Cách đọc kết quả"):
            st.markdown(
                "**Ngưỡng F2** phân loại URL theo điểm phishing. "
                "**Conformal** có thể trả về trạng thái chưa chắc chắn khi tập dự đoán chứa cả hai nhãn hoặc rỗng. "
                "Điểm hiệu chuẩn phản ánh dữ liệu lịch sử và độ phủ phụ thuộc vào phân bố dữ liệu mới."
            )


def render_comparison(metrics):
    pairs = set(zip(metrics["experiment"], metrics["split"]))
    choices = [pair for pair in EVALUATIONS if pair in pairs]
    if not choices:
        return

    experiment, split = st.selectbox("Tập đánh giá", choices, format_func=EVALUATIONS.__getitem__)
    rows = metrics.loc[(metrics["experiment"] == experiment) & (metrics["split"] == split)].copy()
    rows["Mô hình"] = rows["model"].map(MODEL_NAMES).fillna(rows["model"])
    rows["chart_name"] = rows["Mô hình"].replace({
        "Histogram Gradient Boosting": "HGB", "Histogram Gradient Boosting (tuned)": "HGB (tuned)",
    })
    rows = rows.sort_values("pr_auc_ap", ascending=False)
    best_ap = rows["pr_auc_ap"].iloc[0]
    sample_count = f'{int(rows["n"].iloc[0]):,}'.replace(",", ".")
    st.markdown(
        f"""
        <div class="report-summary">
          <div><span>AP cao nhất trên tập này</span><strong>{best_ap:.2%}</strong></div>
          <div><span>URL trong tập đánh giá</span><strong>{sample_count}</strong></div>
          <div><span>Cấu hình mô hình</span><strong>{len(rows)}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    chart = (
        alt.Chart(rows)
        .mark_bar(color="#a88af9", cornerRadiusEnd=5, size=15)
        .encode(
            x=alt.X(
                "pr_auc_ap:Q",
                title="Average Precision (AP)",
                axis=alt.Axis(format=".0%", values=[0, 0.25, 0.5, 0.75, 1]),
                scale=alt.Scale(domain=[0, 1]),
            ),
            y=alt.Y(
                "chart_name:N", title=None, sort="-x", axis=alt.Axis(labelLimit=155, labelOverlap=False),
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
        st.dataframe(rows.drop(columns=["Mô hình", "chart_name"]), hide_index=True)


def render_evaluation():
    st.subheader("Đánh giá mô hình")
    metrics = ARTIFACTS / "metrics.csv"
    ablation = ARTIFACTS / "feature_ablation.csv"
    samples = ARTIFACTS / "demo_samples.csv"
    boosting = report_directory("tune_boosting", "part1", "metrics.csv")
    calibration = report_directory("calibrate_conformal", "part4", "calibration.csv", "conformal.csv")
    comparisons = {}
    if (boosting / "metrics.csv").is_file():
        boosted = pd.read_csv(boosting / "metrics.csv").assign(split="test")
        if (boosting / "external.csv").is_file():
            external = pd.read_csv(boosting / "external.csv").assign(split="external")
            boosted = pd.concat([boosted, external], ignore_index=True)
        comparisons["Boosting và Optuna"] = boosted
    if metrics.is_file():
        comparisons["Mô hình mốc"] = pd.read_csv(metrics)

    if comparisons:
        report = st.radio("Bộ kết quả", list(comparisons), horizontal=True)
        render_comparison(comparisons[report])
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

    if (calibration / "calibration.csv").is_file() and (calibration / "conformal.csv").is_file():
        with st.expander("Hiệu chuẩn và độ phủ theo lớp"):
            calibrated = pd.read_csv(calibration / "calibration.csv").query("role == 'winner' and split == 'test'").copy()
            calibrated["experiment"] = calibrated["experiment"].map(SOURCES)
            calibrated["model"] = calibrated["model"].map(MODEL_NAMES).fillna(calibrated["model"])
            st.dataframe(calibrated[["experiment", "model", "calibration", "brier", "log_loss", "ece"]].rename(
                columns={"experiment": "Nguồn huấn luyện", "model": "Mô hình", "calibration": "Hiệu chuẩn",
                         "brier": "Brier", "log_loss": "Log loss", "ece": "ECE"}), hide_index=True)
            coverage = pd.read_csv(calibration / "conformal.csv").query("role == 'winner' and calibration == 'platt'")
            alpha = st.selectbox("Mức α của báo cáo Platt", ALPHAS, index=1, format_func=lambda value: f"{value:.0%}")
            coverage = coverage.loc[coverage["alpha"] == alpha].copy()
            coverage["split"] = [EVALUATIONS.get((source, split), split)
                                 for source, split in zip(coverage["experiment"], coverage["split"])]
            coverage["experiment"] = coverage["experiment"].map(SOURCES)
            columns = {"experiment": "Nguồn huấn luyện", "split": "Tập đánh giá", "coverage_0": "Độ phủ lớp hợp lệ",
                       "coverage_1": "Độ phủ lớp phishing", "uncertain": "Chưa chắc chắn", "empty": "Tập rỗng"}
            coverage = coverage[list(columns)].rename(columns=columns)
            for value in ("Độ phủ lớp hợp lệ", "Độ phủ lớp phishing", "Chưa chắc chắn"):
                coverage[value] = coverage[value].map(lambda rate: f"{rate:.2%}" if pd.notna(rate) else "—")
            st.dataframe(coverage, hide_index=True)


def main():
    st.set_page_config(page_title="Phishing URL Detector", page_icon="🛡️", layout="wide")
    st.markdown(f"<style>{(ROOT / 'app.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="brand-bar">
          <span class="brand-name"><span class="brand-mark" aria-hidden="true"><i></i></span>Phishing URL Detector</span>
          <span class="offline-status">Phân tích ngoại tuyến</span>
        </div>
        <section class="scan-hero">
          <div class="hero-text">
            <h1>Kiểm tra URL<br><span class="hero-accent">đáng ngờ.</span></h1>
            <p>Dán đường dẫn để phân tích dấu hiệu phishing ngay trên máy, không cần mở trang đích.</p>
          </div>
          <div class="hero-art" aria-hidden="true">
            <div class="art-orbit art-orbit--outer"></div>
            <div class="art-orbit art-orbit--inner"></div>
            <div class="art-core"><i></i></div>
            <span class="art-signal art-signal--top"></span>
            <span class="art-signal art-signal--bottom"></span>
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
