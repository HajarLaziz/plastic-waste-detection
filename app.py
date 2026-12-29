from pathlib import Path
import hashlib
import tempfile
from PIL import Image, ImageOps
import pandas as pd

import streamlit as st

from src.database import WasteDatabase
from src.analytics import WasteAnalytics
from src.pipeline import WasteDetectionPipeline


# ==========================================
# Configuration
# ==========================================

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "yolo11m_garbage.pt"
)

MODEL_NAME = "YOLO11m"
DATASET = "Garbage Detection"
DB_PATH = Path(__file__).resolve().parent / "database" / "waste_detection_yolo11m.db"

st.set_page_config(
    page_title="Plastic Waste Detection",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# Theme / CSS
# ==========================================

st.markdown(
    """
<style>
:root{
  --green:#0f9d73; --green-dark:#0b7a59; --ink:#0f172a; --muted:#64748b;
  --line:#e2e8f0; --card:#ffffff; --bg:#f6f8fa;
}
.stApp{background:var(--bg);}
#MainMenu, footer, header[data-testid="stHeader"]{visibility:hidden; height:0;}
.block-container{padding-top:1.6rem; padding-bottom:3rem; max-width:1250px;}

/* Sidebar */
section[data-testid="stSidebar"]{background:#0b1f1a; border-right:none;}
section[data-testid="stSidebar"] *{color:#d7efe7;}
section[data-testid="stSidebar"] hr{border-color:rgba(255,255,255,.12);}
.brand{display:flex; align-items:center; gap:.65rem; margin:.2rem 0 1.2rem;}
.brand .logo{width:38px; height:38px; border-radius:10px; background:var(--green);
  display:flex; align-items:center; justify-content:center; font-size:1.25rem;}
.brand .t1{font-weight:700; font-size:1.02rem; color:#fff; line-height:1.1;}
.brand .t2{font-size:.72rem; color:#8fc9b6; letter-spacing:.04em;}
section[data-testid="stSidebar"] div[role="radiogroup"]{gap:.25rem;}
section[data-testid="stSidebar"] div[role="radiogroup"] label{
  padding:.55rem .8rem; border-radius:10px; width:100%; cursor:pointer; transition:.15s;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover{background:rgba(255,255,255,.07);}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked){background:var(--green);}
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child{display:none;}
.side-status{background:rgba(255,255,255,.06); border-radius:12px; padding:.8rem .9rem; font-size:.82rem; line-height:1.7;}
.dot{display:inline-block; width:8px; height:8px; border-radius:50%; background:#34d399; margin-right:.45rem;}

/* Page header */
.page-head{margin-bottom:1.3rem;}
.page-head h1{font-size:1.85rem; font-weight:750; color:var(--ink); margin:0; letter-spacing:-.02em;}
.page-head p{color:var(--muted); margin:.25rem 0 0; font-size:.95rem;}

/* Hero */
.hero{background:linear-gradient(120deg,#0b7a59 0%,#0f9d73 55%,#2cc197 100%);
  border-radius:18px; padding:1.7rem 2rem; color:#fff; margin-bottom:1.4rem;}
.hero h2{margin:0; font-size:1.5rem; font-weight:700; color:#fff;}
.hero p{margin:.4rem 0 0; opacity:.92; max-width:640px;}
.chips{margin-top:1rem; display:flex; gap:.5rem; flex-wrap:wrap;}
.chip{background:rgba(255,255,255,.18); border:1px solid rgba(255,255,255,.25);
  padding:.25rem .7rem; border-radius:999px; font-size:.78rem;}

/* KPI cards */
.kpi{background:var(--card); border:1px solid var(--line); border-radius:14px; padding:1.05rem 1.2rem;}
.kpi .label{color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.06em; font-weight:600;}
.kpi .value{color:var(--ink); font-size:1.9rem; font-weight:750; margin-top:.2rem; letter-spacing:-.02em;}
.kpi .unit{font-size:.95rem; color:var(--muted); font-weight:600; margin-left:.15rem;}

/* Generic card */
.card{background:var(--card); border:1px solid var(--line); border-radius:14px; padding:1.2rem 1.4rem; margin-bottom:1rem;}
.card h3{margin:0 0 .6rem; font-size:1.05rem; color:var(--ink);}
.section{font-size:1.1rem; font-weight:700; color:var(--ink); margin:1.4rem 0 .6rem;}

/* Info rows */
.row{display:flex; justify-content:space-between; padding:.6rem 0; border-bottom:1px solid var(--line); font-size:.93rem;}
.row:last-child{border-bottom:none;}
.row span:first-child{color:var(--muted);}
.row span:last-child{color:var(--ink); font-weight:600;}

/* Empty state */
.empty{border:1.5px dashed #cbd5e1; border-radius:14px; padding:2.2rem; text-align:center; color:var(--muted); background:#fff;}

/* Widgets */
.stButton>button, .stDownloadButton>button{background:var(--green); color:#fff; border:none;
  border-radius:10px; padding:.55rem 1.3rem; font-weight:600;}
.stButton>button:hover{background:var(--green-dark); color:#fff;}
[data-testid="stFileUploader"] section{border:1.5px dashed #cbd5e1; border-radius:14px; background:#fff;}
[data-testid="stDataFrame"]{border:1px solid var(--line); border-radius:12px; overflow:hidden;}
</style>
""",
    unsafe_allow_html=True,
)


# ==========================================
# Helpers
# ==========================================

def page_header(title: str, subtitle: str = ""):
    st.markdown(
        f'<div class="page-head"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def kpi(col, label, value, unit=""):
    col.markdown(
        f'<div class="kpi"><div class="label">{label}</div>'
        f'<div class="value">{value}<span class="unit">{unit}</span></div></div>',
        unsafe_allow_html=True,
    )


def empty_state(text="No analysis available yet."):
    st.markdown(f'<div class="empty">📭<br>{text}</div>', unsafe_allow_html=True)


def get_pipeline(confidence, image_size):
    # Reuse the model only within the current session.
    key = "waste_pipeline_yolo11m"
    if key not in st.session_state:
        pipeline = WasteDetectionPipeline(
            confidence=confidence, image_size=image_size
        )
        if Path(pipeline.detector.model_path).resolve() != MODEL_PATH.resolve():
            raise ValueError(
                "Update DEFAULT_MODEL in src/detector.py to yolo11m_garbage.pt."
            )
        # Dashboard and pipeline always use the same dedicated database.
        pipeline.database = database
        pipeline.analytics = WasteAnalytics(database)
        st.session_state[key] = pipeline

    pipeline = st.session_state[key]
    pipeline.detector.confidence = confidence
    pipeline.detector.image_size = image_size
    return pipeline


def distribution_chart(distribution, color="#0f9d73", height=330):
    if not distribution or not any(distribution.values()):
        empty_state()
        return
    chart_data = pd.DataFrame([
        {"Class": name, "Detections": count}
        for name, count in distribution.items()
    ])
    st.bar_chart(
        chart_data,
        x="Class",
        y="Detections",
        color=color,
        height=height
    )


# ==========================================
# Database and analytics
# ==========================================

database = WasteDatabase(DB_PATH)
analytics = WasteAnalytics(database)

data = analytics.get_dashboard_data()
summary = data["summary"]


# ==========================================
# Sidebar
# ==========================================

with st.sidebar:
    st.markdown(
        """
<div class="brand">
  <div class="logo">♻️</div>
  <div><div class="t1">Waste Monitoring</div><div class="t2">COMPUTER VISION</div></div>
</div>""",
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        ["Overview", "Image Detection", "Analytics", "History", "Model Information"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown(
        f"""
<div class="side-status">
  <div><span class="dot"></span>Database connected</div>
  <div>Model · {MODEL_NAME}</div>
  <div>Dataset · {DATASET}</div>
</div>""",
        unsafe_allow_html=True,
    )


# ==========================================
# Overview
# ==========================================

if page == "Overview":

    st.markdown(
        f"""
<div class="hero">
  <h2>Plastic Waste Detection</h2>
  <p>Upload a photo, detect waste objects automatically and follow the results over time.</p>
  <div class="chips"><span class="chip">{MODEL_NAME}</span><span class="chip">{DATASET} dataset</span><span class="chip">Environmental monitoring</span></div>
</div>""",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Total analyses", summary["total_images"])
    kpi(c2, "Total detections", summary["total_detections"])
    kpi(c3, "Plastic-labelled", summary["total_plastic"])
    kpi(c4, "Avg. confidence", f"{summary['average_confidence']:.1f}", "%")

    left, right = st.columns([2, 1])

    with left:
        st.markdown('<div class="section">Waste distribution</div>', unsafe_allow_html=True)
        distribution_chart(data["class_distribution"])

    with right:
        st.markdown('<div class="section">Performance</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
<div class="card">
  <div class="row"><span>Avg. processing time</span><span>{summary['average_processing_time']:.3f} s</span></div>
  <div class="row"><span>Images analysed</span><span>{summary['total_images']}</span></div>
  <div class="row"><span>Objects detected</span><span>{summary['total_detections']}</span></div>
</div>""",
            unsafe_allow_html=True,
        )


# ==========================================
# Image Detection
# ==========================================

elif page == "Image Detection":

    page_header("Image Detection", "Upload an image to detect waste objects.")

    ctrl, resolution = st.columns(2)
    with ctrl:
        conf = st.slider(
            "Confidence threshold", 0.05, 0.95, 0.25, 0.05
        )
    with resolution:
        image_size = st.selectbox("Inference resolution", [640, 960, 1280], index=1)

    uploaded = st.file_uploader(
        "Drop an image here", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
    )

    if uploaded is None:
        empty_state("Upload a JPG or PNG image to start.")
    elif not MODEL_PATH.is_file():
        st.error(f"Model weights not found: {MODEL_PATH}")
    else:
        try:
            image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        except Exception:
            st.error("Invalid or unreadable image.")
            st.stop()

        key = (MODEL_NAME, uploaded.name, hashlib.sha256(uploaded.getvalue()).hexdigest(), conf, image_size)
        if st.button("Analyze image", type="primary"):
            st.session_state.pop("waste_result_yolo11m", None)
            try:
                with st.spinner("Analysing with YOLO11m…"):
                    pipeline = get_pipeline(conf, image_size)
                    with tempfile.TemporaryDirectory() as tmp:
                        filename = Path(uploaded.name).name
                        source = Path(tmp) / filename
                        image.save(source)
                        report = pipeline.analyze_image(source)
                    # The detector already draws and saves real bounding boxes.
                    st.session_state.waste_result_yolo11m = (key, report)
                st.success("Analysis saved to history.")
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")

        saved = st.session_state.get("waste_result_yolo11m")
        if saved is None or saved[0] != key:
            st.image(image, caption="Original image", use_container_width=True)
            st.info("Click Analyze image to display the bounding boxes.")
        else:
            report = saved[1]
            stats = report["statistics"]
            c1, c2, c3, c4 = st.columns(4)
            kpi(c1, "Objects detected", stats["total_objects"])
            kpi(c2, "Plastic detected", stats["plastic_count"])
            kpi(c3, "Avg. confidence", f'{stats["average_confidence"]:.1f}', "%")
            kpi(c4, "Processing time", f'{stats["processing_time"]:.2f}', "s")

            st.caption(
                f'Plastic-labelled detections: {stats["plastic_percentage"]:.2f}% '
                "of all predictions in this analysis (not a measured pollution rate)."
            )

            a, b = st.columns(2)
            a.markdown("**Original**")
            a.image(image, use_container_width=True)
            b.markdown("**Detections**")
            b.image(report["output_image"], use_container_width=True)
            if st.checkbox("Show annotated image full width"):
                st.image(report["output_image"], use_container_width=True)

            if report["detections"]:
                st.markdown('<div class="section">Detected objects</div>', unsafe_allow_html=True)
                rows = [{"Class": d["class_name"], "Confidence (%)": round(d["confidence"]*100, 1),
                         "Category": d["category"]} for d in report["detections"]]
                st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.info("No object detected. Try lowering the confidence threshold.")

            d1, d2 = st.columns(2)
            d1.download_button("Download annotated image", Path(report["output_image"]).read_bytes(),
                               file_name="detected_" + Path(uploaded.name).stem + ".jpg", mime="image/jpeg")
            d2.download_button("Download JSON report", Path(report["report_path"]).read_bytes(),
                               file_name="detection.json", mime="application/json")


# ==========================================
# Analytics
# ==========================================

elif page == "Analytics":

    page_header("Waste Analytics", "How detected waste is distributed.")

    a, b = st.columns(2)
    with a:
        st.markdown('<div class="section">By category</div>', unsafe_allow_html=True)
        distribution_chart(
            {
                "Plastic": summary["total_plastic"],
                "Other waste": summary["total_other_waste"]
            },
            color="#0f9d73", height=340
        )
    with b:
        st.markdown('<div class="section">By class</div>', unsafe_allow_html=True)
        distribution_chart(
            data["class_distribution"], color="#2cc197", height=340
        )

    st.caption(
        "Statistics count saved analyses, not unique physical objects. "
        "Repeated analysis of the same image is counted separately."
    )


# ==========================================
# History
# ==========================================

elif page == "History":

    page_header("Analysis History", "Every image analysed so far.")

    history = database.get_history()

    if history:
        rows = [
            {
                "ID": item["id"],
                "Image": item["filename"],
                "Date": item["analysis_date"],
                "Detections": item["total_objects"],
                "Plastic": item["plastic_count"],
                "Confidence (%)": item["average_confidence"],
            }
            for item in history
        ]
        history_df = pd.DataFrame(rows)
        st.dataframe(history_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download history CSV",
            history_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="analysis_history.csv",
            mime="text/csv"
        )
    else:
        empty_state()


# ==========================================
# Model Information
# ==========================================

elif page == "Model Information":

    page_header(
        "Model Information",
        "YOLO11m architecture and evaluation."
    )

    c1, c2, c3 = st.columns(3)

    kpi(c1, "Validation mAP50", "56.05", "%")
    kpi(c2, "Validation Recall", "50.63", "%")
    kpi(c3, "Test Plastic AP50", "70.6", "%")

    st.caption("Metrics from the recorded YOLO11m Garbage Detection experiment.")

    st.subheader("Model configuration")

    st.table([
        {"Parameter": "Architecture", "Value": "YOLO11m"},
        {"Parameter": "Dataset", "Value": "Garbage Detection"},
        {"Parameter": "Classes", "Value": "6"},
        {"Parameter": "Training epochs", "Value": "100"},
        {"Parameter": "Training resolution", "Value": "640"},
        {"Parameter": "Optimizer", "Value": "AdamW"},
        {"Parameter": "Device", "Value": "CPU"}
    ])

    st.subheader("Detection classes")

    st.dataframe([
        {"ID": 0, "Class": "BIODEGRADABLE"},
        {"ID": 1, "Class": "CARDBOARD"},
        {"ID": 2, "Class": "GLASS"},
        {"ID": 3, "Class": "METAL"},
        {"ID": 4, "Class": "PAPER"},
        {"ID": 5, "Class": "PLASTIC"}
    ], hide_index=True)
