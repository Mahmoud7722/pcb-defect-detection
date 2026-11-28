import os
import time
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

# Page configuration
st.set_page_config(
    page_title="PCB Defect Inspection",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for a clean, minimal industrial interface (no emojis)
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1200px;
        }
        h1, h2, h3 {
            font-weight: 600;
            letter-spacing: -0.02em;
        }
        .subtitle {
            color: #6B7280;
            font-size: 1rem;
            margin-top: -0.75rem;
            margin-bottom: 1.5rem;
        }
        .status-card {
            padding: 1rem 1.25rem;
            border-radius: 8px;
            border-left: 5px solid;
            margin-bottom: 1.5rem;
        }
        .status-pass {
            background-color: #F0FDF4;
            border-color: #16A34A;
            color: #14532D;
        }
        .status-fail {
            background-color: #FEF2F2;
            border-color: #DC2626;
            color: #7F1D1D;
        }
        .status-title {
            font-size: 1.1rem;
            font-weight: 600;
            margin: 0;
        }
        .status-desc {
            font-size: 0.92rem;
            margin: 0.25rem 0 0 0;
            opacity: 0.92;
        }
        .section-label {
            font-size: 0.85rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #6B7280;
            margin-top: 1.25rem;
            margin-bottom: 0.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# DsPCBSD+ class mapping: full descriptive name with official abbreviation
CLASS_LABELS = {
    # Short Circuit
    "sh": "Short Circuit (SH)",
    "short": "Short Circuit (SH)",
    "short_circuit": "Short Circuit (SH)",
    # Spur
    "sp": "Spur (SP)",
    "spur": "Spur (SP)",
    # Spurious Copper
    "sc": "Spurious Copper (SC)",
    "spurious_copper": "Spurious Copper (SC)",
    # Open Circuit
    "op": "Open Circuit (OP)",
    "open": "Open Circuit (OP)",
    "open_circuit": "Open Circuit (OP)",
    # Mouse Bite
    "mb": "Mouse Bite (MB)",
    "mouse_bite": "Mouse Bite (MB)",
    # Hole Breakout
    "hb": "Hole Breakout (HB)",
    "hole_breakout": "Hole Breakout (HB)",
    # Conductor Scratch
    "cs": "Conductor Scratch (CS)",
    "conductor_scratch": "Conductor Scratch (CS)",
    # Conductor Foreign Object
    "cfo": "Conductor Foreign Object (CFO)",
    "conductor_foreign_object": "Conductor Foreign Object (CFO)",
    # Base Material Foreign Object
    "bmfo": "Base Material Foreign Object (BMFO)",
    "base_material_foreign_object": "Base Material Foreign Object (BMFO)",
    # Fallback for Missing Hole if present
    "mh": "Missing Hole (MH)",
    "missing_hole": "Missing Hole (MH)",
}


def format_class_name(raw_name: str) -> str:
    key = str(raw_name).strip().lower().replace(" ", "_").replace("-", "_")
    return CLASS_LABELS.get(key, str(raw_name).replace("_", " ").title())


@st.cache_resource
def load_model(model_path: str = "best.onnx"):
    return YOLO(model_path, task="detect")


def get_sample_images(folder: str = "samples"):
    if not os.path.isdir(folder):
        return []
    valid_ext = (".jpg", ".jpeg", ".png", ".bmp")
    return sorted([f for f in os.listdir(folder) if f.lower().endswith(valid_ext)])


def render_asset(path: str, caption: str = ""):
    if os.path.exists(path):
        st.image(path, caption=caption, use_container_width=True)
    else:
        st.info(f"Asset not found: {path}")


# Header
st.title("PCB Defect Inspection")
st.markdown(
    '<p class="subtitle">Automated optical inspection powered by YOLO26m (ONNX Runtime) trained on DsPCBSD+</p>',
    unsafe_allow_html=True,
)

# Load model
if not os.path.exists("best.onnx"):
    st.error("Model file 'best.onnx' not found in the application directory.")
    st.stop()

model = load_model("best.onnx")

# Sidebar Controls
with st.sidebar:
    st.header("Inspection Settings")

    sample_files = get_sample_images("samples")
    input_options = ["Upload Image"]
    if sample_files:
        input_options.append("Sample Library")

    input_mode = st.radio("Image Source", input_options)

    selected_image = None
    if input_mode == "Upload Image":
        uploaded = st.file_uploader("Select a PCB image", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            selected_image = Image.open(uploaded).convert("RGB")
    else:
        chosen_sample = st.selectbox("Choose a sample board", sample_files)
        if chosen_sample:
            selected_image = Image.open(os.path.join("samples", chosen_sample)).convert("RGB")

    st.divider()
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.30,
        step=0.05,
        help="Minimum confidence score required to flag a defect.",
    )
    pad = st.slider(
        "Crop Context Padding (px)",
        min_value=10,
        max_value=60,
        value=25,
        step=5,
        help="Extra margin around each zoomed-in defect crop.",
    )

# Main Navigation Tabs
tab_inspect, tab_metrics = st.tabs(["Board Inspector", "Model Performance"])

# --- TAB 1: BOARD INSPECTOR ---
with tab_inspect:
    if selected_image is None:
        st.info("Select a sample board or upload a PCB image from the sidebar to begin inspection.")
    else:
        img_np = np.array(selected_image)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        with st.spinner("Running inspection..."):
            t0 = time.perf_counter()
            results = model.predict(img_bgr, conf=conf_threshold, verbose=False)[0]
            inference_ms = (time.perf_counter() - t0) * 1000

        plotted_rgb = cv2.cvtColor(results.plot(), cv2.COLOR_BGR2RGB)
        boxes = results.boxes
        num_defects = len(boxes)

        # Status Banner
        if num_defects == 0:
            st.markdown(
                """
                <div class="status-card status-pass">
                    <p class="status-title">Board Status: Passed Quality Check</p>
                    <p class="status-desc">The PCB is clean. No defects were detected above the selected confidence threshold.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            defect_word = "defect" if num_defects == 1 else "defects"
            st.markdown(
                f"""
                <div class="status-card status-fail">
                    <p class="status-title">Board Status: Defective PCB Detected</p>
                    <p class="status-desc">Found {num_defects} {defect_word} on this board. Review the highlighted areas and close-up crops below.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Key Metrics Row
        class_names = [format_class_name(model.names[int(b.cls[0])]) for b in boxes]
        counts = Counter(class_names)

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Defects", num_defects)
        m2.metric("Defect Categories", len(counts))
        m3.metric("Inference Time", f"{inference_ms:.1f} ms")

        st.divider()

        # Side-by-Side Image Comparison
        col_orig, col_pred = st.columns(2)
        with col_orig:
            st.markdown('<p class="section-label">Original Board</p>', unsafe_allow_html=True)
            st.image(selected_image, use_container_width=True)
        with col_pred:
            st.markdown('<p class="section-label">Annotated Output</p>', unsafe_allow_html=True)
            st.image(plotted_rgb, use_container_width=True)

        # Defect Breakdown & Zoom Gallery
        if num_defects > 0:
            st.divider()
            st.subheader("Defect Breakdown")

            summary_df = pd.DataFrame(
                [{"Defect Type": k, "Count": v} for k, v in counts.most_common()]
            )
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            st.subheader("Close-up Crops")
            h, w, _ = img_np.shape
            crop_cols = st.columns(4)

            for idx, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_name = format_class_name(model.names[int(box.cls[0])])
                score = float(box.conf[0])

                crop = img_np[
                    max(0, y1 - pad) : min(h, y2 + pad),
                    max(0, x1 - pad) : min(w, x2 + pad),
                ]
                with crop_cols[idx % 4]:
                    st.image(
                        crop,
                        caption=f"{cls_name} — {score:.0%}",
                        use_container_width=True,
                    )

# --- TAB 2: MODEL PERFORMANCE ---
with tab_metrics:
    st.subheader("Training and Validation Overview")
    st.write(
        "Loss convergence and mean Average Precision (mAP) progression across training epochs."
    )
    render_asset("assets/results.png")

    st.divider()

    col_cm, col_f1 = st.columns(2)
    with col_cm:
        st.subheader("Normalized Confusion Matrix")
        st.write("Per-class classification accuracy and background false positives.")
        render_asset("assets/confusion_matrix_normalized.png")
    with col_f1:
        st.subheader("F1-Confidence Curve")
        st.write("Used to determine the optimal operating confidence threshold.")
        render_asset("assets/BoxF1_curve.png")

    st.divider()

    st.subheader("Validation Set: Ground Truth vs. Predictions")
    st.write("Visual comparison between labeled validation defects and model output.")
    col_gt, col_pr = st.columns(2)
    with col_gt:
        render_asset("assets/val_batch0_labels.jpg", caption="Ground Truth")
    with col_pr:
        render_asset("assets/val_batch0_pred.jpg", caption="Model Predictions")
