# PCB Surface Defect Detection (YOLO26m + ONNX + Streamlit)

**[Live Demo](https://pcb-defect-detection-75vdp7659hfhgsagudra5a.streamlit.app/)**

Automated optical inspection for Printed Circuit Boards (PCBs) using **YOLO26m** trained on the **DsPCBSD+** dataset, exported to **ONNX** for fast and lightweight inference, and deployed through an interactive **Streamlit** web application for board-level Pass/Fail verification and zoomed-in defect inspection.

## Overview

Surface defects on PCBs are often micro-scale and easy to miss during manual inspection. This project trains a YOLO26m object detection model at `1024x1024` resolution, exports the trained weights to ONNX Runtime for lightweight deployment, and wraps the workflow in a modular Python codebase and interactive web interface.

### Key Features

* **9 PCB Defect Classes:** Detects surface defects defined in the DsPCBSD+ dataset with full descriptive names and official abbreviations.
* **Modular Codebase:** Clean separation of configuration, EDA, ONNX export, evaluation visualization, and inference scripts.
* **ONNX Optimized Inference:** Lightweight CPU/edge deployment without full PyTorch training overhead.
* **Interactive Inspection UI:** Streamlit web app featuring Pass/Fail board status, adjustable confidence thresholds, side-by-side comparisons, and zoomed-in defect crops.

## Dataset

Trained on the **DsPCBSD+ (Dataset of PCB Surface Defects)** in YOLO format:

* **Training Set:** 8,208 images
* **Validation Set:** 2,051 images (4,092 defect instances)
* **Classes:** 9 surface defect categories

| Abbreviation | Full Defect Name |
| :--- | :--- |
| **SH** | Short Circuit |
| **SP** | Spur |
| **SC** | Spurious Copper |
| **OP** | Open Circuit |
| **MB** | Mouse Bite |
| **HB** | Hole Breakout |
| **CS** | Conductor Scratch |
| **CFO** | Conductor Foreign Object |
| **BMFO** | Base Material Foreign Object |

## Training Configuration

* **Model:** YOLO26m (20.36M parameters, 68.1 GFLOPs fused)
* **Input Resolution:** `1024 x 1024`
* **Batch Size:** `16`
* **Optimizer:** MuSGD (`lr=0.01`, `momentum=0.9`)
* **Hardware:** 2x NVIDIA Tesla T4 (DDP)
* **Training Duration:** 93 epochs in 9.84 hours (EarlyStopping triggered with `patience=20`; best weights saved at epoch 73)
* **Inference Speed (Tesla T4):** 14.4 ms/image (0.3 ms preprocess, 0.5 ms postprocess)

## Validation Results

Evaluated on 2,051 validation images (4,092 instances) using `best.pt`:

| Class | Images | Instances | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Classes** | **2051** | **4092** | **0.814** | **0.825** | **0.843** | **0.509** |
| Hole Breakout (HB) | 271 | 608 | 0.912 | 0.972 | 0.981 | 0.829 |
| Short Circuit (SH) | 126 | 169 | 0.835 | 0.895 | 0.908 | 0.588 |
| Base Material Foreign Object (BMFO) | 305 | 346 | 0.862 | 0.902 | 0.890 | 0.476 |
| Open Circuit (OP) | 274 | 338 | 0.802 | 0.879 | 0.889 | 0.542 |
| Spur (SP) | 430 | 929 | 0.855 | 0.791 | 0.850 | 0.393 |
| Mouse Bite (MB) | 391 | 546 | 0.819 | 0.797 | 0.816 | 0.390 |
| Spurious Copper (SC) | 245 | 285 | 0.782 | 0.825 | 0.806 | 0.508 |
| Conductor Scratch (CS) | 279 | 448 | 0.708 | 0.693 | 0.731 | 0.437 |
| Conductor Foreign Object (CFO) | 309 | 423 | 0.750 | 0.674 | 0.720 | 0.420 |

### Visual Evaluation

![Training Results](assets/results.png)

| Normalized Confusion Matrix | F1-Confidence Curve |
| :---: | :---: |
| ![Confusion Matrix](assets/confusion_matrix_normalized.png) | ![F1 Curve](assets/BoxF1_curve.png) |

## Error Analysis

The weakest classes are **Conductor Scratch (CS)** and **Conductor Foreign Object (CFO)**, with mAP@0.5 of 0.731 and 0.720 against 0.843 overall. The normalized confusion matrix shows that this is mainly a false-positive problem rather than a missed-detection one: 94% of CS and 84% of CFO instances are detected correctly (only 5% and 6% are missed as background), but CS alone accounts for 36% of all background false positives, followed by Spur (19%), CFO (12%) and Mouse Bite (10%).

The remaining CFO errors are small confusions with Mouse Bite (3%), Open Circuit (2%) and Base Material Foreign Object (2%). A likely cause is that thin or low-contrast scratch-like and foreign-object patterns resemble normal copper traces and board texture, so the model fires on background regions.

Spur and Mouse Bite detect well at IoU 0.5 (0.850 and 0.816) but drop to 0.393 and 0.390 at mAP@0.5:0.95, which suggests imprecise box localization on small edge defects.

Failure examples are shown in the **Model Performance** tab of the [live demo](https://pcb-defect-detection-75vdp7659hfhgsagudra5a.streamlit.app/).

**Possible improvements:** per-class confidence thresholds tuned from the F1-confidence curve, hard-negative mining on background regions for CS, and higher input resolution or tiling for small defects.

## Project Structure

```text
pcb-defect-detection/
├── README.md
├── requirements.txt
├── packages.txt                 # System dependencies for Streamlit Cloud deployment
├── app.py                       # Streamlit web application
├── best.onnx                    # Exported ONNX model for inference
├── configs/
│   └── config.py                # Paths, default thresholds, and DsPCBSD+ class mappings
├── src/
│   ├── eda.py                   # Dataset statistics, class distribution, and bbox visualization
│   ├── export_onnx.py           # Export YOLO PyTorch weights (best.pt) to ONNX (best.onnx)
│   ├── inference.py             # Core ONNX inference and defect cropping logic
│   └── visualize_results.py     # Display training curves, confusion matrix, and val predictions
├── assets/                      # Training & evaluation charts (results.png, confusion matrix, etc.)
└── samples/                     # Sample PCB images for quick testing in the app
```

## Installation

1. **Clone the repository:**

```bash
git clone https://github.com/Mahmoud7722/pcb-defect-detection.git
cd pcb-defect-detection
```

2. **Create and activate a virtual environment (recommended):**

```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**

```bash
pip install -r requirements.txt
```

## Usage

Run all commands from the project root directory:

### 1. Launch the Streamlit Inspection App

```bash
streamlit run app.py
```

### 2. Run Pipeline Scripts

```bash
# Exploratory Data Analysis (dataset stats, class distributions, and sample ground truth boxes)
python -m src.eda

# Export trained PyTorch weights (best.pt) to ONNX format (best.onnx)
python -m src.export_onnx

# Visualize training curves, confusion matrix, PR/F1 curves, and validation predictions
python -m src.visualize_results
```

> **Note:** Update `DATASET_ROOT` and `RUN_DIR` in `configs/config.py` if you are running `eda.py`, `export_onnx.py`, or `visualize_results.py` on a local machine instead of Kaggle.

## Deployment (Streamlit Community Cloud)

The app is deployed on **Streamlit Community Cloud**: [Live Demo](https://pcb-defect-detection-75vdp7659hfhgsagudra5a.streamlit.app/).

To deploy your own copy:

* `requirements.txt` contains the required Python packages (`ultralytics`, `onnxruntime`, `opencv-python-headless`, `streamlit`, etc.).
* `packages.txt` includes required Linux system libraries (e.g., `libgl1`, `libglib2.0-0`) for OpenCV.
* Ensure `best.onnx` is present in the root directory (use Git LFS if the file exceeds GitHub's standard size limit).

## License

This project is released under the MIT License.
