from pathlib import Path

# Project base paths
BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "assets"
SAMPLES_DIR = BASE_DIR / "samples"

# Dataset paths (update if running locally instead of Kaggle)
DATASET_ROOT = Path("/kaggle/input/datasets/enisteper1/dataset-of-pcb-surface-defects-dspcbsd")
YOLO_DATA_DIR = DATASET_ROOT / "DsPCBSD+" / "Data_YOLO"
TRAIN_IMAGES_DIR = YOLO_DATA_DIR / "images" / "train"
VAL_IMAGES_DIR = YOLO_DATA_DIR / "images" / "val"
TRAIN_LABELS_DIR = YOLO_DATA_DIR / "labels" / "train"
VAL_LABELS_DIR = YOLO_DATA_DIR / "labels" / "val"
DATA_YAML_PATH = DATASET_ROOT / "DsPCBSD+" / "data.yaml"

# Model and training run paths
RUN_DIR = Path("/kaggle/input/datasets/mahmodelkholy/results-of-pcb-detection/results/yolo_runs/yolo26m_pcb")
MODEL_PT_PATH = RUN_DIR / "weights" / "best.pt"
ONNX_OUTPUT_DIR = BASE_DIR / "onnx_model"
MODEL_ONNX_PATH = BASE_DIR / "best.onnx"

# Default inference settings
DEFAULT_CONF = 0.30
DEFAULT_CROP_PAD = 25

# DsPCBSD+ class mapping: full descriptive name with official abbreviation
CLASS_LABELS = {
    "sh": "Short Circuit (SH)",
    "short": "Short Circuit (SH)",
    "short_circuit": "Short Circuit (SH)",
    "sp": "Spur (SP)",
    "spur": "Spur (SP)",
    "sc": "Spurious Copper (SC)",
    "spurious_copper": "Spurious Copper (SC)",
    "op": "Open Circuit (OP)",
    "open": "Open Circuit (OP)",
    "open_circuit": "Open Circuit (OP)",
    "mb": "Mouse Bite (MB)",
    "mouse_bite": "Mouse Bite (MB)",
    "hb": "Hole Breakout (HB)",
    "hole_breakout": "Hole Breakout (HB)",
    "cs": "Conductor Scratch (CS)",
    "conductor_scratch": "Conductor Scratch (CS)",
    "cfo": "Conductor Foreign Object (CFO)",
    "conductor_foreign_object": "Conductor Foreign Object (CFO)",
    "bmfo": "Base Material Foreign Object (BMFO)",
    "base_material_foreign_object": "Base Material Foreign Object (BMFO)",
    "mh": "Missing Hole (MH)",
    "missing_hole": "Missing Hole (MH)",
}


def format_class_name(raw_name: str) -> str:
    """Return full descriptive class name with abbreviation."""
    key = str(raw_name).strip().lower().replace(" ", "_").replace("-", "_")
    return CLASS_LABELS.get(key, str(raw_name).replace("_", " ").title())