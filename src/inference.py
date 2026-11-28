import time
import cv2
import numpy as np
from ultralytics import YOLO

from configs.config import DEFAULT_CONF, DEFAULT_CROP_PAD, MODEL_ONNX_PATH, format_class_name


def load_detector(model_path: str = str(MODEL_ONNX_PATH)) -> YOLO:
    """Load the exported ONNX YOLO model for inference."""
    return YOLO(model_path, task="detect")


def inspect_board(
    model: YOLO,
    img_rgb: np.ndarray,
    conf: float = DEFAULT_CONF,
    pad: int = DEFAULT_CROP_PAD,
) -> dict:
    """Run defect detection on an RGB PCB image and return annotated output and crops."""
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    t0 = time.perf_counter()
    results = model.predict(img_bgr, conf=conf, verbose=False)[0]
    inference_ms = (time.perf_counter() - t0) * 1000

    annotated_rgb = cv2.cvtColor(results.plot(), cv2.COLOR_BGR2RGB)
    h, w, _ = img_rgb.shape
    detections = []

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls_name = format_class_name(model.names[int(box.cls[0])])
        score = float(box.conf[0])
        crop = img_rgb[
            max(0, y1 - pad):min(h, y2 + pad),
            max(0, x1 - pad):min(w, x2 + pad),
        ]
        detections.append({
            "label": cls_name,
            "confidence": score,
            "bbox": (x1, y1, x2, y2),
            "crop": crop,
        })

    return {
        "annotated_rgb": annotated_rgb,
        "detections": detections,
        "inference_ms": inference_ms,
    }