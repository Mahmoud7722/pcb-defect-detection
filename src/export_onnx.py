import os
import shutil
from pathlib import Path
from ultralytics import YOLO

from configs.config import MODEL_PT_PATH, ONNX_OUTPUT_DIR


def export_model_to_onnx(
    src_pt: Path = MODEL_PT_PATH,
    out_dir: Path = ONNX_OUTPUT_DIR,
    simplify: bool = True,
) -> str:
    """Copy PyTorch weights to a writable directory and export to ONNX."""
    os.makedirs(out_dir, exist_ok=True)
    dst_pt = Path(out_dir) / "best.pt"
    shutil.copy(src_pt, dst_pt)

    model_pt = YOLO(str(dst_pt))
    onnx_path = model_pt.export(format="onnx", simplify=simplify)
    print(f"Exported to: {onnx_path}")
    return str(onnx_path)


if __name__ == "__main__":
    export_model_to_onnx()