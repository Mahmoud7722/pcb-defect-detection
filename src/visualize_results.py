import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

from configs.config import RUN_DIR


def show_image(run_dir: Path, filename: str, title: str, subtitle: str, figsize=(12, 7)):
    """Load and display a single evaluation chart."""
    path = os.path.join(run_dir, filename)
    img = cv2.imread(path)
    if img is None:
        print(f"Warning: could not read {path}")
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=figsize)
    plt.imshow(img_rgb)
    plt.title(f"{title}\n{subtitle}", fontsize=13, pad=12, fontweight="bold")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def show_gt_vs_predictions(run_dir: Path = RUN_DIR):
    """Display validation ground truth labels side by side with model predictions."""
    gt_path = os.path.join(run_dir, "val_batch0_labels.jpg")
    pred_path = os.path.join(run_dir, "val_batch0_pred.jpg")

    gt_img = cv2.cvtColor(cv2.imread(gt_path), cv2.COLOR_BGR2RGB)
    pred_img = cv2.cvtColor(cv2.imread(pred_path), cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    axes[0].imshow(gt_img)
    axes[0].set_title("Ground Truth (Actual Defects)", fontsize=14, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(pred_img)
    axes[1].set_title("Model Predictions (YOLO26m)", fontsize=14, fontweight="bold")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    charts = [
        ("labels.jpg", "Dataset Class & Bounding Box Distribution", "Visualizes defect balance and the small scale of PCB defects.", (12, 7)),
        ("results.png", "Training & Validation Progress", "Tracks loss reduction and mAP improvement across epochs.", (12, 7)),
        ("confusion_matrix_normalized.png", "Per-Class Accuracy (Normalized Confusion Matrix)", "Shows prediction accuracy per defect type and false positives/negatives.", (10, 8)),
        ("BoxF1_curve.png", "F1-Confidence Curve", "Helps select the optimal confidence threshold for deployment.", (12, 7)),
        ("BoxPR_curve.png", "Precision-Recall Curve", "Shows overall model strength (mAP@0.5) for each defect class.", (12, 7)),
    ]

    for filename, title, subtitle, size in charts:
        show_image(RUN_DIR, filename, title, subtitle, figsize=size)

    show_gt_vs_predictions(RUN_DIR)