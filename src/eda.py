import os
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

from configs.config import (
    DATA_YAML_PATH,
    TRAIN_IMAGES_DIR,
    TRAIN_LABELS_DIR,
    VAL_IMAGES_DIR,
    VAL_LABELS_DIR,
)


def count_files(image_dir: Path, label_dir: Path):
    """Count and return image and label filenames in the given directories."""
    images = [
        f for f in os.listdir(image_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    labels = [
        f for f in os.listdir(label_dir)
        if f.lower().endswith(".txt")
    ]
    print(f"Directory: {image_dir.name} | Images: {len(images)} | Labels: {len(labels)}")
    return images, labels


def load_class_names(yaml_path: Path) -> list:
    """Load class names from YOLO data.yaml."""
    with open(yaml_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return data["names"]


def get_class_distribution(label_dir: Path, class_names: list) -> pd.DataFrame:
    """Calculate object count per class from YOLO label files."""
    class_counts = {}

    for filename in os.listdir(label_dir):
        if not filename.endswith(".txt"):
            continue
        file_path = os.path.join(label_dir, filename)
        with open(file_path, "r", encoding="utf-8") as file:
            for line in file:
                parts = line.split()
                if len(parts) != 5:
                    continue
                class_id = int(parts[0])
                class_counts[class_id] = class_counts.get(class_id, 0) + 1

    distribution = pd.DataFrame({
        "Class": [class_names[i] for i in class_counts.keys()],
        "Count": list(class_counts.values()),
    })
    return distribution.sort_values("Count", ascending=False).reset_index(drop=True)


def plot_class_distribution(distribution: pd.DataFrame, title: str):
    """Plot bar chart for class distribution."""
    plt.figure(figsize=(10, 5))
    sns.barplot(data=distribution, x="Class", y="Count")
    plt.title(title)
    plt.xlabel("Class")
    plt.ylabel("Number of Objects")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_percentage_comparison(train_dist: pd.DataFrame, val_dist: pd.DataFrame):
    """Compare train vs validation class percentages side by side."""
    train_df = train_dist.copy()
    val_df = val_dist.copy()
    train_df["Dataset"] = "Train"
    val_df["Dataset"] = "Validation"

    comparison = pd.concat([train_df, val_df], ignore_index=True)
    comparison["Percentage"] = comparison.groupby("Dataset")["Count"].transform(
        lambda x: x / x.sum() * 100
    )

    plt.figure(figsize=(12, 6))
    sns.barplot(data=comparison, x="Class", y="Percentage", hue="Dataset")
    plt.title("Train vs Validation Class Percentage")
    plt.ylabel("Percentage (%)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def draw_boxes(image: np.ndarray, label_path: str, class_names: list) -> np.ndarray:
    """Draw YOLO bounding boxes and class labels on an image."""
    h, w = image.shape[:2]
    if not os.path.exists(label_path):
        return image

    with open(label_path, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            x_center, y_center, box_w, box_h = map(float, parts[1:])

            x_center *= w
            y_center *= h
            box_w *= w
            box_h *= h

            x1 = int(x_center - box_w / 2)
            y1 = int(y_center - box_h / 2)
            x2 = int(x_center + box_w / 2)
            y2 = int(y_center + box_h / 2)

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                image,
                class_names[class_id],
                (x1, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
    return image


def compare_random_images(
    image_dir: Path,
    label_dir: Path,
    image_files: list,
    class_names: list,
    num_images: int = 6,
    seed: int = 42,
):
    """Display random original images side by side with their ground truth boxes."""
    random.seed(seed)
    sampled = random.sample(image_files, min(num_images, len(image_files)))

    fig, axes = plt.subplots(len(sampled), 2, figsize=(14, 5 * len(sampled)))
    if len(sampled) == 1:
        axes = np.array([axes])

    for i, image_name in enumerate(sampled):
        image_path = os.path.join(image_dir, image_name)
        original = cv2.imread(image_path)
        if original is None:
            continue

        label_name = os.path.splitext(image_name)[0] + ".txt"
        label_path = os.path.join(label_dir, label_name)
        detected = draw_boxes(original.copy(), label_path, class_names)

        original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        detected_rgb = cv2.cvtColor(detected, cv2.COLOR_BGR2RGB)

        axes[i, 0].imshow(original_rgb)
        axes[i, 0].set_title(f"Original - {image_name}")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(detected_rgb)
        axes[i, 1].set_title("With Bounding Boxes")
        axes[i, 1].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    class_names = load_class_names(DATA_YAML_PATH)
    print(f"Classes ({len(class_names)}): {class_names}")

    train_imgs, _ = count_files(TRAIN_IMAGES_DIR, TRAIN_LABELS_DIR)
    val_imgs, _ = count_files(VAL_IMAGES_DIR, VAL_LABELS_DIR)

    train_dist = get_class_distribution(TRAIN_LABELS_DIR, class_names)
    val_dist = get_class_distribution(VAL_LABELS_DIR, class_names)

    plot_class_distribution(train_dist, "Train Class Distribution")
    plot_class_distribution(val_dist, "Validation Class Distribution")
    plot_percentage_comparison(train_dist, val_dist)
    compare_random_images(TRAIN_IMAGES_DIR, TRAIN_LABELS_DIR, train_imgs, class_names)