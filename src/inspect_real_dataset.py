from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


TRAIN_DIR = Path("src/data/real/raw/NEU-DET/train/images")
VAL_DIR = Path("src/data/real/raw/NEU-DET/validation/images")


def get_image_paths(data_dir: Path) -> list[Path]:
    image_paths = []

    for class_dir in data_dir.iterdir():
        if class_dir.is_dir():
            image_paths.extend(class_dir.glob("*.*"))

    return image_paths


def print_class_counts(data_dir: Path, split_name: str) -> None:
    print(f"\n=== {split_name} class counts ===")

    for class_dir in sorted(data_dir.iterdir()):
        if class_dir.is_dir():
            num_images = sum(1 for _ in class_dir.glob("*.*"))
            print(f"{class_dir.name}: {num_images}")


def inspect_image_sizes(data_dir: Path, split_name: str) -> None:
    image_paths = get_image_paths(data_dir)
    sizes = []

    for image_path in image_paths:
        with Image.open(image_path) as image:
            sizes.append(image.size)

    size_counts = Counter(sizes)

    print(f"\n=== {split_name} image sizes ===")
    for size, count in size_counts.items():
        print(f"{size}: {count} images")


def inspect_intensity_stats(data_dir: Path, split_name: str) -> None:
    print(f"\n=== {split_name} intensity statistics ===")

    for class_dir in sorted(data_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        means = []
        stds = []

        for image_path in class_dir.glob("*.*"):
            with Image.open(image_path) as image:
                image_array = np.array(image.convert("L"))

            means.append(image_array.mean())
            stds.append(image_array.std())

        print(
            f"{class_dir.name}: "
            f"mean={np.mean(means):.2f}, "
            f"std={np.mean(stds):.2f}"
        )


def plot_class_counts(data_dir: Path, split_name: str) -> None:
    class_names = []
    counts = []

    for class_dir in sorted(data_dir.iterdir()):
        if class_dir.is_dir():
            class_names.append(class_dir.name)
            counts.append(sum(1 for _ in class_dir.glob("*.*")))

    plt.figure(figsize=(10, 4))
    plt.bar(class_names, counts)
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Number of images")
    plt.title(f"{split_name} Class Distribution")
    plt.tight_layout()

    output_path = f"{split_name.lower()}_class_counts.png"
    plt.savefig(output_path)
    plt.close()

    print(f"Saved {output_path}")


if __name__ == "__main__":
    print_class_counts(TRAIN_DIR, "Train")
    print_class_counts(VAL_DIR, "Validation")

    inspect_image_sizes(TRAIN_DIR, "Train")
    inspect_image_sizes(VAL_DIR, "Validation")

    inspect_intensity_stats(TRAIN_DIR, "Train")
    inspect_intensity_stats(VAL_DIR, "Validation")

    plot_class_counts(TRAIN_DIR, "Train")
    plot_class_counts(VAL_DIR, "Validation")