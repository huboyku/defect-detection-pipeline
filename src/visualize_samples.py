import random
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


DATA_DIR = Path("src/data/real/raw/NEU-DET/train/images")

CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]


def get_random_images(class_name: str, num_samples: int = 5) -> list[Path]:
    class_dir = DATA_DIR / class_name
    image_paths = list(class_dir.glob("*.*"))

    num_samples = min(num_samples, len(image_paths))

    return random.sample(image_paths, num_samples)


def visualize_samples(num_samples: int = 5) -> None:
    fig, axes = plt.subplots(
        len(CLASSES),
        num_samples,
        figsize=(12, 10),
    )

    for row_idx, class_name in enumerate(CLASSES):
        image_paths = get_random_images(class_name, num_samples)
        print(row_idx, class_name)
        print(image_paths[0])
        for col_idx, image_path in enumerate(image_paths):
            image = Image.open(image_path).convert("L")

            axes[row_idx, col_idx].imshow(image, cmap="gray")
            axes[row_idx, col_idx].set_xticks([])
            axes[row_idx, col_idx].set_yticks([])
        display_name = (
            class_name
            .replace("_", " ")
            .replace("-", " ")
            .title()
        )

        axes[row_idx, 0].set_ylabel(
            display_name,
            rotation=0,
            labelpad=50,
            va="center",
            fontsize=10,
        )
        
    plt.subplots_adjust(left=0.15)
    plt.tight_layout()
    plt.savefig("real_sample_images.png")
    print("Saved visualization to real_sample_images.png")


if __name__ == "__main__":
    visualize_samples()