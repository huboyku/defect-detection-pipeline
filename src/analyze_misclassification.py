from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from model import SimpleCNN


DATA_DIR = Path("src/data/raw")
MODEL_PATH = Path("models/simple_cnn.pth")
OUTPUT_PATH = Path("misclassified_val_images.png")
SEED = 42


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
])

'''
dataset.= datasets.ImageFolder(DATA_DIR, transform=transform)

train_size = int(0.7 * len(dataset))
val_size = int(0.15 * len(dataset))
test_size = len(dataset) - train_size - val_size

generator = torch.Generator().manual_seed(SEED)

_, val_dataset, _ = random_split(
    dataset,
    [train_size, val_size, test_size],
    generator=generator,
)
'''

val_dataset = datasets.ImageFolder(
    "src/data/real/raw/NEU-DET/validation/images",
    transform=transform,
)

val_dataloader = DataLoader(val_dataset, batch_size=16, shuffle=False)

def collect_misclassified_examples(max_examples: int = 12):
    dataloader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    model = SimpleCNN()
    model.load_state_dict(torch.load(MODEL_PATH))
    model.eval()

    misclassified = []

    with torch.no_grad():
        for images, labels in dataloader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            for image, true_label, predicted_label in zip(images, labels, predictions):
                if true_label != predicted_label:
                    misclassified.append(
                        (image, true_label.item(), predicted_label.item())
                    )

                if len(misclassified) >= max_examples:
                    return misclassified

    return misclassified


def visualize_misclassified_examples(misclassified) -> None:
    if not misclassified:
        print("No misclassified examples found.")
        return

    num_examples = len(misclassified)

    fig, axes = plt.subplots(1, num_examples, figsize=(3 * num_examples, 3))

    if num_examples == 1:
        axes = [axes]

    for ax, (image, true_label, predicted_label) in zip(axes, misclassified):
        image = image.squeeze(0)

        ax.imshow(image, cmap="gray")
        ax.axis("off")
        ax.set_title(
            f"True: {val_dataset.classes[true_label]}\nPred: {val_dataset.classes[predicted_label]}",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH)
    print(f"Saved misclassified examples to {OUTPUT_PATH}")


if __name__ == "__main__":
    print("Class order:", val_dataset.classes)
    print("Class to index:", val_dataset.class_to_idx)

    misclassified = collect_misclassified_examples(max_examples=12)

    print(f"Found {len(misclassified)} misclassified validation examples.")

    visualize_misclassified_examples(misclassified)