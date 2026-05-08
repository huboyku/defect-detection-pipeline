from pathlib import Path

import cv2
import matplotlib.pyplot as plt


IMAGE_PATH = Path(
    "misclassified/improved_baseline/"
    "batch3_img12_true_inclusion_pred_pitted_surface.png"
)


def main() -> None:
    image = cv2.imread(str(IMAGE_PATH), cv2.IMREAD_GRAYSCALE)

    # CLAHE
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )
    clahe_image = clahe.apply(image)

    # Gaussian Blur + CLAHE
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    blur_clahe = clahe.apply(blurred)

    # Laplacian
    laplacian = cv2.Laplacian(image, cv2.CV_64F)
    laplacian = cv2.convertScaleAbs(laplacian)

    # Sobel X
    sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    sobel_x = cv2.convertScaleAbs(sobel_x)

    # Sobel Y
    sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    sobel_y = cv2.convertScaleAbs(sobel_y)

    images = [
        image,
        clahe_image,
        blur_clahe,
        laplacian,
        sobel_x,
        sobel_y,
    ]

    titles = [
        "Original",
        "CLAHE",
        "Blur + CLAHE",
        "Laplacian",
        "Sobel X",
        "Sobel Y",
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    for ax, img, title in zip(axes.flat, images, titles):
        ax.imshow(img, cmap="gray")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig("opencv_preprocessing_comparison.png")

    print("Saved opencv_preprocessing_comparison.png")


if __name__ == "__main__":
    main()