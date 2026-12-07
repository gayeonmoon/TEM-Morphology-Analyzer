
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import argparse


def analyze_tem(image_path):
    image = np.array(
        Image.open(image_path).convert("L"),
        dtype=float
    )

    # Calculate 2D FFT
    fft = np.fft.fft2(image - image.mean())
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.log1p(np.abs(fft_shift))

    # Visualize results
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original TEM Image")
    axes[0].axis("off")

    axes[1].imshow(magnitude, cmap="gray")
    axes[1].set_title("2D FFT")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path")
    args = parser.parse_args()
    analyze_tem(args.image_path)
