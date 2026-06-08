import os

import numpy as np
import matplotlib.pyplot as plt

range_path = "/root/dufomap_data/extracted_data/range_1760360064_220472674.npy"
intensity_path = "/root/dufomap_data/extracted_data/intensity_1760360064_576344695.npy"

datasets = [
    ("Range", range_path),
    ("Intensity", intensity_path),
]


def load_and_clean(path):
    arr = np.load(path)
    print(f"{path}: {arr.shape} {arr.dtype}")
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


fig, axes = plt.subplots(len(datasets), 2, figsize=(12, 10))

for row, (label, path) in enumerate(datasets):
    arr = load_and_clean(path)

    zero_count = int(np.count_nonzero(arr == 0))
    print(f"{label} zero values: {zero_count}")

    image = axes[row, 0].imshow(arr, cmap="gray")
    fig.colorbar(image, ax=axes[row, 0])
    axes[row, 0].set_title(f"{label} heatmap ({os.path.basename(path)})")

    zero_count = int(np.count_nonzero(arr == 0))
    non_zero = arr[arr != 0].ravel()
    axes[row, 1].hist(non_zero, bins=100, color="slategray", edgecolor="black")
    axes[row, 1].set_title(f"{label} histogram (zero count: {zero_count})")
    axes[row, 1].set_xlabel("Value")
    axes[row, 1].set_ylabel("Count")

plt.tight_layout()
plt.show()
