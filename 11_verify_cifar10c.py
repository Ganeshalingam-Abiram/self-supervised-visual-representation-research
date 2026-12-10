
import numpy as np
from pathlib import Path

DATA_DIR = Path("datasets/raw/CIFAR-10-C/CIFAR-10-C")

print("=" * 60)
print("CIFAR-10-C DATASET VERIFICATION")
print("=" * 60)

files = sorted(DATA_DIR.glob("*.npy"))

for file in files:
    try:
        data = np.load(file, mmap_mode="r")
        print(
            f"{file.name:25} "
            f"Shape: {data.shape} "
            f"Dtype: {data.dtype}"
        )
    except Exception as error:
        print(f"ERROR: {file.name}: {error}")

print("=" * 60)
print("Verification completed.")
