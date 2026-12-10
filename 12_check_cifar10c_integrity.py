
import numpy as np
from pathlib import Path

DATA_DIR = Path("datasets/raw/CIFAR-10-C/CIFAR-10-C")

print("=" * 65)
print("CIFAR-10-C FILE INTEGRITY CHECK")
print("=" * 65)

all_ok = True

for file in sorted(DATA_DIR.glob("*.npy")):
    try:
        data = np.load(file, mmap_mode="r")

        expected_size = data.offset + data.nbytes
        actual_size = file.stat().st_size

        # Read the first and last records to check actual data access.
        first = data[0]
        last = data[-1]

        size_ok = actual_size == expected_size
        read_ok = first.size > 0 and last.size > 0

        status = "PASS" if size_ok and read_ok else "CHECK"

        if status != "PASS":
            all_ok = False

        print(
            f"{file.name:25} {status} "
            f"| File size: {actual_size:,} bytes"
        )

    except Exception as error:
        all_ok = False
        print(f"{file.name:25} ERROR: {error}")

# Check whether labels repeat across the five severity levels.
labels = np.load(DATA_DIR / "labels.npy", mmap_mode="r")

if labels.shape == (50000,):
    reference = labels[:10000]
    repeated = all(
        np.array_equal(reference, labels[i * 10000:(i + 1) * 10000])
        for i in range(1, 5)
    )
    print("\nLabels repeated across five severity blocks:", repeated)
else:
    print("\nLabels shape requires further inspection:", labels.shape)

print("\nOverall file check:", "PASS" if all_ok else "CHECK REQUIRED")
print("=" * 65)
