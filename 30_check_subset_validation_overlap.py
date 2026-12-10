
import numpy as np
import torch
from torchvision import datasets

DATA_DIR = "./datasets/raw"
SUBSET_FILE = "./results/multi_seed_validation/shared_subsets.npz"

VALIDATION_SEED = 2026
VALIDATION_FRACTION = 0.10
SEEDS = [11, 22, 33, 42, 55]
FRACTIONS = ["1", "10", "25", "100"]

dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False
)

labels = np.asarray(dataset.targets)

rng = np.random.default_rng(VALIDATION_SEED)

train_indices = []
validation_indices = []

for class_id in range(10):
    class_indices = np.where(labels == class_id)[0]
    rng.shuffle(class_indices)

    validation_count = int(
        len(class_indices) * VALIDATION_FRACTION
    )

    validation_indices.extend(
        class_indices[:validation_count].tolist()
    )
    train_indices.extend(
        class_indices[validation_count:].tolist()
    )

validation_indices = np.asarray(validation_indices)
train_indices = np.asarray(train_indices)

print("=" * 65)
print("EXPERIMENT 30: VALIDATION OVERLAP CHECK")
print("=" * 65)

print("Classifier training pool:", len(train_indices))
print("Validation images:", len(validation_indices))

subsets = np.load(SUBSET_FILE)

total_overlaps = 0

for seed in SEEDS:
    for fraction in FRACTIONS:

        key = f"seed_{seed}_fraction_{fraction}"
        indices = subsets[key]

        overlap = np.intersect1d(
            indices,
            validation_indices
        )

        total_overlaps += len(overlap)

        print(
            f"Seed {seed:2d} | "
            f"{fraction:>3}% | "
            f"Subset: {len(indices):5d} | "
            f"Validation overlap: {len(overlap):5d}"
        )

print("-" * 65)
print("TOTAL VALIDATION OVERLAP:", total_overlaps)

if total_overlaps > 0:
    print("RESULT: OVERLAP EXISTS — must exclude validation indices.")
else:
    print("RESULT: NO VALIDATION OVERLAP.")
