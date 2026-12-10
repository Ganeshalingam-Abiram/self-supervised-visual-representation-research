
import os
import csv
import numpy as np
from torchvision import datasets

# ============================================================
# EXPERIMENT 25: GENERATE SHARED STRATIFIED SUBSETS
# ============================================================

DATA_DIR = "./datasets/raw"

OUTPUT_DIR = "./results/multi_seed_validation"

SEEDS = [11, 22, 33, 42, 55]

LABEL_FRACTIONS = {
    "1": 0.01,
    "10": 0.10,
    "25": 0.25,
    "100": 1.00,
}

NUM_CLASSES = 10
EXPECTED_TRAIN_IMAGES = 50000
EXPECTED_IMAGES_PER_CLASS = 5000

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 65)
print("EXPERIMENT 25: SHARED STRATIFIED SUBSET GENERATION")
print("=" * 65)

# ------------------------------------------------------------
# 1. LOAD CIFAR-10 TRAINING LABELS
# ------------------------------------------------------------

print("\nLoading CIFAR-10 training dataset...")

dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False
)

labels = np.asarray(dataset.targets)

if len(labels) != EXPECTED_TRAIN_IMAGES:
    raise ValueError(
        f"Expected {EXPECTED_TRAIN_IMAGES} images, "
        f"but found {len(labels)}."
    )

print("Total training images:", len(labels))

# Verify class distribution
for class_id in range(NUM_CLASSES):
    count = int(np.sum(labels == class_id))

    if count != EXPECTED_IMAGES_PER_CLASS:
        raise ValueError(
            f"Unexpected count for class {class_id}: {count}"
        )

print("All 10 classes contain 5,000 images.")

# ------------------------------------------------------------
# 2. GENERATE NESTED STRATIFIED SUBSETS
# ------------------------------------------------------------

all_subsets = {}
manifest_rows = []

for seed in SEEDS:

    print(f"\nGenerating subsets for seed {seed}...")

    rng = np.random.default_rng(seed)

    shuffled_class_indices = {}

    # Independently shuffle the indices within each class
    for class_id in range(NUM_CLASSES):

        class_indices = np.where(labels == class_id)[0]

        shuffled_class_indices[class_id] = rng.permutation(
            class_indices
        )

    previous_subset = None

    for fraction_name, fraction in LABEL_FRACTIONS.items():

        selected_indices = []

        for class_id in range(NUM_CLASSES):

            class_indices = shuffled_class_indices[class_id]

            images_per_class = int(
                EXPECTED_IMAGES_PER_CLASS * fraction
            )

            selected_indices.extend(
                class_indices[:images_per_class].tolist()
            )

        selected_indices = np.asarray(
            sorted(selected_indices),
            dtype=np.int64
        )

        # Verify expected total
        expected_total = int(
            EXPECTED_TRAIN_IMAGES * fraction
        )

        if len(selected_indices) != expected_total:
            raise ValueError(
                f"Incorrect subset size for seed {seed}, "
                f"fraction {fraction_name}%."
            )

        # Verify class balance
        class_counts = []

        for class_id in range(NUM_CLASSES):

            count = int(
                np.sum(labels[selected_indices] == class_id)
            )

            class_counts.append(count)

        if len(set(class_counts)) != 1:
            raise ValueError(
                f"Class imbalance detected for seed {seed}."
            )

        # Verify nested subsets
        if previous_subset is not None:

            if not np.isin(
                previous_subset,
                selected_indices
            ).all():

                raise ValueError(
                    f"Nested subset validation failed for seed {seed}."
                )

        previous_subset = selected_indices.copy()

        key = f"seed_{seed}_fraction_{fraction_name}"

        all_subsets[key] = selected_indices

        manifest_row = {
            "seed": seed,
            "label_fraction": f"{fraction_name}%",
            "total_images": len(selected_indices),
        }

        for class_id, count in enumerate(class_counts):
            manifest_row[f"class_{class_id}"] = count

        manifest_rows.append(manifest_row)

        print(
            f"  {fraction_name:>3}%: "
            f"{len(selected_indices):>6,} images | "
            f"{class_counts[0]} per class"
        )

# ------------------------------------------------------------
# 3. SAVE SHARED INDICES
# ------------------------------------------------------------

npz_path = os.path.join(
    OUTPUT_DIR,
    "shared_subsets.npz"
)

np.savez_compressed(
    npz_path,
    **all_subsets
)

print("\nShared subset file saved:")
print(npz_path)

# ------------------------------------------------------------
# 4. SAVE MANIFEST
# ------------------------------------------------------------

csv_path = os.path.join(
    OUTPUT_DIR,
    "subset_manifest.csv"
)

fieldnames = [
    "seed",
    "label_fraction",
    "total_images",
] + [
    f"class_{class_id}"
    for class_id in range(NUM_CLASSES)
]

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(manifest_rows)

print("Manifest saved:")
print(csv_path)

# ------------------------------------------------------------
# 5. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("SUBSET GENERATION COMPLETED SUCCESSFULLY")
print("=" * 65)

print("Seeds:", SEEDS)
print("Label fractions:", list(LABEL_FRACTIONS.keys()))
print("Total subset configurations:", len(all_subsets))
print("Expected configurations:", 20)

print("\nAll subsets are:")
print("1. Stratified across 10 classes.")
print("2. Nested within each seed.")
print("3. Reusable by both SimCLR and supervised experiments.")
print("4. Stored separately from previous experiments.")

print("\nOutput directory:", OUTPUT_DIR)
print("=" * 65)
