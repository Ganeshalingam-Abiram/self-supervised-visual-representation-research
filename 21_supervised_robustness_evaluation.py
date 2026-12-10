
"""
EXPERIMENT 21
SUPERVISED RESNET-18 ROBUSTNESS EVALUATION

Research project:
Evaluating Robust, Data-Efficient and Explainable Visual
Representations through Self-Supervised Learning

Evaluates:
- Clean CIFAR-10 test accuracy
- CIFAR-10-C: 19 corruption types
- Five corruption severity levels
- 950,000 corrupted images

This script does not train the model.
"""

import os
import csv
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = "."

CHECKPOINT_PATH = os.path.join(
    PROJECT_DIR,
    "results",
    "supervised_baseline",
    "checkpoints",
    "supervised_resnet18_best.pth"
)

CIFAR10_ROOT = os.path.join(
    PROJECT_DIR,
    "datasets",
    "raw"
)

CIFAR10C_DIR = os.path.join(
    PROJECT_DIR,
    "datasets",
    "raw",
    "CIFAR-10-C",
    "CIFAR-10-C"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "results",
    "supervised_baseline",
    "robustness"
)

BATCH_SIZE = 128
NUM_CLASSES = 10
NUM_WORKERS = 0

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

CORRUPTIONS = [
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
    "speckle_noise",
    "gaussian_blur",
    "spatter",
    "saturate"
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. DIRECTORY SETUP
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("EXPERIMENT 21: SUPERVISED ROBUSTNESS EVALUATION")
print("=" * 70)

print(f"Device: {DEVICE}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

print(f"Checkpoint: {CHECKPOINT_PATH}")
print(f"CIFAR-10-C directory: {CIFAR10C_DIR}")


# ============================================================
# 3. VERIFY INPUT FILES
# ============================================================

if not os.path.isfile(CHECKPOINT_PATH):
    raise FileNotFoundError(
        f"Model checkpoint not found:\n{CHECKPOINT_PATH}"
    )

if not os.path.isdir(CIFAR10C_DIR):
    raise FileNotFoundError(
        f"CIFAR-10-C directory not found:\n{CIFAR10C_DIR}"
    )

labels_path = os.path.join(CIFAR10C_DIR, "labels.npy")

if not os.path.isfile(labels_path):
    raise FileNotFoundError(
        f"CIFAR-10-C labels file not found:\n{labels_path}"
    )

missing_corruptions = [
    name for name in CORRUPTIONS
    if not os.path.isfile(
        os.path.join(CIFAR10C_DIR, name + ".npy")
    )
]

if missing_corruptions:
    raise FileNotFoundError(
        "Missing CIFAR-10-C corruption files:\n"
        + "\n".join(missing_corruptions)
    )

print("\nInput files verified successfully.")


# ============================================================
# 4. BUILD CIFAR-10 RESNET-18
# ============================================================

def build_model():

    model = models.resnet18(weights=None)

    # CIFAR-10 architecture adaptation
    model.conv1 = nn.Conv2d(
        3,
        64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )

    model.maxpool = nn.Identity()

    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )

    return model


# ============================================================
# 5. LOAD TRAINED SUPERVISED MODEL
# ============================================================

print("\nLoading supervised ResNet-18 checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

if "model_state_dict" not in checkpoint:
    raise KeyError(
        "Expected 'model_state_dict' in checkpoint."
    )

model = build_model()

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)
model.eval()

print("Supervised ResNet-18 loaded successfully.")


# ============================================================
# 6. DATA TRANSFORMATION
# ============================================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=CIFAR_MEAN,
        std=CIFAR_STD
    )
])


# ============================================================
# 7. EVALUATION FUNCTION
# ============================================================

@torch.no_grad()
def evaluate_tensor_batches(images, labels):

    total_correct = 0
    total_images = 0

    number_of_images = len(images)

    for start in range(
        0,
        number_of_images,
        BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            number_of_images
        )

        batch_images = images[start:end]
        batch_labels = labels[start:end]

        # Convert NHWC uint8 images to NCHW float tensors
        batch_images = torch.from_numpy(
            np.array(batch_images, copy=True)
        )

        batch_images = batch_images.permute(
            0, 3, 1, 2
        ).float() / 255.0

        mean = torch.tensor(
            CIFAR_MEAN
        ).view(1, 3, 1, 1)

        std = torch.tensor(
            CIFAR_STD
        ).view(1, 3, 1, 1)

        batch_images = (
            batch_images - mean
        ) / std

        batch_labels = torch.as_tensor(
            np.array(batch_labels, copy=True),
            dtype=torch.long
        )

        batch_images = batch_images.to(DEVICE)
        batch_labels = batch_labels.to(DEVICE)

        outputs = model(batch_images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        total_correct += (
            predictions == batch_labels
        ).sum().item()

        total_images += batch_labels.size(0)

    accuracy = (
        total_correct / total_images
    ) * 100.0

    return accuracy


# ============================================================
# 8. CLEAN CIFAR-10 TEST EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("STEP 1: CLEAN CIFAR-10 TEST EVALUATION")
print("=" * 70)

clean_dataset = datasets.CIFAR10(
    root=CIFAR10_ROOT,
    train=False,
    download=False,
    transform=transform
)

clean_loader = DataLoader(
    clean_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)


@torch.no_grad()
def evaluate_clean():

    correct = 0
    total = 0

    for images, labels in clean_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    return (correct / total) * 100.0


start_time = time.time()

clean_accuracy = evaluate_clean()

print(
    f"\nClean CIFAR-10 accuracy: "
    f"{clean_accuracy:.2f}%"
)


# ============================================================
# 9. LOAD CIFAR-10-C LABELS
# ============================================================

print("\nLoading CIFAR-10-C labels...")

cifar10c_labels = np.load(
    labels_path,
    mmap_mode="r"
)

if cifar10c_labels.shape[0] != 50000:
    raise ValueError(
        "Unexpected CIFAR-10-C label count: "
        f"{cifar10c_labels.shape}"
    )

print(
    f"CIFAR-10-C labels verified: "
    f"{cifar10c_labels.shape}"
)


# ============================================================
# 10. CIFAR-10-C ROBUSTNESS EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("STEP 2: CIFAR-10-C CORRUPTION EVALUATION")
print("=" * 70)

print("Corruption types:", len(CORRUPTIONS))
print("Severity levels: 5")
print("Images per severity: 10,000")
print("Total corrupted images: 950,000")

results = []

for corruption_index, corruption in enumerate(
    CORRUPTIONS,
    start=1
):

    print("\n" + "-" * 70)

    print(
        f"Corruption {corruption_index}/"
        f"{len(CORRUPTIONS)}: {corruption}"
    )

    corruption_path = os.path.join(
        CIFAR10C_DIR,
        corruption + ".npy"
    )

    corruption_data = np.load(
        corruption_path,
        mmap_mode="r"
    )

    if corruption_data.shape != (
        50000, 32, 32, 3
    ):
        raise ValueError(
            f"Unexpected shape for {corruption}: "
            f"{corruption_data.shape}"
        )

    for severity in range(1, 6):

        start_index = (
            severity - 1
        ) * 10000

        end_index = (
            severity
        ) * 10000

        images = corruption_data[
            start_index:end_index
        ]

        labels = cifar10c_labels[
            start_index:end_index
        ]

        accuracy = evaluate_tensor_batches(
            images,
            labels
        )

        result = {
            "corruption": corruption,
            "severity": severity,
            "accuracy": accuracy,
            "num_images": 10000
        }

        results.append(result)

        print(
            f"Severity {severity}: "
            f"Accuracy = {accuracy:.2f}%"
        )

    del corruption_data


# ============================================================
# 11. SAVE DETAILED RESULTS
# ============================================================

print("\nSaving detailed robustness results...")

results_df = pd.DataFrame(results)

detailed_path = os.path.join(
    OUTPUT_DIR,
    "supervised_cifar10c_robustness_results.csv"
)

results_df.to_csv(
    detailed_path,
    index=False
)


# ============================================================
# 12. SEVERITY SUMMARY
# ============================================================

severity_summary = (
    results_df.groupby("severity")["accuracy"]
    .agg(["mean", "std"])
    .reset_index()
)

severity_summary.columns = [
    "severity",
    "mean_accuracy",
    "std_accuracy"
]

severity_path = os.path.join(
    OUTPUT_DIR,
    "supervised_cifar10c_severity_summary.csv"
)

severity_summary.to_csv(
    severity_path,
    index=False
)


# ============================================================
# 13. CORRUPTION SUMMARY
# ============================================================

corruption_summary = (
    results_df.groupby("corruption")["accuracy"]
    .agg(["mean", "std"])
    .reset_index()
)

corruption_summary.columns = [
    "corruption",
    "mean_accuracy",
    "std_accuracy"
]

corruption_summary = (
    corruption_summary.sort_values(
        "mean_accuracy",
        ascending=False
    )
)

corruption_path = os.path.join(
    OUTPUT_DIR,
    "supervised_cifar10c_corruption_summary.csv"
)

corruption_summary.to_csv(
    corruption_path,
    index=False
)


# ============================================================
# 14. OVERALL ROBUSTNESS SUMMARY
# ============================================================

mean_corruption_accuracy = (
    results_df["accuracy"].mean()
)

accuracy_drop = (
    clean_accuracy - mean_corruption_accuracy
)

overall_summary = pd.DataFrame([{
    "clean_accuracy": clean_accuracy,
    "mean_corruption_accuracy": (
        mean_corruption_accuracy
    ),
    "clean_to_corruption_drop": accuracy_drop,
    "num_corruptions": len(CORRUPTIONS),
    "num_severity_levels": 5,
    "num_conditions": len(results_df),
    "num_corrupted_images": 950000
}])

overall_path = os.path.join(
    OUTPUT_DIR,
    "supervised_cifar10c_overall_summary.csv"
)

overall_summary.to_csv(
    overall_path,
    index=False
)


# ============================================================
# 15. FINAL REPORT
# ============================================================

elapsed_time = (
    time.time() - start_time
)

print("\n")
print("=" * 70)
print("EXPERIMENT 21 COMPLETED")
print("=" * 70)

print(
    f"Clean CIFAR-10 accuracy: "
    f"{clean_accuracy:.2f}%"
)

print(
    f"Mean corruption accuracy: "
    f"{mean_corruption_accuracy:.2f}%"
)

print(
    f"Clean-to-corruption accuracy drop: "
    f"{accuracy_drop:.2f} percentage points"
)

print(
    f"Corruption types evaluated: "
    f"{len(CORRUPTIONS)}"
)

print(
    f"Severity conditions evaluated: "
    f"{len(results_df)}"
)

print(
    "Corrupted images evaluated: 950,000"
)

print(
    f"Total execution time: "
    f"{elapsed_time / 60:.2f} minutes"
)

print("\nOutput files:")

print(detailed_path)
print(severity_path)
print(corruption_path)
print(overall_path)

print("\nIMPORTANT:")
print(
    "Mean corruption accuracy is the simple average "
    "of 95 corruption-severity conditions."
)

print(
    "It is NOT the official CIFAR-10-C mCE metric."
)

print(
    "\nExperiment 21 finished successfully."
)

print("=" * 70)
