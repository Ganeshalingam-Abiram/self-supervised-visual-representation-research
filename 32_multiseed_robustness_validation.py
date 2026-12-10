
import os
import csv
import time
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models


# ============================================================
# EXPERIMENT 32
# MULTI-SEED ROBUSTNESS VALIDATION
# ============================================================

SEEDS = [11, 22, 33, 42, 55]
BATCH_SIZE = 128
NUM_WORKERS = 0
NUM_CLASSES = 10

PROJECT_ROOT = Path(".")
MULTISEED_ROOT = PROJECT_ROOT / "results" / "multi_seed_validation"

CIFAR10C_ROOT = (
    PROJECT_ROOT / "datasets" / "raw" /
    "CIFAR-10-C" / "CIFAR-10-C"
)

OUTPUT_DIR = MULTISEED_ROOT / "robustness_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_FILE = OUTPUT_DIR / "multiseed_robustness_results.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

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
    "saturate",
]

SEVERITIES = [1, 2, 3, 4, 5]


# ============================================================
# 1. REPRODUCIBILITY AND DEVICE
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


print("=" * 75)
print("EXPERIMENT 32: MULTI-SEED ROBUSTNESS VALIDATION")
print("=" * 75)

print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Seeds:", SEEDS)
print("Batch size:", BATCH_SIZE)
print("Corruptions:", len(CORRUPTIONS))
print("Severity levels:", len(SEVERITIES))


# ============================================================
# 2. MODEL ARCHITECTURE
# ============================================================

def create_resnet18():
    model = models.resnet18(weights=None)

    model.conv1 = nn.Conv2d(
        3, 64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )

    model.maxpool = nn.Identity()

    return model


def create_simclr_encoder():
    encoder = create_resnet18()
    encoder.fc = nn.Identity()
    return encoder


# ============================================================
# 3. LOAD SIMCLR MODEL
# ============================================================

def load_simclr_model(seed):

    print(f"\nLoading SimCLR model - Seed {seed}")

    encoder_path = (
        MULTISEED_ROOT /
        f"simclr_seed_{seed}" /
        "simclr_final.pth"
    )

    classifier_path = (
        MULTISEED_ROOT /
        "linear_evaluation" /
        f"seed_{seed}" /
        "best_linear_classifier.pth"
    )

    if not encoder_path.exists():
        raise FileNotFoundError(encoder_path)

    if not classifier_path.exists():
        raise FileNotFoundError(classifier_path)

    encoder_checkpoint = torch.load(
        encoder_path,
        map_location="cpu",
        weights_only=False
    )

    encoder = create_simclr_encoder()

    encoder_state = {
        key.replace("encoder.", "", 1): value
        for key, value in
        encoder_checkpoint["model_state_dict"].items()
        if key.startswith("encoder.")
    }

    if not encoder_state:
        raise RuntimeError(
            f"Encoder weights missing for seed {seed}"
        )

    encoder.load_state_dict(encoder_state, strict=True)

    classifier_checkpoint = torch.load(
        classifier_path,
        map_location="cpu",
        weights_only=False
    )

    classifier = nn.Linear(512, NUM_CLASSES)

    classifier.load_state_dict(
        classifier_checkpoint["classifier_state_dict"],
        strict=True
    )

    model = nn.Sequential(encoder, classifier)

    model = model.to(DEVICE)
    model.eval()

    print("SimCLR encoder loaded.")
    print("SimCLR linear classifier loaded.")

    return model


# ============================================================
# 4. LOAD SUPERVISED MODEL
# ============================================================

def load_supervised_model(seed):

    print(f"\nLoading supervised model - Seed {seed}")

    checkpoint_path = (
        MULTISEED_ROOT /
        "supervised_data_efficiency" /
        "checkpoints" /
        f"seed_{seed}_fraction_100.pth"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    model = create_resnet18()

    model.fc = nn.Linear(512, NUM_CLASSES)

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()

    print("Supervised ResNet-18 loaded.")

    return model


# ============================================================
# 5. MODEL EVALUATION FOR TENSOR DATA
# ============================================================

@torch.no_grad()
def evaluate_tensor_loader(model, loader):

    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return 100.0 * correct / total


# ============================================================
# 6. CLEAN CIFAR-10 TEST DATA
# ============================================================

print("\nPreparing clean CIFAR-10 test dataset...")

clean_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

clean_dataset = datasets.CIFAR10(
    root="./datasets/raw",
    train=False,
    download=False,
    transform=clean_transform
)

clean_loader = DataLoader(
    clean_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

print("Clean test images:", len(clean_dataset))


# ============================================================
# 7. VERIFY CIFAR-10-C DATA
# ============================================================

print("\nVerifying CIFAR-10-C files...")

labels_path = CIFAR10C_ROOT / "labels.npy"

if not labels_path.exists():
    raise FileNotFoundError(labels_path)

cifar10c_labels = np.load(labels_path)

if len(cifar10c_labels) != 50000:
    raise ValueError(
        "Unexpected CIFAR-10-C label count."
    )

for corruption in CORRUPTIONS:

    path = CIFAR10C_ROOT / f"{corruption}.npy"

    if not path.exists():
        raise FileNotFoundError(path)

    array = np.load(path, mmap_mode="r")

    if array.shape != (50000, 32, 32, 3):
        raise ValueError(
            f"Unexpected array shape: {corruption}: {array.shape}"
        )

print("All 19 corruption files verified.")


# ============================================================
# 8. CIFAR-10-C EVALUATION
# ============================================================

@torch.no_grad()
def evaluate_corruption(model, corruption, severity):

    array_path = CIFAR10C_ROOT / f"{corruption}.npy"

    corrupted_images = np.load(
        array_path,
        mmap_mode="r"
    )

    start = (severity - 1) * 10000
    end = severity * 10000

    correct = 0
    total = 0

    for batch_start in range(start, end, BATCH_SIZE):

        batch_end = min(
            batch_start + BATCH_SIZE,
            end
        )

        # Copy avoids negative-stride and read-only array issues.
        batch = np.array(
            corrupted_images[batch_start:batch_end],
            copy=True
        )

        labels = torch.as_tensor(
            cifar10c_labels[batch_start:batch_end].copy(),
            dtype=torch.long
        )

        images = torch.from_numpy(batch)

        images = images.permute(0, 3, 1, 2)
        images = images.to(
            device=DEVICE,
            dtype=torch.float32
        )

        images = images / 255.0

        mean = torch.tensor(
            MEAN, device=DEVICE
        ).view(1, 3, 1, 1)

        std = torch.tensor(
            STD, device=DEVICE
        ).view(1, 3, 1, 1)

        images = (images - mean) / std

        labels = labels.to(DEVICE)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    return 100.0 * correct / total


# ============================================================
# 9. RESULT FILE INITIALIZATION
# ============================================================

columns = [
    "model_type",
    "seed",
    "condition",
    "corruption",
    "severity",
    "accuracy",
    "correct",
    "total"
]

pd.DataFrame(columns=columns).to_csv(
    RESULTS_FILE,
    index=False
)


def save_result(
    model_type,
    seed,
    condition,
    corruption,
    severity,
    accuracy,
    total
):

    row = {
        "model_type": model_type,
        "seed": seed,
        "condition": condition,
        "corruption": corruption,
        "severity": severity,
        "accuracy": accuracy,
        "correct": round(accuracy * total / 100),
        "total": total
    }

    pd.DataFrame([row]).to_csv(
        RESULTS_FILE,
        mode="a",
        header=False,
        index=False
    )


# ============================================================
# 10. RUN ALL TEN MODELS
# ============================================================

start_time = time.time()

for model_type in ["SimCLR", "Supervised"]:

    print("\n" + "=" * 75)
    print("MODEL TYPE:", model_type)
    print("=" * 75)

    for seed in SEEDS:

        print("\n" + "-" * 65)
        print(f"{model_type} | Seed {seed}")
        print("-" * 65)

        set_seed(seed)

        if model_type == "SimCLR":
            model = load_simclr_model(seed)
        else:
            model = load_supervised_model(seed)

        # ----------------------------------------------------
        # CLEAN TEST ACCURACY
        # ----------------------------------------------------

        print("\nEvaluating clean CIFAR-10 test set...")

        clean_accuracy = evaluate_tensor_loader(
            model,
            clean_loader
        )

        print(
            f"Clean accuracy: {clean_accuracy:.2f}%"
        )

        save_result(
            model_type,
            seed,
            "clean",
            "clean",
            0,
            clean_accuracy,
            10000
        )

        # ----------------------------------------------------
        # CIFAR-10-C
        # ----------------------------------------------------

        for corruption in CORRUPTIONS:

            for severity in SEVERITIES:

                accuracy = evaluate_corruption(
                    model,
                    corruption,
                    severity
                )

                print(
                    f"{corruption:22s} "
                    f"Severity {severity}: "
                    f"{accuracy:.2f}%"
                )

                save_result(
                    model_type,
                    seed,
                    "corruption",
                    corruption,
                    severity,
                    accuracy,
                    10000
                )

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(
            f"\nCompleted {model_type}, seed {seed}"
        )


# ============================================================
# 11. CREATE SUMMARY TABLES
# ============================================================

print("\nCreating statistical summaries...")

results = pd.read_csv(RESULTS_FILE)

# Per-seed overall results
seed_summaries = []

for (model_type, seed), group in results.groupby(
    ["model_type", "seed"]
):

    clean_accuracy = group.loc[
        group["condition"] == "clean",
        "accuracy"
    ].iloc[0]

    corruption_values = group.loc[
        group["condition"] == "corruption",
        "accuracy"
    ]

    mean_corruption = corruption_values.mean()

    seed_summaries.append({
        "model_type": model_type,
        "seed": seed,
        "clean_accuracy": clean_accuracy,
        "mean_corruption_accuracy": mean_corruption,
        "accuracy_drop": clean_accuracy - mean_corruption
    })

per_seed = pd.DataFrame(seed_summaries)

per_seed.to_csv(
    OUTPUT_DIR / "per_seed_overall_summary.csv",
    index=False
)


# Overall mean and standard deviation across seeds
overall_summary = per_seed.groupby(
    "model_type"
).agg(
    clean_accuracy_mean=("clean_accuracy", "mean"),
    clean_accuracy_sd=("clean_accuracy", "std"),
    mean_corruption_accuracy_mean=(
        "mean_corruption_accuracy", "mean"
    ),
    mean_corruption_accuracy_sd=(
        "mean_corruption_accuracy", "std"
    ),
    accuracy_drop_mean=("accuracy_drop", "mean"),
    accuracy_drop_sd=("accuracy_drop", "std")
).reset_index()

overall_summary.to_csv(
    OUTPUT_DIR / "overall_model_summary.csv",
    index=False
)


# Per-seed severity averages, then mean and SD across seeds
severity_per_seed = results[
    results["condition"] == "corruption"
].groupby(
    ["model_type", "seed", "severity"]
)["accuracy"].mean().reset_index()

severity_summary = severity_per_seed.groupby(
    ["model_type", "severity"]
)["accuracy"].agg(
    ["mean", "std"]
).reset_index()

severity_summary.to_csv(
    OUTPUT_DIR / "severity_summary.csv",
    index=False
)


# Per-seed corruption averages, then mean and SD across seeds
corruption_per_seed = results[
    results["condition"] == "corruption"
].groupby(
    ["model_type", "seed", "corruption"]
)["accuracy"].mean().reset_index()

corruption_summary = corruption_per_seed.groupby(
    ["model_type", "corruption"]
)["accuracy"].agg(
    ["mean", "std"]
).reset_index()

corruption_summary.to_csv(
    OUTPUT_DIR / "corruption_summary.csv",
    index=False
)


# ============================================================
# 12. FINAL REPORT
# ============================================================

elapsed_minutes = (time.time() - start_time) / 60

report_path = OUTPUT_DIR / "experiment_32_summary.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write(
        "EXPERIMENT 32: MULTI-SEED ROBUSTNESS VALIDATION\n"
    )

    file.write("=" * 65 + "\n\n")

    file.write(f"Seeds: {SEEDS}\n")
    file.write(f"Corruption types: {len(CORRUPTIONS)}\n")
    file.write(f"Severity levels: {len(SEVERITIES)}\n")
    file.write("Corruption conditions per model: 95\n")
    file.write("Clean test images per model: 10000\n\n")

    file.write("OVERALL MODEL SUMMARY\n")
    file.write(overall_summary.to_string(index=False))

    file.write("\n\nPER-SEED RESULTS\n")
    file.write(per_seed.to_string(index=False))

    file.write(
        "\n\nIMPORTANT METHODOLOGICAL NOTES\n"
    )

    file.write(
        "- Mean corruption accuracy is the arithmetic mean "
        "of 95 corruption-severity accuracies.\n"
    )

    file.write(
        "- It is not official CIFAR-10-C mCE.\n"
    )

    file.write(
        "- Standard deviations are calculated across five seeds.\n"
    )

    file.write(
        "- SimCLR uses unlabeled CIFAR-10 pretraining and "
        "validation-selected linear classifiers.\n"
    )

    file.write(
        "- Supervised models use full-data supervised training "
        "checkpoints from Experiment 29.\n"
    )

    file.write(
        "- The two model training protocols are not identical.\n"
    )

    file.write(
        f"\nRuntime: {elapsed_minutes:.2f} minutes\n"
    )


# ============================================================
# 13. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 75)
print("EXPERIMENT 32 COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nOVERALL MODEL SUMMARY")
print(overall_summary.to_string(index=False))

print("\nPER-SEED RESULTS")
print(per_seed.to_string(index=False))

print("\nOUTPUT FILES:")
print("1.", RESULTS_FILE)
print("2.", OUTPUT_DIR / "per_seed_overall_summary.csv")
print("3.", OUTPUT_DIR / "overall_model_summary.csv")
print("4.", OUTPUT_DIR / "severity_summary.csv")
print("5.", OUTPUT_DIR / "corruption_summary.csv")
print("6.", report_path)

print(f"\nTotal runtime: {elapsed_minutes:.2f} minutes")

print("\nEXPERIMENT 32 FINISHED.")
