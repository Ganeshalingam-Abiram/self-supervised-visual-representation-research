
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path

# ============================================================
# SIMCLR ROBUSTNESS EVALUATION ON CIFAR-10-C
# ============================================================

BATCH_SIZE = 128
NUM_CLASSES = 10
NUM_SEVERITIES = 5
IMAGES_PER_SEVERITY = 10000

DATA_DIR = Path("datasets/raw")
CORRUPTION_DIR = DATA_DIR / "CIFAR-10-C" / "CIFAR-10-C"

SIMCLR_CHECKPOINT = Path(
    "results/checkpoints/simclr_full_final.pth"
)

CLASSIFIER_CHECKPOINT = Path(
    "results/checkpoints/simclr_linear_classifier.pth"
)

RESULTS_DIR = Path("results")

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

CORRUPTIONS = [
    "brightness",
    "contrast",
    "defocus_blur",
    "elastic_transform",
    "fog",
    "frost",
    "gaussian_blur",
    "gaussian_noise",
    "glass_blur",
    "impulse_noise",
    "jpeg_compression",
    "motion_blur",
    "pixelate",
    "saturate",
    "shot_noise",
    "snow",
    "spatter",
    "speckle_noise",
    "zoom_blur"
]

RESULTS_DIR.mkdir(exist_ok=True)
(RESULTS_DIR / "checkpoints").mkdir(exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("SIMCLR ROBUSTNESS EVALUATION - CIFAR-10-C")
print("=" * 65)

print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# ------------------------------------------------------------
# 1. CHECK REQUIRED FILES
# ------------------------------------------------------------

required_files = [
    SIMCLR_CHECKPOINT,
    CLASSIFIER_CHECKPOINT,
    CORRUPTION_DIR / "labels.npy"
]

for file in required_files:
    if not file.exists():
        raise FileNotFoundError(
            f"Required file not found: {file}"
        )

for corruption in CORRUPTIONS:
    file = CORRUPTION_DIR / f"{corruption}.npy"

    if not file.exists():
        raise FileNotFoundError(
            f"Corruption file not found: {file}"
        )

print("\nAll required files found.")

# ------------------------------------------------------------
# 2. CREATE RESNET-18 ENCODER
# ------------------------------------------------------------

encoder = models.resnet18(weights=None)

encoder.conv1 = nn.Conv2d(
    3, 64, kernel_size=3, stride=1,
    padding=1, bias=False
)

encoder.maxpool = nn.Identity()
encoder.fc = nn.Identity()

# ------------------------------------------------------------
# 3. LOAD SIMCLR ENCODER
# ------------------------------------------------------------

simclr_checkpoint = torch.load(
    SIMCLR_CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

state_dict = simclr_checkpoint["model_state_dict"]

encoder_state = {
    key.replace("encoder.", "", 1): value
    for key, value in state_dict.items()
    if key.startswith("encoder.")
}

if not encoder_state:
    raise RuntimeError("SimCLR encoder weights not found.")

encoder.load_state_dict(encoder_state, strict=True)

encoder = encoder.to(device)
encoder.eval()

for parameter in encoder.parameters():
    parameter.requires_grad = False

print("SimCLR encoder loaded successfully.")

# ------------------------------------------------------------
# 4. LOAD TRAINED LINEAR CLASSIFIER
# ------------------------------------------------------------

classifier_checkpoint = torch.load(
    CLASSIFIER_CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

classifier = nn.Linear(512, NUM_CLASSES)

classifier.load_state_dict(
    classifier_checkpoint["classifier_state_dict"],
    strict=True
)

classifier = classifier.to(device)
classifier.eval()

print("Linear classifier loaded successfully.")

# ------------------------------------------------------------
# 5. DEFINE IMAGE PREPROCESSING
# ------------------------------------------------------------

mean = torch.tensor(
    MEAN, device=device
).view(1, 3, 1, 1)

std = torch.tensor(
    STD, device=device
).view(1, 3, 1, 1)


def preprocess_images(images):
    images = torch.from_numpy(
        np.array(images, copy=True)
    )

    images = images.permute(0, 3, 1, 2)
    images = images.to(
        device=device,
        dtype=torch.float32
    )

    images = images / 255.0
    images = (images - mean) / std

    return images


# ------------------------------------------------------------
# 6. EVALUATION FUNCTION
# ------------------------------------------------------------

def evaluate_batches(image_array, label_array, description):

    correct = 0
    total = 0

    with torch.inference_mode():

        for start in tqdm(
            range(0, len(label_array), BATCH_SIZE),
            desc=description
        ):

            end = min(
                start + BATCH_SIZE,
                len(label_array)
            )

            images = preprocess_images(
                image_array[start:end]
            )

            labels = torch.as_tensor(
                np.array(label_array[start:end]),
                dtype=torch.long,
                device=device
            )

            features = encoder(images)
            outputs = classifier(features)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    return 100.0 * correct / total


# ------------------------------------------------------------
# 7. CLEAN CIFAR-10 BASELINE
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("CLEAN CIFAR-10 TEST EVALUATION")
print("=" * 65)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

clean_dataset = datasets.CIFAR10(
    root=str(DATA_DIR),
    train=False,
    download=False,
    transform=transform
)

clean_loader = DataLoader(
    clean_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

correct = 0
total = 0

with torch.inference_mode():

    for images, labels in tqdm(
        clean_loader,
        desc="Clean test evaluation"
    ):

        images = images.to(device)
        labels = labels.to(device)

        features = encoder(images)
        outputs = classifier(features)

        predictions = outputs.argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

clean_accuracy = 100.0 * correct / total

print(f"\nClean test accuracy: {clean_accuracy:.2f}%")

# ------------------------------------------------------------
# 8. LOAD CIFAR-10-C LABELS
# ------------------------------------------------------------

labels = np.load(
    CORRUPTION_DIR / "labels.npy",
    mmap_mode="r"
)

if labels.shape != (50000,):
    raise ValueError(
        f"Unexpected labels shape: {labels.shape}"
    )

# ------------------------------------------------------------
# 9. EVALUATE ALL CORRUPTIONS
# ------------------------------------------------------------

results = []

print("\n" + "=" * 65)
print("CIFAR-10-C CORRUPTION EVALUATION")
print("=" * 65)

for corruption in CORRUPTIONS:

    print(f"\nCorruption: {corruption}")

    corruption_file = (
        CORRUPTION_DIR / f"{corruption}.npy"
    )

    images = np.load(
        corruption_file,
        mmap_mode="r"
    )

    if images.shape != (50000, 32, 32, 3):
        raise ValueError(
            f"Unexpected shape for {corruption}: "
            f"{images.shape}"
        )

    for severity in range(1, NUM_SEVERITIES + 1):

        start = (
            severity - 1
        ) * IMAGES_PER_SEVERITY

        end = (
            severity
        ) * IMAGES_PER_SEVERITY

        severity_images = images[start:end]
        severity_labels = labels[start:end]

        accuracy = evaluate_batches(
            severity_images,
            severity_labels,
            f"{corruption} - Severity {severity}"
        )

        print(
            f"{corruption} | "
            f"Severity {severity} | "
            f"Accuracy: {accuracy:.2f}%"
        )

        results.append({
            "corruption": corruption,
            "severity": severity,
            "accuracy": accuracy
        })

    del images

# ------------------------------------------------------------
# 10. CALCULATE AGGREGATE RESULTS
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

mean_corruption_accuracy = (
    results_df["accuracy"].mean()
)

accuracy_drop = (
    clean_accuracy - mean_corruption_accuracy
)

print("\n" + "=" * 65)
print("FINAL ROBUSTNESS RESULTS")
print("=" * 65)

print(
    f"Clean accuracy: "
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

# ------------------------------------------------------------
# 11. SAVE RESULTS
# ------------------------------------------------------------

results_df.to_csv(
    RESULTS_DIR / "cifar10c_robustness_results.csv",
    index=False
)

summary = pd.DataFrame([{
    "clean_accuracy": clean_accuracy,
    "mean_corruption_accuracy": mean_corruption_accuracy,
    "accuracy_drop_percentage_points": accuracy_drop,
    "number_of_corruptions": len(CORRUPTIONS),
    "number_of_severities": NUM_SEVERITIES
}])

summary.to_csv(
    RESULTS_DIR / "cifar10c_robustness_summary.csv",
    index=False
)

print("\nResults saved successfully:")
print("1. results/cifar10c_robustness_results.csv")
print("2. results/cifar10c_robustness_summary.csv")

print("\nRobustness evaluation completed.")
print("=" * 65)
