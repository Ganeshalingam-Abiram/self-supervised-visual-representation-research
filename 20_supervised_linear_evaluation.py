
# ================================================================
# EXPERIMENT 20: SUPERVISED RESNET-18 FROZEN FEATURE EVALUATION
# ================================================================
# Loads the trained supervised ResNet-18 encoder.
# Freezes the encoder and extracts 512-dimensional features.
# Trains only a new linear classifier.
# ================================================================

import os
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms, models


# -----------------------------
# 1. CONFIGURATION
# -----------------------------

SEED = 42
EPOCHS = 30
BATCH_SIZE = 256
LEARNING_RATE = 0.001

DATA_DIR = "./datasets/raw"

CHECKPOINT_PATH = (
    "./results/supervised_baseline/checkpoints/"
    "supervised_resnet18_best.pth"
)

OUTPUT_DIR = "./results/supervised_baseline/linear_evaluation"

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# 2. REPRODUCIBILITY
# -----------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# -----------------------------
# 3. DEVICE INFORMATION
# -----------------------------

print("=" * 70)
print("SUPERVISED RESNET-18 FROZEN FEATURE EVALUATION")
print("=" * 70)

print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)


# -----------------------------
# 4. LOAD CIFAR-10
# -----------------------------

print("\nLoading CIFAR-10...")

cifar_mean = (0.4914, 0.4822, 0.4465)
cifar_std = (0.2470, 0.2435, 0.2616)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(cifar_mean, cifar_std)
])

train_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False,
    transform=transform
)

test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=False,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

print("Training images:", len(train_dataset))
print("Test images:", len(test_dataset))


# -----------------------------
# 5. BUILD RESNET-18
# -----------------------------

print("\nBuilding ResNet-18...")

model = models.resnet18(
    weights=None,
    num_classes=10
)

# CIFAR-10 architecture modifications
model.conv1 = nn.Conv2d(
    3, 64,
    kernel_size=3,
    stride=1,
    padding=1,
    bias=False
)

model.maxpool = nn.Identity()


# -----------------------------
# 6. LOAD TRAINED CHECKPOINT
# -----------------------------

print("\nLoading supervised checkpoint...")

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

# Support common checkpoint formats
if isinstance(checkpoint, dict):
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint
else:
    raise ValueError("Unsupported checkpoint format.")

# Remove DataParallel prefix if present
clean_state_dict = {}

for key, value in state_dict.items():
    new_key = key.replace("module.", "", 1) if key.startswith("module.") else key
    clean_state_dict[new_key] = value

model.load_state_dict(clean_state_dict, strict=True)

print("Checkpoint loaded successfully.")

# Remove the original supervised classification head
model.fc = nn.Identity()

model = model.to(DEVICE)
model.eval()

# Freeze all encoder parameters
for parameter in model.parameters():
    parameter.requires_grad = False

print("Encoder output dimension: 512")
print("Encoder parameters frozen.")


# -----------------------------
# 7. EXTRACT FEATURES
# -----------------------------

def extract_features(model, loader, device):

    all_features = []
    all_labels = []

    model.eval()

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device, non_blocking=True)

            features = model(images)

            all_features.append(features.cpu())
            all_labels.append(labels)

    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)

    return features, labels


print("\nExtracting training features...")

train_features, train_labels = extract_features(
    model,
    train_loader,
    DEVICE
)

print("Training features:", tuple(train_features.shape))

print("\nExtracting test features...")

test_features, test_labels = extract_features(
    model,
    test_loader,
    DEVICE
)

print("Test features:", tuple(test_features.shape))


# -----------------------------
# 8. CREATE FEATURE DATALOADERS
# -----------------------------

feature_train_dataset = TensorDataset(
    train_features,
    train_labels
)

feature_test_dataset = TensorDataset(
    test_features,
    test_labels
)

feature_train_loader = DataLoader(
    feature_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

feature_test_loader = DataLoader(
    feature_test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# -----------------------------
# 9. CREATE LINEAR CLASSIFIER
# -----------------------------

print("\nBuilding linear classifier...")

classifier = nn.Linear(512, 10).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    classifier.parameters(),
    lr=LEARNING_RATE
)


# -----------------------------
# 10. TRAIN LINEAR CLASSIFIER
# -----------------------------

print("\nStarting linear evaluation...")
print("=" * 70)

history = []

best_accuracy = 0.0

for epoch in range(EPOCHS):

    classifier.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for features, labels in feature_train_loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = classifier(features)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / total
    train_accuracy = 100.0 * correct / total

    # -------------------------
    # TEST EVALUATION
    # -------------------------

    classifier.eval()

    test_loss_total = 0.0
    test_correct = 0
    test_total = 0

    with torch.no_grad():

        for features, labels in feature_test_loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = classifier(features)

            loss = criterion(outputs, labels)

            test_loss_total += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            test_correct += (
                predictions == labels
            ).sum().item()

            test_total += labels.size(0)

    test_loss = test_loss_total / test_total
    test_accuracy = 100.0 * test_correct / test_total

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy
    })

    print(
        f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.2f}% "
        f"Test Loss: {test_loss:.4f} "
        f"Test Acc: {test_accuracy:.2f}%"
    )

    if test_accuracy > best_accuracy:

        best_accuracy = test_accuracy

        torch.save(
            {
                "classifier_state_dict": classifier.state_dict(),
                "best_test_accuracy": best_accuracy,
                "seed": SEED,
                "epochs": EPOCHS,
                "encoder_checkpoint": CHECKPOINT_PATH
            },
            os.path.join(
                OUTPUT_DIR,
                "supervised_linear_classifier_best.pth"
            )
        )


# -----------------------------
# 11. SAVE RESULTS
# -----------------------------

history_df = pd.DataFrame(history)

history_path = os.path.join(
    OUTPUT_DIR,
    "supervised_linear_evaluation_history.csv"
)

history_df.to_csv(history_path, index=False)

final_accuracy = history[-1]["test_accuracy"]

summary = pd.DataFrame([{
    "method": "Supervised ResNet-18 Frozen Encoder",
    "best_test_accuracy": best_accuracy,
    "final_test_accuracy": final_accuracy,
    "epochs": EPOCHS,
    "seed": SEED
}])

summary_path = os.path.join(
    OUTPUT_DIR,
    "supervised_linear_evaluation_summary.csv"
)

summary.to_csv(summary_path, index=False)


# -----------------------------
# 12. FINAL OUTPUT
# -----------------------------

print("\n" + "=" * 70)
print("SUPERVISED LINEAR EVALUATION COMPLETED")
print("=" * 70)

print(f"Best test accuracy: {best_accuracy:.2f}%")
print(f"Final test accuracy: {final_accuracy:.2f}%")

print("\nSaved files:")
print(
    os.path.join(
        OUTPUT_DIR,
        "supervised_linear_classifier_best.pth"
    )
)
print(history_path)
print(summary_path)

print("\nEncoder: Frozen")
print("Classifier: Trained")
print("Feature dimension: 512")

print("=" * 70)
