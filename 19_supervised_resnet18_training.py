
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models


# ============================================================
# EXPERIMENT 19
# SUPERVISED RESNET-18 BASELINE TRAINING
# ============================================================

SEED = 42
EPOCHS = 50
BATCH_SIZE = 128
LEARNING_RATE = 0.1
WEIGHT_DECAY = 5e-4
NUM_WORKERS = 0

DATA_DIR = Path("./datasets/raw")

OUTPUT_DIR = Path(
    "./results/supervised_baseline"
)

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = True


# ============================================================
# 2. DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = DEVICE.type == "cuda"

print("=" * 70)
print("SUPERVISED RESNET-18 BASELINE TRAINING")
print("=" * 70)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)


# ============================================================
# 3. CIFAR-10 NORMALIZATION
# ============================================================

CIFAR_MEAN = (
    0.4914,
    0.4822,
    0.4465
)

CIFAR_STD = (
    0.2470,
    0.2435,
    0.2616
)


# ============================================================
# 4. DATA TRANSFORMS
# ============================================================

train_transform = transforms.Compose([

    transforms.RandomCrop(
        32,
        padding=4
    ),

    transforms.RandomHorizontalFlip(),

    transforms.ToTensor(),

    transforms.Normalize(
        CIFAR_MEAN,
        CIFAR_STD
    )

])


test_transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(
        CIFAR_MEAN,
        CIFAR_STD
    )

])


# ============================================================
# 5. LOAD CIFAR-10
# ============================================================

print("\nLoading CIFAR-10...")

train_dataset = datasets.CIFAR10(
    root=str(DATA_DIR),
    train=True,
    download=False,
    transform=train_transform
)

test_dataset = datasets.CIFAR10(
    root=str(DATA_DIR),
    train=False,
    download=False,
    transform=test_transform
)

print("Training images:", len(train_dataset))
print("Test images:", len(test_dataset))

class_names = train_dataset.classes

print("Classes:", class_names)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=USE_AMP
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=USE_AMP
)


# ============================================================
# 6. BUILD CIFAR-10 RESNET-18
# ============================================================

print("\nBuilding ResNet-18...")

model = models.resnet18(
    weights=None,
    num_classes=10
)

# CIFAR-10 uses 32x32 images.
# Replace the ImageNet 7x7 convolution.
model.conv1 = nn.Conv2d(
    3,
    64,
    kernel_size=3,
    stride=1,
    padding=1,
    bias=False
)

# Remove ImageNet max pooling.
model.maxpool = nn.Identity()

model = model.to(DEVICE)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("Architecture: ResNet-18")
print("Input size: 32 x 32")
print("Number of classes:", 10)
print("Parameters:", f"{total_parameters:,}")


# ============================================================
# 7. LOSS, OPTIMIZER AND SCHEDULER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.SGD(
    model.parameters(),
    lr=LEARNING_RATE,
    momentum=0.9,
    weight_decay=WEIGHT_DECAY,
    nesterov=True
)

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=USE_AMP
)


# ============================================================
# 8. EVALUATION FUNCTION
# ============================================================

def evaluate(model, loader):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=USE_AMP
            ):

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )

            total_loss += (
                loss.item() * images.size(0)
            )

            predictions = outputs.argmax(
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    average_loss = total_loss / total

    accuracy = 100.0 * correct / total

    return average_loss, accuracy


# ============================================================
# 9. TRAINING HISTORY
# ============================================================

history = []

best_accuracy = 0.0

best_checkpoint = (
    CHECKPOINT_DIR / "supervised_resnet18_best.pth"
)

latest_checkpoint = (
    CHECKPOINT_DIR / "supervised_resnet18_latest.pth"
)

final_checkpoint = (
    CHECKPOINT_DIR / "supervised_resnet18_final.pth"
)

history_file = (
    OUTPUT_DIR / "supervised_training_history.csv"
)


# ============================================================
# 10. TRAINING LOOP
# ============================================================

print("\nStarting supervised training...")

print("=" * 70)

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_index, (images, labels) in enumerate(
        train_loader
    ):

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.amp.autocast(
            device_type=DEVICE.type,
            enabled=USE_AMP
        ):

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        running_loss += (
            loss.item() * images.size(0)
        )

        predictions = outputs.argmax(
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    train_loss = running_loss / total

    train_accuracy = (
        100.0 * correct / total
    )

    # Evaluate test set after every epoch.
    test_loss, test_accuracy = evaluate(
        model,
        test_loader
    )

    scheduler.step()

    current_lr = optimizer.param_groups[0]["lr"]

    epoch_result = {

        "epoch": epoch + 1,

        "train_loss": train_loss,

        "train_accuracy": train_accuracy,

        "test_loss": test_loss,

        "test_accuracy": test_accuracy,

        "learning_rate": current_lr

    }

    history.append(epoch_result)

    print(
        f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.2f}% "
        f"Test Loss: {test_loss:.4f} "
        f"Test Acc: {test_accuracy:.2f}% "
        f"LR: {current_lr:.6f}"
    )

    # Save best checkpoint.
    if test_accuracy > best_accuracy:

        best_accuracy = test_accuracy

        torch.save({

            "epoch": epoch + 1,

            "model_state_dict": model.state_dict(),

            "test_accuracy": test_accuracy,

            "class_names": class_names,

            "seed": SEED,

            "architecture": "CIFAR10_ResNet18"

        }, best_checkpoint)

        print(
            "  Best checkpoint updated:",
            f"{best_accuracy:.2f}%"
        )

    # Save latest checkpoint every epoch.
    torch.save({

        "epoch": epoch + 1,

        "model_state_dict": model.state_dict(),

        "test_accuracy": test_accuracy,

        "best_accuracy": best_accuracy,

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "scaler_state_dict": scaler.state_dict(),

        "seed": SEED

    }, latest_checkpoint)

    # Update training history.
    with open(
        history_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)


# ============================================================
# 11. SAVE FINAL CHECKPOINT
# ============================================================

torch.save({

    "model_state_dict": model.state_dict(),

    "test_accuracy": history[-1]["test_accuracy"],

    "best_accuracy": best_accuracy,

    "class_names": class_names,

    "seed": SEED,

    "epochs": EPOCHS,

    "architecture": "CIFAR10_ResNet18",

    "cifar_mean": CIFAR_MEAN,

    "cifar_std": CIFAR_STD

}, final_checkpoint)


# ============================================================
# 12. FINAL REPORT
# ============================================================

print("\n" + "=" * 70)

print("SUPERVISED TRAINING COMPLETED")

print("=" * 70)

print(
    "Best test accuracy:",
    f"{best_accuracy:.2f}%"
)

print(
    "Final test accuracy:",
    f"{history[-1]['test_accuracy']:.2f}%"
)

print("\nSaved files:")

print(best_checkpoint)

print(latest_checkpoint)

print(final_checkpoint)

print(history_file)

print("\nGPU:", DEVICE)

print("=" * 70)
