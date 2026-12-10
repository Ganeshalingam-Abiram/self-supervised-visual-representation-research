
# ============================================================
# EXPERIMENT 29
# MULTI-SEED SUPERVISED DATA-EFFICIENCY VALIDATION
# ============================================================

import os
import copy
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEEDS = [11, 22, 33, 42, 55]

LABEL_FRACTIONS = [1, 10, 25, 100]

EPOCHS = 50
BATCH_SIZE = 128
LEARNING_RATE = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4

NUM_CLASSES = 10
NUM_WORKERS = 0

DATA_DIR = "./datasets/raw"

SUBSET_FILE = (
    "./results/multi_seed_validation/shared_subsets.npz"
)

OUTPUT_DIR = (
    "./results/multi_seed_validation/"
    "supervised_data_efficiency"
)

CHECKPOINT_DIR = os.path.join(
    OUTPUT_DIR,
    "checkpoints"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# ============================================================
# 3. MODEL ARCHITECTURE
# ============================================================

def create_model():

    model = models.resnet18(weights=None)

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
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )

])

test_transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616)
    )

])


# ============================================================
# 5. LOAD DATASETS AND SHARED SUBSETS
# ============================================================

print("=" * 75)
print("EXPERIMENT 29: MULTI-SEED SUPERVISED DATA-EFFICIENCY")
print("=" * 75)

print("Device:", DEVICE)

if DEVICE.type == "cuda":

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

if not os.path.exists(SUBSET_FILE):

    raise FileNotFoundError(
        f"Shared subset file not found: {SUBSET_FILE}"
    )

subset_data = np.load(SUBSET_FILE)

train_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False,
    transform=train_transform
)

test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=False,
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)

print("Training images:", len(train_dataset))
print("Test images:", len(test_dataset))
print("Seeds:", SEEDS)
print("Label fractions:", LABEL_FRACTIONS)
print("Epochs:", EPOCHS)


# ============================================================
# 6. VALIDATE SUBSET INDICES
# ============================================================

train_targets = np.asarray(train_dataset.targets)

for seed in SEEDS:

    for fraction in LABEL_FRACTIONS:

        key = f"seed_{seed}_fraction_{fraction}"

        if key not in subset_data.files:

            raise ValueError(
                f"Missing subset array: {key}"
            )

        indices = subset_data[key]

        expected = int(
            len(train_dataset) * fraction / 100
        )

        if len(indices) != expected:

            raise ValueError(
                f"Incorrect subset size: {key}"
            )

        if len(np.unique(indices)) != len(indices):

            raise ValueError(
                f"Duplicate indices found: {key}"
            )

        if np.min(indices) < 0 or np.max(indices) >= len(train_dataset):

            raise ValueError(
                f"Invalid indices found: {key}"
            )

        counts = np.bincount(
            train_targets[indices],
            minlength=NUM_CLASSES
        )

        if len(set(counts.tolist())) != 1:

            raise ValueError(
                f"Class imbalance detected: {key}, {counts}"
            )

print("\nAll 20 shared subsets passed validation.")


# ============================================================
# 7. EVALUATION FUNCTION
# ============================================================

def evaluate_model(model, loader):

    model.eval()

    all_predictions = []

    all_labels = []

    total_loss = 0.0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda")
            ):

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )

            total_loss += (
                loss.item() * labels.size(0)
            )

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        )
    )

    average_loss = (
        total_loss / len(loader.dataset)
    )

    return {
        "test_accuracy": accuracy * 100,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "test_loss": average_loss
    }


# ============================================================
# 8. TRAINING FUNCTION
# ============================================================

def train_one_run(seed, fraction):

    set_seed(seed)

    subset_key = (
        f"seed_{seed}_fraction_{fraction}"
    )

    indices = subset_data[subset_key].tolist()

    subset = Subset(
        train_dataset,
        indices
    )

    generator = torch.Generator()

    generator.manual_seed(seed)

    train_loader = DataLoader(
        subset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )

    model = create_model().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        nesterov=True
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda")
    )

    history = []

    start_time = time.time()

    print("\n" + "=" * 75)

    print(
        f"Seed {seed} | Label fraction {fraction}%"
    )

    print(
        f"Training images: {len(subset)}"
    )

    print("=" * 75)

    # --------------------------------------------------------
    # TRAINING EPOCHS
    # --------------------------------------------------------

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0

        correct = 0

        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)

            labels = labels.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda")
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
                loss.item() * labels.size(0)
            )

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        scheduler.step()

        average_loss = running_loss / total

        train_accuracy = (
            correct / total
        ) * 100

        history.append({

            "seed": seed,

            "label_fraction": fraction,

            "epoch": epoch + 1,

            "training_loss": average_loss,

            "training_accuracy": train_accuracy,

            "learning_rate": optimizer.param_groups[0]["lr"]

        })

        if (
            (epoch + 1) % 5 == 0
            or epoch == 0
        ):

            print(
                f"Seed {seed} | "
                f"{fraction}% | "
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Loss: {average_loss:.4f} | "
                f"Train Acc: {train_accuracy:.2f}%"
            )

    # --------------------------------------------------------
    # FINAL TEST EVALUATION
    # --------------------------------------------------------

    metrics = evaluate_model(
        model,
        test_loader
    )

    elapsed_minutes = (
        time.time() - start_time
    ) / 60

    print("\nFinal test results:")

    print(
        f"Accuracy: {metrics['test_accuracy']:.2f}%"
    )

    print(
        f"Macro F1: {metrics['macro_f1']:.4f}"
    )

    print(
        f"Test loss: {metrics['test_loss']:.4f}"
    )

    print(
        f"Training time: {elapsed_minutes:.2f} minutes"
    )

    # --------------------------------------------------------
    # SAVE CHECKPOINT
    # --------------------------------------------------------

    run_name = (
        f"seed_{seed}_fraction_{fraction}"
    )

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"{run_name}.pth"
    )

    torch.save({

        "seed": seed,

        "label_fraction": fraction,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "epochs": EPOCHS,

        "metrics": metrics

    }, checkpoint_path)

    # --------------------------------------------------------
    # SAVE TRAINING HISTORY
    # --------------------------------------------------------

    history_df = pd.DataFrame(history)

    history_path = os.path.join(
        OUTPUT_DIR,
        f"{run_name}_history.csv"
    )

    history_df.to_csv(
        history_path,
        index=False
    )

    result = {

        "seed": seed,

        "label_fraction": fraction,

        "training_images": len(subset),

        "epochs": EPOCHS,

        **metrics,

        "training_time_minutes": elapsed_minutes

    }

    del model

    del optimizer

    del scheduler

    del scaler

    if DEVICE.type == "cuda":

        torch.cuda.empty_cache()

    return result


# ============================================================
# 9. RUN ALL 20 EXPERIMENTS
# ============================================================

all_results = []

total_runs = len(SEEDS) * len(LABEL_FRACTIONS)

run_number = 0

for seed in SEEDS:

    for fraction in LABEL_FRACTIONS:

        run_number += 1

        print(
            f"\nOVERALL RUN {run_number}/{total_runs}"
        )

        result = train_one_run(
            seed,
            fraction
        )

        all_results.append(result)

        results_df = pd.DataFrame(
            all_results
        )

        results_df.to_csv(
            os.path.join(
                OUTPUT_DIR,
                "multiseed_supervised_results_partial.csv"
            ),
            index=False
        )

        print(
            f"Completed {run_number}/{total_runs} runs."
        )


# ============================================================
# 10. SAVE FINAL PER-SEED RESULTS
# ============================================================

results_df = pd.DataFrame(
    all_results
)

results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "multiseed_supervised_results.csv"
    ),
    index=False
)


# ============================================================
# 11. SUMMARY ACROSS FIVE SEEDS
# ============================================================

summary_rows = []

summary_metrics = [

    "test_accuracy",

    "macro_precision",

    "macro_recall",

    "macro_f1",

    "test_loss"

]

for fraction in LABEL_FRACTIONS:

    subset_results = results_df[
        results_df["label_fraction"] == fraction
    ]

    row = {

        "label_fraction": fraction,

        "training_images": int(
            subset_results["training_images"].iloc[0]
        ),

        "number_of_seeds": len(subset_results)

    }

    for metric in summary_metrics:

        row[f"{metric}_mean"] = (
            subset_results[metric].mean()
        )

        row[f"{metric}_std"] = (
            subset_results[metric].std(ddof=1)
        )

    summary_rows.append(row)


summary_df = pd.DataFrame(
    summary_rows
)

summary_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "multiseed_supervised_summary.csv"
    ),
    index=False
)


# ============================================================
# 12. FINAL REPORT
# ============================================================

print("\n" + "=" * 75)

print(
    "EXPERIMENT 29 COMPLETED SUCCESSFULLY"
)

print("=" * 75)

print("\nPer-seed results:")

print(
    results_df.to_string(index=False)
)

print("\nFive-seed summary:")

print(
    summary_df.to_string(index=False)
)

print("\nOutput directory:")

print(OUTPUT_DIR)

print("\nGenerated summary files:")

print(
    "- multiseed_supervised_results.csv"
)

print(
    "- multiseed_supervised_summary.csv"
)

print(
    "- Per-run training history CSV files"
)

print(
    "- 20 model checkpoints"
)
