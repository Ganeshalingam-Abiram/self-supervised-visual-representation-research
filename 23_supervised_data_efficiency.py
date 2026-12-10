
"""
EXPERIMENT 23: SUPERVISED DATA-EFFICIENCY EVALUATION

Research:
Evaluating Robust, Data-Efficient and Explainable Visual
Representations through Self-Supervised Learning

Trains supervised ResNet-18 models using:
1%, 10%, 25%, and 100% of CIFAR-10 training data.

All fractions use the same fixed, stratified subset hierarchy.
The CIFAR-10 test set is used only for final evaluation.
"""

import os
import time
import random
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
BATCH_SIZE = 128
EPOCHS = 50
NUM_WORKERS = 0
NUM_CLASSES = 10

LEARNING_RATE = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4

FRACTIONS = {
    "1%": 500,
    "10%": 5000,
    "25%": 12500,
    "100%": 50000
}

PROJECT_DIR = "."

DATA_DIR = os.path.join(
    PROJECT_DIR, "datasets", "raw"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "results",
    "supervised_baseline",
    "data_efficiency"
)

CHECKPOINT_DIR = os.path.join(
    OUTPUT_DIR, "checkpoints"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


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


set_seed(SEED)


# ============================================================
# 3. DEVICE INFORMATION
# ============================================================

print("=" * 70)
print("EXPERIMENT 23: SUPERVISED DATA-EFFICIENCY EVALUATION")
print("=" * 70)

print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Random seed:", SEED)


# ============================================================
# 4. DATA TRANSFORMS
# ============================================================

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])


# ============================================================
# 5. LOAD DATASETS
# ============================================================

print("\nLoading CIFAR-10 datasets...")

train_dataset_augmented = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False,
    transform=train_transform
)

train_dataset_plain = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False,
    transform=test_transform
)

test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=False,
    transform=test_transform
)

print("Training images:", len(train_dataset_augmented))
print("Test images:", len(test_dataset))


# ============================================================
# 6. CREATE STRATIFIED NESTED SUBSETS
# ============================================================

print("\nCreating stratified labelled-data subsets...")

targets = np.array(
    train_dataset_augmented.targets
)

class_indices = {
    class_id: np.where(targets == class_id)[0]
    for class_id in range(NUM_CLASSES)
}

rng = np.random.default_rng(SEED)

shuffled_by_class = {}

for class_id in range(NUM_CLASSES):

    indices = class_indices[class_id].copy()
    rng.shuffle(indices)

    shuffled_by_class[class_id] = indices


def create_subset_indices(number_of_images):

    images_per_class = number_of_images // NUM_CLASSES

    selected = []

    for class_id in range(NUM_CLASSES):

        selected.extend(
            shuffled_by_class[class_id][:images_per_class]
        )

    selected = np.array(selected)
    rng.shuffle(selected)

    return selected.tolist()


subset_indices = {
    fraction: create_subset_indices(number_of_images)
    for fraction, number_of_images in FRACTIONS.items()
}

# Verify nested subsets: smaller subsets must be contained
# in larger subsets.
for smaller, larger in [
    ("1%", "10%"),
    ("10%", "25%"),
    ("25%", "100%")
]:

    if not set(subset_indices[smaller]).issubset(
        set(subset_indices[larger])
    ):
        raise RuntimeError(
            f"Subset hierarchy verification failed: "
            f"{smaller} is not contained in {larger}"
        )

print("Stratified subset hierarchy verified.")

for fraction, indices in subset_indices.items():
    print(f"{fraction}: {len(indices)} images")


# ============================================================
# 7. MODEL
# ============================================================

def build_model():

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
# 8. TRAINING FUNCTION
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    scaler
):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=DEVICE.type,
            enabled=(DEVICE.type == "cuda")
        ):

            outputs = model(images)
            loss = criterion(outputs, labels)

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

    return (
        running_loss / total,
        100.0 * correct / total
    )


# ============================================================
# 9. EVALUATION FUNCTION
# ============================================================

@torch.no_grad()
def evaluate(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    for images, labels in loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        with torch.autocast(
            device_type=DEVICE.type,
            enabled=(DEVICE.type == "cuda")
        ):

            outputs = model(images)
            loss = criterion(outputs, labels)

        predictions = outputs.argmax(dim=1)

        running_loss += (
            loss.item() * labels.size(0)
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

    accuracy = 100.0 * correct / total

    return (
        running_loss / total,
        accuracy,
        np.array(all_predictions),
        np.array(all_labels)
    )


# ============================================================
# 10. MACRO METRICS
# ============================================================

def calculate_macro_metrics(
    predictions,
    labels
):

    precision_values = []
    recall_values = []
    f1_values = []

    for class_id in range(NUM_CLASSES):

        true_positive = np.sum(
            (predictions == class_id) &
            (labels == class_id)
        )

        false_positive = np.sum(
            (predictions == class_id) &
            (labels != class_id)
        )

        false_negative = np.sum(
            (predictions != class_id) &
            (labels == class_id)
        )

        precision = (
            true_positive /
            (true_positive + false_positive)
            if true_positive + false_positive > 0
            else 0.0
        )

        recall = (
            true_positive /
            (true_positive + false_negative)
            if true_positive + false_negative > 0
            else 0.0
        )

        f1 = (
            2 * precision * recall /
            (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

    return (
        float(np.mean(precision_values)),
        float(np.mean(recall_values)),
        float(np.mean(f1_values))
    )


# ============================================================
# 11. TEST LOADER
# ============================================================

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)


# ============================================================
# 12. RUN DATA-EFFICIENCY EXPERIMENTS
# ============================================================

all_results = []
all_history = []

for fraction, number_of_images in FRACTIONS.items():

    print("\n" + "=" * 70)
    print(f"TRAINING WITH {fraction} LABELLED DATA")
    print("=" * 70)

    set_seed(SEED)

    selected_indices = subset_indices[fraction]

    selected_dataset = Subset(
        train_dataset_augmented,
        selected_indices
    )

    train_loader = DataLoader(
        selected_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )

    model = build_model().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        nesterov=True
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda")
    )

    best_train_accuracy = -1.0
    best_state = None

    experiment_start = time.time()

    for epoch in range(1, EPOCHS + 1):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler
        )

        scheduler.step()

        history_row = {
            "fraction": fraction,
            "num_images": number_of_images,
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "learning_rate": optimizer.param_groups[0]["lr"]
        }

        all_history.append(history_row)

        if train_accuracy > best_train_accuracy:
            best_train_accuracy = train_accuracy
            best_state = copy.deepcopy(
                model.state_dict()
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:

            print(
                f"Epoch [{epoch:02d}/{EPOCHS}] "
                f"Loss: {train_loss:.4f} "
                f"Train Acc: {train_accuracy:.2f}%"
            )

    # Use final epoch weights for final evaluation.
    # No test-set-based checkpoint selection.
    test_loss, test_accuracy, predictions, labels = evaluate(
        model,
        test_loader,
        criterion
    )

    precision, recall, f1 = calculate_macro_metrics(
        predictions,
        labels
    )

    elapsed = time.time() - experiment_start

    result = {
        "fraction": fraction,
        "num_training_images": number_of_images,
        "seed": SEED,
        "epochs": EPOCHS,
        "test_accuracy": test_accuracy,
        "test_loss": test_loss,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "final_train_accuracy": train_accuracy,
        "training_time_minutes": elapsed / 60
    }

    all_results.append(result)

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"supervised_resnet18_{fraction.replace('%', 'percent')}.pth"
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "fraction": fraction,
            "num_training_images": number_of_images,
            "seed": SEED,
            "epochs": EPOCHS,
            "test_accuracy": test_accuracy
        },
        checkpoint_path
    )

    print("\nEvaluation results:")
    print(f"Test accuracy: {test_accuracy:.2f}%")
    print(f"Macro precision: {precision:.4f}")
    print(f"Macro recall: {recall:.4f}")
    print(f"Macro F1: {f1:.4f}")
    print(f"Training time: {elapsed / 60:.2f} minutes")

    del model
    del optimizer
    del scheduler

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


# ============================================================
# 13. SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(all_results)

results_path = os.path.join(
    OUTPUT_DIR,
    "supervised_data_efficiency_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)

history_df = pd.DataFrame(all_history)

history_path = os.path.join(
    OUTPUT_DIR,
    "supervised_data_efficiency_training_history.csv"
)

history_df.to_csv(
    history_path,
    index=False
)


# ============================================================
# 14. FINAL REPORT
# ============================================================

print("\n")
print("=" * 70)
print("EXPERIMENT 23 COMPLETED")
print("=" * 70)

print("\nSUPERVISED DATA-EFFICIENCY RESULTS")

print(
    results_df[
        [
            "fraction",
            "num_training_images",
            "test_accuracy",
            "macro_f1"
        ]
    ].to_string(index=False)
)

print("\nSaved files:")
print(results_path)
print(history_path)

print("\nModel checkpoints:")
print(CHECKPOINT_DIR)

print("\nIMPORTANT RESEARCH NOTES:")
print("1. Each fraction uses a separate supervised model.")
print("2. Subsets are stratified and nested.")
print("3. All models use the same random seed.")
print("4. Test accuracy is evaluated only after training.")
print("5. Results represent one training seed.")
print("6. Multiple seeds are required for stronger evidence.")

print("\nExperiment 23 finished successfully.")
print("=" * 70)
