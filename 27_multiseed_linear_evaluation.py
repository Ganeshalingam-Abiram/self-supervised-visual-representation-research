
# ============================================================
# EXPERIMENT 27
# MULTI-SEED SIMCLR LINEAR EVALUATION
# ============================================================

import os
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from torchvision import datasets, transforms, models

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEEDS = [11, 22, 33, 42, 55]

CLASSIFIER_SEED = 2026
VALIDATION_SEED = 2026

BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 0.001
VALIDATION_FRACTION = 0.10

DATA_DIR = "./datasets/raw"

CHECKPOINT_DIR = "./results/multi_seed_validation"

OUTPUT_DIR = "./results/multi_seed_validation/linear_evaluation"

os.makedirs(OUTPUT_DIR, exist_ok=True)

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


# ============================================================
# 3. DEVICE INFORMATION
# ============================================================

print("=" * 65)
print("EXPERIMENT 27: MULTI-SEED SIMCLR LINEAR EVALUATION")
print("=" * 65)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Seeds:", SEEDS)
print("Classifier epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)

# ============================================================
# 4. CIFAR-10 DATASET
# ============================================================

transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    )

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
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nTraining images:", len(train_dataset))
print("Test images:", len(test_dataset))

# ============================================================
# 5. STRATIFIED TRAIN / VALIDATION SPLIT
# ============================================================

def create_stratified_split(targets):

    targets = np.asarray(targets)

    rng = np.random.default_rng(VALIDATION_SEED)

    train_indices = []
    validation_indices = []

    for class_id in range(10):

        class_indices = np.where(
            targets == class_id
        )[0]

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

    return (
        np.asarray(train_indices),
        np.asarray(validation_indices)
    )


train_indices, validation_indices = create_stratified_split(
    train_dataset.targets
)

print("\nStratified data split:")
print("Classifier training images:", len(train_indices))
print("Validation images:", len(validation_indices))
print("Test images:", len(test_dataset))

# ============================================================
# 6. CREATE RESNET-18 ENCODER
# ============================================================

def create_encoder():

    encoder = models.resnet18(weights=None)

    encoder.conv1 = nn.Conv2d(
        3,
        64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )

    encoder.maxpool = nn.Identity()

    encoder.fc = nn.Identity()

    return encoder


# ============================================================
# 7. LOAD SIMCLR ENCODER CHECKPOINT
# ============================================================

def load_simclr_encoder(seed):

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"simclr_seed_{seed}",
        "simclr_final.pth"
    )

    if not os.path.exists(checkpoint_path):

        raise FileNotFoundError(
            f"Checkpoint missing for seed {seed}: "
            f"{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    if "model_state_dict" not in checkpoint:

        raise RuntimeError(
            f"Invalid checkpoint for seed {seed}"
        )

    encoder = create_encoder()

    state_dict = checkpoint["model_state_dict"]

    encoder_state = {}

    for key, value in state_dict.items():

        if key.startswith("encoder."):

            encoder_state[
                key.replace("encoder.", "", 1)
            ] = value

    if not encoder_state:

        raise RuntimeError(
            f"Encoder weights not found for seed {seed}"
        )

    encoder.load_state_dict(
        encoder_state,
        strict=True
    )

    encoder = encoder.to(DEVICE)

    encoder.eval()

    for parameter in encoder.parameters():

        parameter.requires_grad = False

    print(
        f"\nSeed {seed}: pretrained encoder loaded and frozen."
    )

    return encoder


# ============================================================
# 8. FEATURE EXTRACTION
# ============================================================

def extract_features(encoder, loader):

    all_features = []
    all_labels = []

    encoder.eval()

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(DEVICE)

            features = encoder(images)

            all_features.append(
                features.cpu()
            )

            all_labels.append(
                labels.cpu()
            )

    features = torch.cat(
        all_features,
        dim=0
    )

    labels = torch.cat(
        all_labels,
        dim=0
    )

    return features, labels


# ============================================================
# 9. EVALUATE VALIDATION OR TEST DATA
# ============================================================

def evaluate_classifier(
    classifier,
    features,
    labels
):

    classifier.eval()

    all_predictions = []
    all_probabilities = []
    total_loss = 0.0

    criterion = nn.CrossEntropyLoss()

    loader = DataLoader(
        TensorDataset(features, labels),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    with torch.no_grad():

        for batch_features, batch_labels in loader:

            batch_features = batch_features.to(DEVICE)

            batch_labels = batch_labels.to(DEVICE)

            outputs = classifier(batch_features)

            loss = criterion(
                outputs,
                batch_labels
            )

            total_loss += (
                loss.item() * len(batch_labels)
            )

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    predictions = np.asarray(all_predictions)

    average_loss = total_loss / len(labels)

    accuracy = accuracy_score(
        labels.numpy(),
        predictions
    )

    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "predictions": predictions,
        "probabilities": np.asarray(all_probabilities)
    }


# ============================================================
# 10. RUN LINEAR EVALUATION FOR EACH SEED
# ============================================================

all_results = []

for seed in SEEDS:

    print("\n" + "=" * 65)

    print(f"SIMCLR LINEAR EVALUATION — SEED {seed}")

    print("=" * 65)

    set_seed(CLASSIFIER_SEED)

    # --------------------------------------------------------
    # Load pretrained encoder
    # --------------------------------------------------------

    encoder = load_simclr_encoder(seed)

    # --------------------------------------------------------
    # Extract training and test features
    # --------------------------------------------------------

    print("\nExtracting training features...")

    X_train, y_train = extract_features(
        encoder,
        train_loader
    )

    print("Training feature shape:", X_train.shape)

    print("\nExtracting test features...")

    X_test, y_test = extract_features(
        encoder,
        test_loader
    )

    print("Test feature shape:", X_test.shape)

    # --------------------------------------------------------
    # Release encoder from GPU
    # --------------------------------------------------------

    del encoder

    if DEVICE.type == "cuda":

        torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Prepare train / validation features
    # --------------------------------------------------------

    X_classifier_train = X_train[train_indices]

    y_classifier_train = y_train[train_indices]

    X_validation = X_train[validation_indices]

    y_validation = y_train[validation_indices]

    feature_dataset = TensorDataset(
        X_classifier_train,
        y_classifier_train
    )

    generator = torch.Generator()

    generator.manual_seed(CLASSIFIER_SEED)

    feature_loader = DataLoader(
        feature_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    # --------------------------------------------------------
    # Initialize linear classifier
    # --------------------------------------------------------

    classifier = nn.Linear(
        512,
        10
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        classifier.parameters(),
        lr=LEARNING_RATE
    )

    best_validation_accuracy = -1.0

    best_validation_loss = float("inf")

    best_epoch = 0

    history = []

    # --------------------------------------------------------
    # Train linear classifier
    # --------------------------------------------------------

    print("\nStarting linear classifier training...")

    for epoch in range(EPOCHS):

        classifier.train()

        total_loss = 0.0

        correct = 0

        total = 0

        for features, labels in feature_loader:

            features = features.to(DEVICE)

            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = classifier(features)

            loss = criterion(
                outputs,
                labels
            )

            loss.backward()

            optimizer.step()

            total_loss += (
                loss.item() * len(labels)
            )

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += len(labels)

        train_loss = total_loss / total

        train_accuracy = 100.0 * correct / total

        # Validation is used for model selection.
        validation = evaluate_classifier(
            classifier,
            X_validation,
            y_validation
        )

        validation_accuracy = (
            validation["accuracy"] * 100.0
        )

        validation_loss = validation["loss"]

        history.append({

            "seed": seed,
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy

        })

        print(
            f"Seed {seed} | "
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.2f}% | "
            f"Val Acc: {validation_accuracy:.2f}%"
        )

        # Select best classifier using validation accuracy.
        if (
            validation_accuracy > best_validation_accuracy
            or (
                validation_accuracy == best_validation_accuracy
                and validation_loss < best_validation_loss
            )
        ):

            best_validation_accuracy = validation_accuracy

            best_validation_loss = validation_loss

            best_epoch = epoch + 1

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in classifier.state_dict().items()
            }

    # --------------------------------------------------------
    # Restore best validation checkpoint
    # --------------------------------------------------------

    classifier.load_state_dict(best_state)

    classifier.eval()

    # --------------------------------------------------------
    # Final test evaluation
    # --------------------------------------------------------

    print("\nRunning final test evaluation...")

    test_result = evaluate_classifier(
        classifier,
        X_test,
        y_test
    )

    y_true = y_test.numpy()

    y_pred = test_result["predictions"]

    test_accuracy = accuracy_score(
        y_true,
        y_pred
    ) * 100.0

    macro_precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    # --------------------------------------------------------
    # Save classifier checkpoint
    # --------------------------------------------------------

    seed_output_dir = os.path.join(
        OUTPUT_DIR,
        f"seed_{seed}"
    )

    os.makedirs(
        seed_output_dir,
        exist_ok=True
    )

    classifier_path = os.path.join(
        seed_output_dir,
        "best_linear_classifier.pth"
    )

    torch.save({

        "seed": seed,

        "classifier_state_dict": classifier.state_dict(),

        "best_epoch": best_epoch,

        "validation_accuracy": best_validation_accuracy,

        "test_accuracy": test_accuracy

    }, classifier_path)

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    history_df = pd.DataFrame(history)

    history_path = os.path.join(
        seed_output_dir,
        "training_history.csv"
    )

    history_df.to_csv(
        history_path,
        index=False
    )

    # --------------------------------------------------------
    # Save per-seed predictions
    # --------------------------------------------------------

    predictions_df = pd.DataFrame({

        "true_label": y_true,

        "predicted_label": y_pred

    })

    predictions_df.to_csv(
        os.path.join(
            seed_output_dir,
            "test_predictions.csv"
        ),
        index=False
    )

    # --------------------------------------------------------
    # Store results
    # --------------------------------------------------------

    result = {

        "seed": seed,

        "best_epoch": best_epoch,

        "validation_accuracy": best_validation_accuracy,

        "test_accuracy": test_accuracy,

        "macro_precision": macro_precision,

        "macro_recall": macro_recall,

        "macro_f1": macro_f1,

        "test_loss": test_result["loss"]

    }

    all_results.append(result)

    # Save after every seed to protect completed results.

    pd.DataFrame(all_results).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "multiseed_linear_results.csv"
        ),
        index=False
    )

    print("\nSeed evaluation completed:", seed)

    print(f"Best epoch: {best_epoch}")

    print(f"Validation accuracy: {best_validation_accuracy:.2f}%")

    print(f"Test accuracy: {test_accuracy:.2f}%")

    print(f"Macro F1: {macro_f1:.4f}")

    del classifier
    del X_train
    del X_test

    if DEVICE.type == "cuda":

        torch.cuda.empty_cache()


# ============================================================
# 11. FINAL FIVE-SEED SUMMARY
# ============================================================

results_df = pd.DataFrame(all_results)

summary_rows = []

for metric in [
    "test_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1"
]:

    summary_rows.append({

        "metric": metric,

        "mean": results_df[metric].mean(),

        "standard_deviation": results_df[metric].std(ddof=1),

        "minimum": results_df[metric].min(),

        "maximum": results_df[metric].max()

    })

summary_df = pd.DataFrame(summary_rows)

summary_path = os.path.join(
    OUTPUT_DIR,
    "multiseed_linear_summary.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

print("\n" + "=" * 65)

print("EXPERIMENT 27 COMPLETED")

print("=" * 65)

print("\nIndividual seed results:")

print(results_df.to_string(index=False))

print("\nFive-seed statistical summary:")

print(summary_df.to_string(index=False))

print("\nResults saved in:")

print(OUTPUT_DIR)

print("\nExperiment 27 finished successfully.")
