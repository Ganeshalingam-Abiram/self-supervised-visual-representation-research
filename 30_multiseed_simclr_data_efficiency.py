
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
    precision_recall_fscore_support
)
from tqdm import tqdm

# ============================================================
# EXPERIMENT 30: MULTI-SEED SIMCLR DATA-EFFICIENCY EVALUATION
# ============================================================

SEEDS = [11, 22, 33, 42, 55]

FRACTIONS = {
    "1": 0.01,
    "10": 0.10,
    "25": 0.25,
    "100": 1.00
}

BATCH_SIZE = 128
EPOCHS = 50
LEARNING_RATE = 0.001
NUM_WORKERS = 0

DATA_DIR = "./datasets/raw"

CHECKPOINT_DIR = "./results/multi_seed_validation"

SUBSET_PATH = os.path.join(
    CHECKPOINT_DIR,
    "shared_subsets.npz"
)

OUTPUT_DIR = os.path.join(
    CHECKPOINT_DIR,
    "simclr_data_efficiency"
)

MODEL_OUTPUT_DIR = os.path.join(
    OUTPUT_DIR,
    "checkpoints"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

PARTIAL_CSV = os.path.join(
    OUTPUT_DIR,
    "multiseed_simclr_results_partial.csv"
)

FINAL_CSV = os.path.join(
    OUTPUT_DIR,
    "multiseed_simclr_results.csv"
)

SUMMARY_CSV = os.path.join(
    OUTPUT_DIR,
    "multiseed_simclr_summary.csv"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

# ============================================================
# 1. INITIAL INFORMATION
# ============================================================

print("=" * 75)
print("EXPERIMENT 30: MULTI-SEED SIMCLR DATA-EFFICIENCY")
print("=" * 75)

print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("Seeds:", SEEDS)
print("Fractions:", list(FRACTIONS.keys()))
print("Epochs:", EPOCHS)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)

# ============================================================
# 2. VALIDATE REQUIRED FILES
# ============================================================

if not os.path.exists(SUBSET_PATH):
    raise FileNotFoundError(
        f"Shared subset file not found: {SUBSET_PATH}"
    )

for seed in SEEDS:

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"simclr_seed_{seed}",
        "simclr_final.pth"
    )

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Missing SimCLR checkpoint: {checkpoint_path}"
        )

print("\nAll five SimCLR checkpoints found.")
print("Shared subset file found.")

# ============================================================
# 3. LOAD SHARED SUBSETS
# ============================================================

subset_archive = np.load(SUBSET_PATH)

subsets = {}

for seed in SEEDS:

    previous_subset = None

    for fraction_name, fraction in FRACTIONS.items():

        key = f"seed_{seed}_fraction_{fraction_name}"

        if key not in subset_archive.files:
            raise KeyError(
                f"Missing subset configuration: {key}"
            )

        indices = subset_archive[key].astype(np.int64)

        expected_count = int(50000 * fraction)

        if len(indices) != expected_count:
            raise ValueError(
                f"Incorrect subset size for {key}"
            )

        if len(np.unique(indices)) != len(indices):
            raise ValueError(
                f"Duplicate indices found in {key}"
            )

        if indices.min() < 0 or indices.max() >= 50000:
            raise ValueError(
                f"Invalid dataset indices in {key}"
            )

        if previous_subset is not None:

            if not np.isin(
                previous_subset,
                indices
            ).all():

                raise ValueError(
                    f"Nested subset validation failed: {key}"
                )

        subsets[key] = indices
        previous_subset = indices.copy()

        print(
            f"Validated {key}: {len(indices)} images"
        )

print("\nAll 20 shared subsets validated.")

# ============================================================
# 4. LOAD CIFAR-10
# ============================================================

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=MEAN,
        std=STD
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

if len(train_dataset) != 50000:
    raise ValueError("Unexpected CIFAR-10 training size.")

if len(test_dataset) != 10000:
    raise ValueError("Unexpected CIFAR-10 test size.")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)

print("\nCIFAR-10 datasets loaded.")
print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))

# ============================================================
# 5. CREATE RESNET-18 ENCODER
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
# 6. LOAD SIMCLR ENCODER
# ============================================================

def load_simclr_encoder(seed):

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"simclr_seed_{seed}",
        "simclr_final.pth"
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

    state_dict = checkpoint["model_state_dict"]

    encoder_state = {
        key.replace("encoder.", "", 1): value
        for key, value in state_dict.items()
        if key.startswith("encoder.")
    }

    if not encoder_state:
        raise RuntimeError(
            f"Encoder weights missing for seed {seed}"
        )

    encoder = create_encoder()

    encoder.load_state_dict(
        encoder_state,
        strict=True
    )

    encoder = encoder.to(DEVICE)
    encoder.eval()

    for parameter in encoder.parameters():
        parameter.requires_grad = False

    print(
        f"\nSimCLR encoder loaded successfully: seed {seed}"
    )

    return encoder

# ============================================================
# 7. EXTRACT FROZEN FEATURES
# ============================================================

def extract_features(encoder, loader, description):

    features_list = []
    labels_list = []

    encoder.eval()

    with torch.inference_mode():

        for images, labels in tqdm(
            loader,
            desc=description
        ):

            images = images.to(
                DEVICE,
                non_blocking=True
            )

            features = encoder(images)

            features_list.append(
                features.cpu()
            )

            labels_list.append(
                labels.cpu()
            )

    features = torch.cat(
        features_list,
        dim=0
    )

    labels = torch.cat(
        labels_list,
        dim=0
    )

    return features, labels

# ============================================================
# 8. CLASSIFIER EVALUATION
# ============================================================

def evaluate_classifier(classifier, features, labels):

    classifier.eval()

    predictions = []

    evaluation_dataset = TensorDataset(
        features,
        labels
    )

    evaluation_loader = DataLoader(
        evaluation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    with torch.inference_mode():

        for batch_features, batch_labels in evaluation_loader:

            batch_features = batch_features.to(DEVICE)

            outputs = classifier(batch_features)

            predicted = outputs.argmax(dim=1)

            predictions.extend(
                predicted.cpu().tolist()
            )

    true_labels = labels.numpy()

    accuracy = accuracy_score(
        true_labels,
        predictions
    ) * 100.0

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            true_labels,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    return {
        "test_accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1
    }

# ============================================================
# 9. LOAD EXISTING PARTIAL RESULTS FOR SAFE RESUMPTION
# ============================================================

if os.path.exists(PARTIAL_CSV):

    results = pd.read_csv(PARTIAL_CSV).to_dict(
        orient="records"
    )

    completed_runs = {
        (int(row["seed"]), str(row["label_fraction"]))
        for row in results
    }

    print(
        f"\nResuming: {len(completed_runs)} runs already completed."
    )

else:

    results = []
    completed_runs = set()

print(
    "Remaining runs:",
    20 - len(completed_runs)
)

# ============================================================
# 10. MAIN MULTI-SEED EXPERIMENT
# ============================================================

run_number = len(completed_runs)

for seed in SEEDS:

    print("\n" + "=" * 75)
    print(f"PROCESSING SIMCLR SEED {seed}")
    print("=" * 75)

    encoder = load_simclr_encoder(seed)

    # Extract features once per encoder seed.
    X_train, y_train = extract_features(
        encoder,
        train_loader,
        f"Seed {seed}: training features"
    )

    X_test, y_test = extract_features(
        encoder,
        test_loader,
        f"Seed {seed}: test features"
    )

    if X_train.shape != (50000, 512):
        raise RuntimeError(
            f"Unexpected training feature shape: {X_train.shape}"
        )

    if X_test.shape != (10000, 512):
        raise RuntimeError(
            f"Unexpected test feature shape: {X_test.shape}"
        )

    del encoder

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    print("Training features:", tuple(X_train.shape))
    print("Test features:", tuple(X_test.shape))

    # --------------------------------------------------------
    # TRAIN CLASSIFIERS FOR EACH LABEL FRACTION
    # --------------------------------------------------------

    for fraction_name, fraction in FRACTIONS.items():

        run_key = (seed, fraction_name)

        if run_key in completed_runs:

            print(
                f"\nSkipping completed run: "
                f"Seed {seed}, fraction {fraction_name}%"
            )

            continue

        run_number += 1

        print("\n" + "-" * 65)
        print(
            f"RUN {run_number}/20 | "
            f"SEED {seed} | "
            f"LABELLED DATA {fraction_name}%"
        )
        print("-" * 65)

        # Reproducible classifier initialization and shuffling.
        run_seed = 2026 + seed * 100 + int(fraction_name)

        random.seed(run_seed)
        np.random.seed(run_seed)
        torch.manual_seed(run_seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(run_seed)

        # Use the same shared subset as supervised Experiment 29.
        subset_key = (
            f"seed_{seed}_fraction_{fraction_name}"
        )

        selected_indices = subsets[subset_key]

        selected_features = X_train[
            torch.as_tensor(selected_indices, dtype=torch.long)
        ]

        selected_labels = y_train[
            torch.as_tensor(selected_indices, dtype=torch.long)
        ]

        # Verify balanced class distribution.
        class_counts = torch.bincount(
            selected_labels,
            minlength=10
        )

        if len(torch.unique(class_counts)) != 1:
            raise RuntimeError(
                f"Unbalanced subset detected: {subset_key}"
            )

        print("Training images:", len(selected_indices))
        print("Class distribution:", class_counts.tolist())

        classifier = nn.Linear(
            512,
            10
        ).to(DEVICE)

        criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.Adam(
            classifier.parameters(),
            lr=LEARNING_RATE
        )

        feature_dataset = TensorDataset(
            selected_features,
            selected_labels
        )

        generator = torch.Generator().manual_seed(
            run_seed
        )

        feature_loader = DataLoader(
            feature_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            generator=generator
        )

        # ----------------------------------------------------
        # TRAIN FOR 50 EPOCHS
        # ----------------------------------------------------

        for epoch in range(EPOCHS):

            classifier.train()

            total_loss = 0.0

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

                total_loss += loss.item()

            average_loss = (
                total_loss / len(feature_loader)
            )

            if (epoch + 1) % 10 == 0:

                print(
                    f"Seed {seed} | "
                    f"{fraction_name}% | "
                    f"Epoch {epoch + 1}/{EPOCHS} | "
                    f"Loss: {average_loss:.4f}"
                )

        # ----------------------------------------------------
        # FINAL TEST EVALUATION
        # ----------------------------------------------------

        metrics = evaluate_classifier(
            classifier,
            X_test,
            y_test
        )

        print("\nTEST RESULTS")

        for metric, value in metrics.items():

            print(
                f"{metric}: {value:.4f}"
            )

        # ----------------------------------------------------
        # SAVE CLASSIFIER CHECKPOINT
        # ----------------------------------------------------

        checkpoint_path = os.path.join(
            MODEL_OUTPUT_DIR,
            f"simclr_seed_{seed}_fraction_{fraction_name}.pth"
        )

        torch.save(
            {
                "seed": seed,
                "label_fraction": fraction_name,
                "training_images": len(selected_indices),
                "epochs": EPOCHS,
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in classifier.state_dict().items()
                },
                "test_metrics": metrics
            },
            checkpoint_path
        )

        # ----------------------------------------------------
        # SAVE RESULTS INCREMENTALLY
        # ----------------------------------------------------

        row = {
            "seed": seed,
            "label_fraction": fraction_name,
            "training_images": len(selected_indices),
            "epochs": EPOCHS,
            "test_accuracy": metrics["test_accuracy"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"]
        }

        results.append(row)

        pd.DataFrame(results).to_csv(
            PARTIAL_CSV,
            index=False
        )

        completed_runs.add(run_key)

        print(
            f"\nSaved run {run_number}/20 successfully."
        )

    del X_train, X_test, y_train, y_test

    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

# ============================================================
# 11. SAVE FINAL RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df["seed"] = results_df["seed"].astype(int)
results_df["label_fraction"] = (
    results_df["label_fraction"].astype(str)
)

results_df = results_df.sort_values(
    by=["seed", "label_fraction"],
    key=lambda column: (
        column.map({
            "1": 1,
            "10": 10,
            "25": 25,
            "100": 100
        })
        if column.name == "label_fraction"
        else column
    )
)

if len(results_df) != 20:
    raise RuntimeError(
        f"Expected 20 completed runs, found {len(results_df)}"
    )

if results_df.duplicated(
    subset=["seed", "label_fraction"]
).any():

    raise RuntimeError(
        "Duplicate experiment configurations detected."
    )

results_df.to_csv(
    FINAL_CSV,
    index=False
)

# ============================================================
# 12. MULTI-SEED SUMMARY
# ============================================================

summary = results_df.groupby(
    "label_fraction"
).agg(
    number_of_seeds=("seed", "count"),
    training_images=("training_images", "first"),

    test_accuracy_mean=("test_accuracy", "mean"),
    test_accuracy_std=("test_accuracy", "std"),

    macro_precision_mean=("macro_precision", "mean"),
    macro_precision_std=("macro_precision", "std"),

    macro_recall_mean=("macro_recall", "mean"),
    macro_recall_std=("macro_recall", "std"),

    macro_f1_mean=("macro_f1", "mean"),
    macro_f1_std=("macro_f1", "std")
).reset_index()

summary["fraction_order"] = (
    summary["label_fraction"].astype(int)
)

summary = summary.sort_values(
    "fraction_order"
).drop(
    columns=["fraction_order"]
)

summary.to_csv(
    SUMMARY_CSV,
    index=False
)

# ============================================================
# 13. FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("EXPERIMENT 30 COMPLETED SUCCESSFULLY")
print("=" * 75)

print("\nMULTI-SEED SIMCLR RESULTS")

print(
    results_df.to_string(index=False)
)

print("\nSUMMARY: MEAN AND STANDARD DEVIATION")

print(
    summary.to_string(index=False)
)

print("\nSaved files:")
print(FINAL_CSV)
print(SUMMARY_CSV)
print(PARTIAL_CSV)

print("\nTotal completed runs:", len(results_df))
print("Expected runs: 20")

print("\nEXPERIMENT 30 FINISHED.")
