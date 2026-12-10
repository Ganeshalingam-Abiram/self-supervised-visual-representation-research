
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
# SIMCLR DATA-EFFICIENCY EVALUATION
# ============================================================

SEED = 42
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 0.001

DATA_DIR = "./datasets/raw"
CHECKPOINT_PATH = "./results/checkpoints/simclr_full_final.pth"
RESULTS_DIR = "./results"

LABEL_FRACTIONS = [0.01, 0.10, 0.25, 1.00]

os.makedirs(RESULTS_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print("SIMCLR DATA-EFFICIENCY EVALUATION")
print("=" * 65)

print("Device:", device)

# ------------------------------------------------------------
# 1. LOAD SIMCLR CHECKPOINT
# ------------------------------------------------------------

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

# ------------------------------------------------------------
# 2. CREATE RESNET-18 ENCODER
# ------------------------------------------------------------

encoder = models.resnet18(weights=None)

encoder.conv1 = nn.Conv2d(
    3, 64, kernel_size=3, stride=1, padding=1, bias=False
)

encoder.maxpool = nn.Identity()
encoder.fc = nn.Identity()

state_dict = checkpoint["model_state_dict"]

encoder_state = {
    key.replace("encoder.", "", 1): value
    for key, value in state_dict.items()
    if key.startswith("encoder.")
}

if not encoder_state:
    raise RuntimeError("Encoder weights not found in checkpoint.")

encoder.load_state_dict(encoder_state, strict=True)

encoder = encoder.to(device)
encoder.eval()

for parameter in encoder.parameters():
    parameter.requires_grad = False

print("Pretrained encoder loaded and frozen.")

# ------------------------------------------------------------
# 3. LOAD CIFAR-10
# ------------------------------------------------------------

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

# ------------------------------------------------------------
# 4. EXTRACT FEATURES
# ------------------------------------------------------------

def extract_features(loader, description):

    features_list = []
    labels_list = []

    with torch.inference_mode():

        for images, labels in tqdm(loader, desc=description):

            images = images.to(device)

            features = encoder(images)

            features_list.append(features.cpu())
            labels_list.append(labels.cpu())

    return torch.cat(features_list), torch.cat(labels_list)


print("\nExtracting training features...")

X_train, y_train = extract_features(
    train_loader, "Training features"
)

print("\nExtracting testing features...")

X_test, y_test = extract_features(
    test_loader, "Testing features"
)

print("Training feature shape:", X_train.shape)
print("Testing feature shape:", X_test.shape)

# ------------------------------------------------------------
# 5. TRAIN AND EVALUATE DIFFERENT LABEL FRACTIONS
# ------------------------------------------------------------

results = []

for fraction in LABEL_FRACTIONS:

    experiment_seed = SEED

    random.seed(experiment_seed)
    np.random.seed(experiment_seed)
    torch.manual_seed(experiment_seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(experiment_seed)

    sample_count = int(len(X_train) * fraction)

    generator = torch.Generator().manual_seed(SEED)

    selected_indices = torch.randperm(
        len(X_train),
        generator=generator
    )[:sample_count]

    selected_features = X_train[selected_indices]
    selected_labels = y_train[selected_indices]

    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {fraction * 100:.0f}% LABELLED DATA")
    print("Number of labelled images:", sample_count)
    print("=" * 65)

    classifier = nn.Linear(512, 10).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        classifier.parameters(),
        lr=LEARNING_RATE
    )

    train_feature_dataset = TensorDataset(
        selected_features,
        selected_labels
    )

    feature_loader = DataLoader(
        train_feature_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    for epoch in range(EPOCHS):

        classifier.train()

        total_loss = 0

        for features, labels in feature_loader:

            features = features.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = classifier(features)

            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Loss: {total_loss / len(feature_loader):.4f}"
            )

    # --------------------------------------------------------
    # TEST EVALUATION
    # --------------------------------------------------------

    classifier.eval()

    predictions = []

    with torch.inference_mode():

        test_feature_loader = DataLoader(
            TensorDataset(X_test, y_test),
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        for features, labels in test_feature_loader:

            features = features.to(device)

            outputs = classifier(features)

            predictions.extend(
                outputs.argmax(dim=1).cpu().tolist()
            )

    true_labels = y_test.numpy()

    accuracy = accuracy_score(true_labels, predictions)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            true_labels,
            predictions,
            average="macro",
            zero_division=0
        )
    )

    result = {
        "label_fraction": fraction,
        "labelled_images": sample_count,
        "test_accuracy": accuracy * 100,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1
    }

    results.append(result)

    print("\nExperiment results:")
    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

# ------------------------------------------------------------
# 6. SAVE RESULTS
# ------------------------------------------------------------

results_df = pd.DataFrame(results)

output_path = os.path.join(
    RESULTS_DIR,
    "data_efficiency_results.csv"
)

results_df.to_csv(output_path, index=False)

print("\n" + "=" * 65)
print("DATA-EFFICIENCY EXPERIMENT COMPLETED")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nResults saved:", output_path)
