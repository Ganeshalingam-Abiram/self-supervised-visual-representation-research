
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms, models
from tqdm import tqdm

# ============================================================
# LINEAR EVALUATION OF SIMCLR REPRESENTATIONS
# ============================================================

SEED = 42
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 0.001

DATA_DIR = "./datasets/raw"
CHECKPOINT_PATH = "./results/checkpoints/simclr_full_final.pth"
RESULTS_DIR = "./results"

os.makedirs(RESULTS_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("SIMCLR LINEAR EVALUATION")
print("=" * 60)
print("Device:", device)

# ------------------------------------------------------------
# 1. LOAD PRETRAINED SIMCLR CHECKPOINT
# ------------------------------------------------------------

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(CHECKPOINT_PATH)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

print("Checkpoint loaded successfully.")

# ------------------------------------------------------------
# 2. CREATE RESNET-18 ENCODER
# ------------------------------------------------------------

encoder = models.resnet18(weights=None)

encoder.conv1 = nn.Conv2d(
    3, 64, kernel_size=3, stride=1, padding=1, bias=False
)

encoder.maxpool = nn.Identity()

encoder.fc = nn.Identity()

# ------------------------------------------------------------
# 3. LOAD ONLY THE ENCODER WEIGHTS
# ------------------------------------------------------------

state_dict = checkpoint["model_state_dict"]

encoder_state = {}

for key, value in state_dict.items():
    if key.startswith("encoder."):
        encoder_state[key.replace("encoder.", "", 1)] = value

if not encoder_state:
    raise RuntimeError(
        "Encoder weights not found. Check checkpoint structure."
    )

encoder.load_state_dict(encoder_state, strict=True)

encoder = encoder.to(device)
encoder.eval()

# Freeze pretrained encoder
for parameter in encoder.parameters():
    parameter.requires_grad = False

print("Pretrained ResNet-18 encoder loaded and frozen.")

# ------------------------------------------------------------
# 4. LOAD CIFAR-10 DATA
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

print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))

# ------------------------------------------------------------
# 5. EXTRACT FEATURES
# ------------------------------------------------------------

def extract_features(loader, description):

    all_features = []
    all_labels = []

    with torch.inference_mode():

        for images, labels in tqdm(loader, desc=description):

            images = images.to(device)

            features = encoder(images)

            all_features.append(features.cpu())
            all_labels.append(labels)

    return (
        torch.cat(all_features),
        torch.cat(all_labels)
    )


print("\nExtracting training features...")

X_train, y_train = extract_features(
    train_loader, "Train features"
)

print("\nExtracting testing features...")

X_test, y_test = extract_features(
    test_loader, "Test features"
)

print("Feature shape:", X_train.shape)

# ------------------------------------------------------------
# 6. TRAIN LINEAR CLASSIFIER
# ------------------------------------------------------------

classifier = nn.Linear(512, 10).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    classifier.parameters(),
    lr=LEARNING_RATE
)

train_features = TensorDataset(X_train, y_train)

feature_loader = DataLoader(
    train_features,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

print("\nStarting linear classifier training...")

history = []

for epoch in range(EPOCHS):

    classifier.train()

    total_loss = 0
    correct = 0
    total = 0

    for features, labels in feature_loader:

        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = classifier(features)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / len(feature_loader)
    accuracy = 100 * correct / total

    history.append({
        "epoch": epoch + 1,
        "loss": average_loss,
        "train_accuracy": accuracy
    })

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {average_loss:.4f} | "
        f"Train Accuracy: {accuracy:.2f}%"
    )

# ------------------------------------------------------------
# 7. EVALUATE ON TEST SET
# ------------------------------------------------------------

classifier.eval()

correct = 0
total = 0
all_predictions = []

with torch.inference_mode():

    for features, labels in DataLoader(
        TensorDataset(X_test, y_test),
        batch_size=BATCH_SIZE,
        shuffle=False
    ):

        features = features.to(device)
        labels = labels.to(device)

        outputs = classifier(features)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        all_predictions.extend(predictions.cpu().tolist())

test_accuracy = 100 * correct / total

print("\n" + "=" * 60)
print("LINEAR EVALUATION RESULTS")
print("=" * 60)

print(f"Test Accuracy: {test_accuracy:.2f}%")

# ------------------------------------------------------------
# 8. SAVE RESULTS
# ------------------------------------------------------------

history_df = pd.DataFrame(history)

history_df.to_csv(
    os.path.join(RESULTS_DIR, "linear_evaluation_history.csv"),
    index=False
)

torch.save(
    {
        "classifier_state_dict": classifier.state_dict(),
        "test_accuracy": test_accuracy,
        "seed": SEED,
        "epochs": EPOCHS
    },
    os.path.join(
        RESULTS_DIR,
        "checkpoints",
        "simclr_linear_classifier.pth"
    )
)

print("\nResults saved successfully.")
print("History: results/linear_evaluation_history.csv")
print("Classifier: results/checkpoints/simclr_linear_classifier.pth")
