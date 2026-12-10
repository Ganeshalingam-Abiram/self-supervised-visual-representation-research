
import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from collections import Counter
import os

# ==========================================
# 1. Configuration
# ==========================================

data_dir = "./datasets/raw"
output_dir = "./results/dataset_exploration"

os.makedirs(output_dir, exist_ok=True)

print("=" * 50)
print("CIFAR-10 DATASET EXPLORATION")
print("=" * 50)

# ==========================================
# 2. Load Dataset
# ==========================================

transform = transforms.ToTensor()

train_dataset = torchvision.datasets.CIFAR10(
    root=data_dir,
    train=True,
    download=False,
    transform=transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root=data_dir,
    train=False,
    download=False,
    transform=transform
)

classes = train_dataset.classes

print("\nDataset loaded successfully!")

print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))
print("Total images:", len(train_dataset) + len(test_dataset))
print("Number of classes:", len(classes))

# ==========================================
# 3. Image Information
# ==========================================

image, label = train_dataset[0]

print("\nImage Information:")
print("Image shape:", image.shape)
print("Image data type:", image.dtype)
print("Minimum pixel value:", image.min().item())
print("Maximum pixel value:", image.max().item())

# ==========================================
# 4. Class Distribution
# ==========================================

labels = [label for _, label in train_dataset]

counts = Counter(labels)

print("\nClass Distribution:")

for i, class_name in enumerate(classes):
    print(f"{class_name}: {counts[i]} images")

# ==========================================
# 5. Display Sample Images
# ==========================================

fig, axes = plt.subplots(
    2, 5,
    figsize=(16, 8),
    dpi=150
)

fig.suptitle(
    "CIFAR-10 Sample Images",
    fontsize=20,
    fontweight="bold"
)

for i, ax in enumerate(axes.flat):

    image, label = train_dataset[i * 5000]

    image = image.permute(1, 2, 0).numpy()

    ax.imshow(
        image,
        interpolation="nearest"
    )

    ax.set_title(
        classes[label].upper(),
        fontsize=13,
        fontweight="bold"
    )

    ax.axis("off")

plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "cifar10_samples.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================================
# 6. Class Distribution Graph
# ==========================================

plt.figure(figsize=(14, 7), dpi=150)

plt.bar(
    classes,
    [counts[i] for i in range(10)]
)

plt.title(
    "CIFAR-10 Class Distribution",
    fontsize=18,
    fontweight="bold"
)

plt.xlabel("Image Classes", fontsize=13)
plt.ylabel("Number of Images", fontsize=13)

plt.xticks(
    rotation=35,
    fontsize=11
)

plt.yticks(fontsize=11)

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.5
)

plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "cifar10_class_distribution.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================================
# 7. Dataset Summary
# ==========================================

print("\n" + "=" * 50)
print("DATASET EXPLORATION COMPLETED")
print("=" * 50)

print("Dataset: CIFAR-10")
print("Training samples:", len(train_dataset))
print("Testing samples:", len(test_dataset))
print("Image resolution: 32 x 32")
print("Image channels: RGB")
print("Classes:", len(classes))

print("\nSaved visualization files:")
print(os.path.join(output_dir, "cifar10_samples.png"))
print(os.path.join(output_dir, "cifar10_class_distribution.png"))

print("\nNext stage: Self-Supervised Learning")
