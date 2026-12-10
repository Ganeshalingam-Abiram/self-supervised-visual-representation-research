
import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os

# 1. Configuration

data_dir = "./datasets/raw"
output_dir = "./results/augmentation"

os.makedirs(output_dir, exist_ok=True)

print("=" * 50)
print("IMAGE AUGMENTATION FOR SIMCLR")
print("=" * 50)

# 2. Load CIFAR-10 Dataset

dataset = torchvision.datasets.CIFAR10(
    root=data_dir,
    train=True,
    download=False,
    transform=transforms.ToTensor()
)

classes = dataset.classes

print("\nDataset loaded:", len(dataset))

# 3. Define Image Augmentation

augmentation = transforms.Compose([

    transforms.RandomResizedCrop(
        size=32,
        scale=(0.2, 1.0)
    ),

    transforms.RandomHorizontalFlip(),

    transforms.RandomApply([
        transforms.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.4,
            hue=0.1
        )
    ], p=0.8),

    transforms.RandomGrayscale(p=0.2),

    transforms.ToTensor()

])

# 4. Select Original Image

original_image, label = dataset[10]

# Create two augmented images

view_1 = augmentation(
    transforms.ToPILImage()(original_image)
)

view_2 = augmentation(
    transforms.ToPILImage()(original_image)
)

print("\nOriginal image class:", classes[label])
print("Original shape:", original_image.shape)
print("Augmented view 1:", view_1.shape)
print("Augmented view 2:", view_2.shape)

# 5. Visualize Images

fig, axes = plt.subplots(
    1, 3,
    figsize=(12, 5),
    dpi=150
)

images = [
    original_image,
    view_1,
    view_2
]

titles = [
    "Original Image",
    "Augmented View 1",
    "Augmented View 2"
]

for ax, image, title in zip(
    axes, images, titles
):

    image = image.permute(1, 2, 0).numpy()

    ax.imshow(
        image,
        interpolation="nearest"
    )

    ax.set_title(
        title,
        fontsize=12,
        fontweight="bold"
    )

    ax.axis("off")

plt.suptitle(
    "SimCLR Image Augmentation",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_dir,
        "simclr_augmentation.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 6. Verify Results

print("\nAugmentation completed!")

print("Original image:", original_image.shape)
print("View 1:", view_1.shape)
print("View 2:", view_2.shape)

print("\nSaved:")
print(
    os.path.join(
        output_dir,
        "simclr_augmentation.png"
    )
)

print("\nNext stage: SimCLR model development")
