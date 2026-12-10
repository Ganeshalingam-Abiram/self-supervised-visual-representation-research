
import torch
from torchvision import datasets, transforms

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

transform = transforms.ToTensor()

train_dataset = datasets.CIFAR10(
    root="datasets/raw",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.CIFAR10(
    root="datasets/raw",
    train=False,
    download=True,
    transform=transform
)

print("\nDataset downloaded successfully!")
print("Training images:", len(train_dataset))
print("Testing images:", len(test_dataset))
print("Image shape:", train_dataset[0][0].shape)
print("Classes:", train_dataset.classes)
