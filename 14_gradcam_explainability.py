
import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from pathlib import Path
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ============================================================
# GRAD-CAM EXPLAINABILITY FOR SIMCLR REPRESENTATIONS
# ============================================================

DATA_DIR = "./datasets/raw"

SIMCLR_CHECKPOINT = (
    "results/checkpoints/simclr_full_final.pth"
)

CLASSIFIER_CHECKPOINT = (
    "results/checkpoints/simclr_linear_classifier.pth"
)

OUTPUT_DIR = Path("results/explainability/gradcam")

BATCH_SIZE = 128
NUM_EXAMPLES = 2

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("SIMCLR GRAD-CAM EXPLAINABILITY")
print("=" * 65)

print("Device:", device)

# ------------------------------------------------------------
# 1. CREATE RESNET-18 ENCODER
# ------------------------------------------------------------

encoder = models.resnet18(weights=None)

encoder.conv1 = nn.Conv2d(
    3, 64, kernel_size=3,
    stride=1, padding=1, bias=False
)

encoder.maxpool = nn.Identity()
encoder.fc = nn.Identity()

# ------------------------------------------------------------
# 2. LOAD SIMCLR ENCODER
# ------------------------------------------------------------

checkpoint = torch.load(
    SIMCLR_CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

state_dict = checkpoint["model_state_dict"]

encoder_state = {
    key.replace("encoder.", "", 1): value
    for key, value in state_dict.items()
    if key.startswith("encoder.")
}

encoder.load_state_dict(
    encoder_state,
    strict=True
)

encoder = encoder.to(device)
encoder.eval()

# ------------------------------------------------------------
# 3. LOAD LINEAR CLASSIFIER
# ------------------------------------------------------------

classifier_checkpoint = torch.load(
    CLASSIFIER_CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

classifier = nn.Linear(512, 10)

classifier.load_state_dict(
    classifier_checkpoint["classifier_state_dict"],
    strict=True
)

classifier = classifier.to(device)
classifier.eval()

print("Encoder and classifier loaded successfully.")

# ------------------------------------------------------------
# 4. REGISTER GRAD-CAM HOOK
# ------------------------------------------------------------

activations = None
gradients = None


def save_activation(module, inputs, output):
    global activations
    activations = output


def save_gradient(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]


target_layer = encoder.layer4

forward_handle = target_layer.register_forward_hook(
    save_activation
)

backward_handle = target_layer.register_full_backward_hook(
    save_gradient
)

# ------------------------------------------------------------
# 5. LOAD CIFAR-10 TEST DATA
# ------------------------------------------------------------

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=False,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ------------------------------------------------------------
# 6. GRAD-CAM FUNCTION
# ------------------------------------------------------------

def generate_gradcam(image):

    global activations, gradients

    encoder.zero_grad(set_to_none=True)
    classifier.zero_grad(set_to_none=True)

    image = image.unsqueeze(0).to(device)
    image.requires_grad_(True)

    features = encoder(image)

    logits = classifier(features)

    predicted_class = logits.argmax(dim=1).item()

    score = logits[0, predicted_class]

    score.backward()

    # Obtain feature maps and gradients.
    feature_maps = activations.detach()
    grads = gradients.detach()

    # Global average pooling of gradients.
    weights = grads.mean(
        dim=(2, 3),
        keepdim=True
    )

    # Weighted combination of feature maps.
    cam = torch.sum(
        weights * feature_maps,
        dim=1
    )

    cam = torch.relu(cam)

    # Normalize heatmap.
    cam = cam.squeeze(0)

    cam_min = cam.min()
    cam_max = cam.max()

    cam = (
        cam - cam_min
    ) / (
        cam_max - cam_min + 1e-8
    )

    cam = torch.nn.functional.interpolate(
        cam.unsqueeze(0).unsqueeze(0),
        size=(32, 32),
        mode="bilinear",
        align_corners=False
    )

    return (
        cam.squeeze().cpu().numpy(),
        predicted_class
    )


# ------------------------------------------------------------
# 7. SELECT CORRECTLY CLASSIFIED EXAMPLES
# ------------------------------------------------------------

selected = {i: [] for i in range(10)}

print("\nSelecting examples from CIFAR-10 classes...")

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        features = encoder(images)

        predictions = classifier(
            features
        ).argmax(dim=1)

        for i in range(len(labels)):

            true_class = labels[i].item()
            predicted_class = predictions[i].item()

            if (
                true_class == predicted_class
                and len(selected[true_class]) < NUM_EXAMPLES
            ):

                selected[true_class].append(
                    images[i].cpu().clone()
                )

        if all(
            len(selected[c]) >= NUM_EXAMPLES
            for c in range(10)
        ):
            break

# ------------------------------------------------------------
# 8. GENERATE AND SAVE EXPLANATIONS
# ------------------------------------------------------------

print("\nGenerating Grad-CAM explanations...")

for class_id in range(10):

    for example_id, image in enumerate(
        selected[class_id]
    ):

        heatmap, predicted_class = generate_gradcam(
            image
        )

        # Recover original image for visualization.
        image_np = image.permute(
            1, 2, 0
        ).numpy()

        image_np = (
            image_np * np.array(STD)
            + np.array(MEAN)
        )

        image_np = np.clip(
            image_np, 0, 1
        )

        fig, axes = plt.subplots(
            1, 3, figsize=(10, 3)
        )

        axes[0].imshow(image_np)
        axes[0].set_title("Original Image")

        axes[1].imshow(
            heatmap,
            cmap="jet",
            vmin=0,
            vmax=1
        )
        axes[1].set_title("Grad-CAM Heatmap")

        axes[2].imshow(image_np)
        axes[2].imshow(
            heatmap,
            cmap="jet",
            alpha=0.45,
            vmin=0,
            vmax=1
        )

        axes[2].set_title("Grad-CAM Overlay")

        for axis in axes:
            axis.axis("off")

        fig.suptitle(
            f"True: {CLASS_NAMES[class_id]} | "
            f"Predicted: {CLASS_NAMES[predicted_class]}"
        )

        plt.tight_layout()

        output_file = (
            OUTPUT_DIR
            / f"{CLASS_NAMES[class_id]}_{example_id + 1}.png"
        )

        plt.savefig(
            output_file,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Saved:", output_file)

forward_handle.remove()
backward_handle.remove()

print("\nGrad-CAM generation completed.")
print("Output directory:", OUTPUT_DIR)
print("=" * 65)
