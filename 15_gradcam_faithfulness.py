
import csv
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from pathlib import Path
from torchvision import datasets, transforms, models

# ============================================================
# GRAD-CAM FAITHFULNESS: DELETION AND INSERTION
# ============================================================

DATA_DIR = "./datasets/raw"

SIMCLR_CHECKPOINT = (
    "results/checkpoints/simclr_full_final.pth"
)

CLASSIFIER_CHECKPOINT = (
    "results/checkpoints/simclr_linear_classifier.pth"
)

OUTPUT_DIR = Path("results/explainability/faithfulness")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_EXAMPLES_PER_CLASS = 2
STEPS = 10
SEED = 42

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 65)
print("GRAD-CAM DELETION AND INSERTION EXPERIMENT")
print("=" * 65)

print("Device:", device)

# ------------------------------------------------------------
# 1. LOAD SIMCLR ENCODER
# ------------------------------------------------------------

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
# 2. LOAD LINEAR CLASSIFIER
# ------------------------------------------------------------

classifier_data = torch.load(
    CLASSIFIER_CHECKPOINT,
    map_location="cpu",
    weights_only=False
)

classifier = nn.Linear(512, 10)

classifier.load_state_dict(
    classifier_data["classifier_state_dict"],
    strict=True
)

classifier = classifier.to(device)
classifier.eval()

print("SimCLR encoder and classifier loaded successfully.")

# ------------------------------------------------------------
# 3. LOAD CIFAR-10 TEST DATA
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

print("CIFAR-10 test dataset loaded:", len(test_dataset))

# ------------------------------------------------------------
# 4. SELECT CORRECTLY CLASSIFIED EXAMPLES
# ------------------------------------------------------------

selected = {
    class_id: []
    for class_id in range(10)
}

print("\nSelecting correctly classified images...")

for index in range(len(test_dataset)):

    image, label = test_dataset[index]

    if len(selected[label]) >= NUM_EXAMPLES_PER_CLASS:
        continue

    with torch.no_grad():

        features = encoder(
            image.unsqueeze(0).to(device)
        )

        prediction = classifier(
            features
        ).argmax(dim=1).item()

    if prediction == label:

        selected[label].append(
            (image.clone(), label)
        )

    if all(
        len(selected[class_id]) >= NUM_EXAMPLES_PER_CLASS
        for class_id in range(10)
    ):
        break

examples = [
    item
    for class_id in range(10)
    for item in selected[class_id]
]

print("Selected examples:", len(examples))

for class_id in range(10):
    print(
        CLASS_NAMES[class_id],
        ":",
        len(selected[class_id]),
        "examples"
    )

if len(examples) == 0:
    raise RuntimeError(
        "No correctly classified examples were selected."
    )

# ------------------------------------------------------------
# 5. GENERATE GRAD-CAM
# ------------------------------------------------------------

def generate_gradcam(image):

    cache = {}

    def forward_hook(module, inputs, output):

        cache["activations"] = output

        output.register_hook(
            lambda grad: cache.update({
                "gradients": grad
            })
        )

    handle = encoder.layer4.register_forward_hook(
        forward_hook
    )

    encoder.zero_grad(set_to_none=True)
    classifier.zero_grad(set_to_none=True)

    image_batch = image.unsqueeze(0).to(device)

    features = encoder(image_batch)

    logits = classifier(features)

    target_class = logits.argmax(dim=1).item()

    score = logits[0, target_class]

    score.backward()

    activations = cache["activations"].detach()
    gradients = cache["gradients"].detach()

    # Calculate channel importance weights.
    weights = gradients.mean(
        dim=(2, 3),
        keepdim=True
    )

    # Weighted combination of feature maps.
    cam = torch.relu(
        (weights * activations).sum(
            dim=1,
            keepdim=True
        )
    )

    # Resize heatmap to original CIFAR-10 dimensions.
    cam = torch.nn.functional.interpolate(
        cam,
        size=(32, 32),
        mode="bilinear",
        align_corners=False
    )

    cam = cam[0, 0]

    # Normalize heatmap.
    cam_min = cam.min()
    cam_max = cam.max()

    cam = (
        cam - cam_min
    ) / (
        cam_max - cam_min + 1e-8
    )

    handle.remove()

    return (
        cam.cpu().numpy(),
        target_class
    )


# ------------------------------------------------------------
# 6. CONFIDENCE FUNCTION
# ------------------------------------------------------------

def get_confidence(image, target_class):

    with torch.no_grad():

        features = encoder(image)

        logits = classifier(features)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        confidence = probabilities[
            0, target_class
        ].item()

    return confidence


# ------------------------------------------------------------
# 7. DELETION AND INSERTION EXPERIMENT
# ------------------------------------------------------------

fractions = np.linspace(
    0.0,
    1.0,
    STEPS + 1
)


def evaluate_curve(image, ranking, target_class):

    original = image.unsqueeze(0).to(device)

    # Zero baseline in normalized image space.
    baseline = torch.zeros_like(original)

    flat_ranking = ranking.reshape(-1)

    # IMPORTANT FIX:
    # .copy() removes negative NumPy strides.
    sorted_indices = np.argsort(
        flat_ranking
    )[::-1].copy()

    deletion_curve = []
    insertion_curve = []

    total_pixels = 32 * 32

    for fraction in fractions:

        count = int(
            round(fraction * total_pixels)
        )

        selected_indices = sorted_indices[:count]

        mask = torch.zeros(
            total_pixels,
            dtype=torch.bool,
            device=device
        )

        if count > 0:

            # Convert NumPy indices safely to PyTorch.
            selected_tensor = torch.as_tensor(
                selected_indices.copy(),
                dtype=torch.long,
                device=device
            )

            mask[selected_tensor] = True

        mask = mask.reshape(
            1, 1, 32, 32
        )

        # ----------------------------------------------------
        # DELETION
        # Remove the most important pixels.
        # ----------------------------------------------------

        deleted = torch.where(
            mask,
            baseline,
            original
        )

        deletion_confidence = get_confidence(
            deleted,
            target_class
        )

        deletion_curve.append(
            deletion_confidence
        )

        # ----------------------------------------------------
        # INSERTION
        # Restore the most important pixels.
        # ----------------------------------------------------

        inserted = torch.where(
            mask,
            original,
            baseline
        )

        insertion_confidence = get_confidence(
            inserted,
            target_class
        )

        insertion_curve.append(
            insertion_confidence
        )

    return (
        deletion_curve,
        insertion_curve
    )


# ------------------------------------------------------------
# 8. RUN ALL EXPERIMENTS
# ------------------------------------------------------------

results = []

cam_deletion_all = []
cam_insertion_all = []

random_deletion_all = []
random_insertion_all = []

print("\nRunning deletion and insertion experiments...")

for index, (image, true_label) in enumerate(examples):

    print(
        f"\nProcessing image {index + 1}/{len(examples)}"
    )

    # Generate Grad-CAM ranking.
    cam, predicted_class = generate_gradcam(
        image
    )

    # Grad-CAM evaluation.
    cam_deletion, cam_insertion = evaluate_curve(
        image,
        cam,
        true_label
    )

    # Random baseline.
    random_ranking = np.random.RandomState(
        SEED + index
    ).random((32, 32))

    random_deletion, random_insertion = evaluate_curve(
        image,
        random_ranking,
        true_label
    )

    cam_deletion_all.append(cam_deletion)
    cam_insertion_all.append(cam_insertion)

    random_deletion_all.append(random_deletion)
    random_insertion_all.append(random_insertion)

    # Calculate AUC.
    cam_deletion_auc = np.trapezoid(
        cam_deletion,
        fractions
    )

    cam_insertion_auc = np.trapezoid(
        cam_insertion,
        fractions
    )

    random_deletion_auc = np.trapezoid(
        random_deletion,
        fractions
    )

    random_insertion_auc = np.trapezoid(
        random_insertion,
        fractions
    )

    results.append({

        "class": CLASS_NAMES[true_label],

        "true_label": true_label,

        "predicted_label": predicted_class,

        "cam_deletion_auc": cam_deletion_auc,

        "cam_insertion_auc": cam_insertion_auc,

        "random_deletion_auc": random_deletion_auc,

        "random_insertion_auc": random_insertion_auc

    })

    print(
        f"Class: {CLASS_NAMES[true_label]}"
    )

    print(
        f"Grad-CAM Deletion AUC: {cam_deletion_auc:.4f}"
    )

    print(
        f"Grad-CAM Insertion AUC: {cam_insertion_auc:.4f}"
    )

    print(
        f"Random Deletion AUC: {random_deletion_auc:.4f}"
    )

    print(
        f"Random Insertion AUC: {random_insertion_auc:.4f}"
    )


# ------------------------------------------------------------
# 9. SAVE CSV RESULTS
# ------------------------------------------------------------

csv_path = OUTPUT_DIR / "faithfulness_results.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=results[0].keys()
    )

    writer.writeheader()

    writer.writerows(results)

print("\nCSV results saved:", csv_path)


# ------------------------------------------------------------
# 10. CALCULATE MEAN CURVES
# ------------------------------------------------------------

cam_deletion_mean = np.mean(
    cam_deletion_all,
    axis=0
)

cam_insertion_mean = np.mean(
    cam_insertion_all,
    axis=0
)

random_deletion_mean = np.mean(
    random_deletion_all,
    axis=0
)

random_insertion_mean = np.mean(
    random_insertion_all,
    axis=0
)


# ------------------------------------------------------------
# 11. PLOT DELETION AND INSERTION CURVES
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5)
)

# Deletion plot.
axes[0].plot(
    fractions,
    cam_deletion_mean,
    marker="o",
    label="Grad-CAM"
)

axes[0].plot(
    fractions,
    random_deletion_mean,
    marker="s",
    label="Random baseline"
)

axes[0].set_title("Deletion Test")

axes[0].set_xlabel(
    "Fraction of pixels removed"
)

axes[0].set_ylabel(
    "Target-class confidence"
)

axes[0].legend()
axes[0].grid(True)


# Insertion plot.
axes[1].plot(
    fractions,
    cam_insertion_mean,
    marker="o",
    label="Grad-CAM"
)

axes[1].plot(
    fractions,
    random_insertion_mean,
    marker="s",
    label="Random baseline"
)

axes[1].set_title("Insertion Test")

axes[1].set_xlabel(
    "Fraction of pixels restored"
)

axes[1].set_ylabel(
    "Target-class confidence"
)

axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plot_path = OUTPUT_DIR / "faithfulness_curves.png"

plt.savefig(
    plot_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("Faithfulness curves saved:", plot_path)


# ------------------------------------------------------------
# 12. FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("FAITHFULNESS EXPERIMENT COMPLETED")
print("=" * 65)

print("Number of evaluated images:", len(results))

print(
    "Mean Grad-CAM deletion AUC:",
    round(
        np.mean([
            r["cam_deletion_auc"]
            for r in results
        ]),
        4
    )
)

print(
    "Mean random deletion AUC:",
    round(
        np.mean([
            r["random_deletion_auc"]
            for r in results
        ]),
        4
    )
)

print(
    "Mean Grad-CAM insertion AUC:",
    round(
        np.mean([
            r["cam_insertion_auc"]
            for r in results
        ]),
        4
    )
)

print(
    "Mean random insertion AUC:",
    round(
        np.mean([
            r["random_insertion_auc"]
            for r in results
        ]),
        4
    )
)

print("\nOutput files:")
print(csv_path)
print(plot_path)

print("=" * 65)
print("ALL EXPERIMENTS FINISHED")
print("=" * 65)
