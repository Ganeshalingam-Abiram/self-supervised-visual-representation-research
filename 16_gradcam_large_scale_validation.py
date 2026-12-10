
import csv
import gc
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from pathlib import Path
from torchvision import datasets, transforms, models

# ============================================================
# EXPERIMENT 16
# LARGE-SCALE GRAD-CAM FAITHFULNESS VALIDATION
# ============================================================

DATA_DIR = "./datasets/raw"

SIMCLR_CHECKPOINT = (
    "results/checkpoints/simclr_full_final.pth"
)

CLASSIFIER_CHECKPOINT = (
    "results/checkpoints/simclr_linear_classifier.pth"
)

OUTPUT_DIR = Path(
    "results/explainability/large_scale_validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_IMAGES = 1000
STEPS = 10
RANDOM_SEEDS = [11, 22, 33, 44, 55]

IMAGE_SIZE = 32

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

print("=" * 70)
print("LARGE-SCALE GRAD-CAM FAITHFULNESS VALIDATION")
print("=" * 70)

print("Device:", device)
print("Number of target images:", NUM_IMAGES)
print("Random seeds:", RANDOM_SEEDS)

# ------------------------------------------------------------
# 1. LOAD SIMCLR ENCODER
# ------------------------------------------------------------

print("\nLoading SimCLR encoder...")

encoder = models.resnet18(weights=None)

encoder.conv1 = nn.Conv2d(
    3, 64,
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

print("Loading linear classifier...")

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

print("Models loaded successfully.")

# ------------------------------------------------------------
# 3. LOAD CIFAR-10 TEST DATA
# ------------------------------------------------------------

print("\nLoading CIFAR-10 test data...")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=False,
    transform=transform
)

print("Test images:", len(dataset))

# ------------------------------------------------------------
# 4. SELECT 1000 CORRECTLY CLASSIFIED IMAGES
# ------------------------------------------------------------

print("\nSelecting correctly classified images...")

selected_images = []
selected_labels = []
selected_predictions = []

# Balanced selection: 100 images per class.
class_counts = {i: 0 for i in range(10)}

MAX_PER_CLASS = NUM_IMAGES // 10

for index in range(len(dataset)):

    image, label = dataset[index]

    if class_counts[label] >= MAX_PER_CLASS:
        continue

    with torch.no_grad():

        features = encoder(
            image.unsqueeze(0).to(device)
        )

        logits = classifier(features)

        prediction = logits.argmax(1).item()

    if prediction == label:

        selected_images.append(image.clone())
        selected_labels.append(label)
        selected_predictions.append(prediction)

        class_counts[label] += 1

    if all(
        class_counts[c] >= MAX_PER_CLASS
        for c in range(10)
    ):
        break

print("Selected images:", len(selected_images))

for class_id in range(10):
    print(
        CLASS_NAMES[class_id],
        ":",
        class_counts[class_id]
    )

if len(selected_images) != NUM_IMAGES:
    raise RuntimeError(
        f"Expected {NUM_IMAGES} images, "
        f"but selected {len(selected_images)}. "
        "Review the class counts before continuing."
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

    target_class = logits.argmax(1).item()

    logits[0, target_class].backward()

    activations = cache["activations"].detach()
    gradients = cache["gradients"].detach()

    weights = gradients.mean(
        dim=(2, 3),
        keepdim=True
    )

    cam = torch.relu(
        (weights * activations).sum(
            dim=1,
            keepdim=True
        )
    )

    cam = F.interpolate(
        cam,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False
    )

    cam = cam[0, 0]

    cam_min = cam.min()
    cam_max = cam.max()

    cam = (
        cam - cam_min
    ) / (
        cam_max - cam_min + 1e-8
    )

    handle.remove()

    return cam.cpu().numpy(), target_class


# ------------------------------------------------------------
# 6. CREATE BLURRED BASELINE
# ------------------------------------------------------------

def create_blurred_baseline(image):

    image_batch = image.unsqueeze(0)

    blurred = F.avg_pool2d(
        image_batch,
        kernel_size=9,
        stride=1,
        padding=4
    )

    return blurred


# ------------------------------------------------------------
# 7. MODEL CONFIDENCE
# ------------------------------------------------------------

def get_confidence(image, target_class):

    with torch.no_grad():

        features = encoder(image)

        logits = classifier(features)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        return probabilities[
            0, target_class
        ].item()


# ------------------------------------------------------------
# 8. DELETION AND INSERTION CURVES
# ------------------------------------------------------------

fractions = np.linspace(
    0.0,
    1.0,
    STEPS + 1
)


def evaluate_ranking(
    image,
    ranking,
    target_class,
    baseline
):

    original = image.unsqueeze(0).to(device)

    baseline = baseline.to(device)

    sorted_indices = np.argsort(
        ranking.reshape(-1)
    )[::-1].copy()

    deletion_curve = []
    insertion_curve = []

    total_pixels = IMAGE_SIZE * IMAGE_SIZE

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

            indices_tensor = torch.as_tensor(
                selected_indices.copy(),
                dtype=torch.long,
                device=device
            )

            mask[indices_tensor] = True

        mask = mask.reshape(
            1, 1, IMAGE_SIZE, IMAGE_SIZE
        )

        deleted = torch.where(
            mask,
            baseline,
            original
        )

        inserted = torch.where(
            mask,
            original,
            baseline
        )

        deletion_curve.append(
            get_confidence(deleted, target_class)
        )

        insertion_curve.append(
            get_confidence(inserted, target_class)
        )

    deletion_auc = np.trapezoid(
        deletion_curve,
        fractions
    )

    insertion_auc = np.trapezoid(
        insertion_curve,
        fractions
    )

    return (
        deletion_auc,
        insertion_auc,
        deletion_curve,
        insertion_curve
    )


# ------------------------------------------------------------
# 9. RUN LARGE-SCALE EXPERIMENT
# ------------------------------------------------------------

all_results = []

gradcam_deletion_curves = []
gradcam_insertion_curves = []

random_deletion_curves = []
random_insertion_curves = []

print("\nStarting evaluation...")

for index, image in enumerate(selected_images):

    label = selected_labels[index]

    # Generate Grad-CAM once per image.
    cam, predicted_class = generate_gradcam(
        image
    )

    original = image.unsqueeze(0).to(device)

    zero_baseline = torch.zeros_like(original)

    blurred_baseline = create_blurred_baseline(
        image
    ).to(device)

    # Grad-CAM ranking with zero baseline.
    (
        cam_del_zero,
        cam_ins_zero,
        cam_del_curve,
        cam_ins_curve
    ) = evaluate_ranking(
        image,
        cam,
        label,
        zero_baseline
    )

    # Grad-CAM ranking with blurred baseline.
    (
        cam_del_blur,
        cam_ins_blur,
        _,
        _
    ) = evaluate_ranking(
        image,
        cam,
        label,
        blurred_baseline
    )

    gradcam_deletion_curves.append(
        cam_del_curve
    )

    gradcam_insertion_curves.append(
        cam_ins_curve
    )

    # Multiple random ranking seeds.
    random_metrics = []

    for seed in RANDOM_SEEDS:

        random_ranking = np.random.RandomState(
            seed + index
        ).random(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

        (
            random_del,
            random_ins,
            random_del_curve,
            random_ins_curve
        ) = evaluate_ranking(
            image,
            random_ranking,
            label,
            zero_baseline
        )

        random_metrics.append((
            random_del,
            random_ins
        ))

        random_deletion_curves.append(
            random_del_curve
        )

        random_insertion_curves.append(
            random_ins_curve
        )

    random_deletion_mean = np.mean([
        value[0] for value in random_metrics
    ])

    random_insertion_mean = np.mean([
        value[1] for value in random_metrics
    ])

    all_results.append({

        "image_index": index,

        "class": CLASS_NAMES[label],

        "true_label": label,

        "predicted_label": predicted_class,

        "gradcam_deletion_zero_auc": cam_del_zero,

        "gradcam_insertion_zero_auc": cam_ins_zero,

        "gradcam_deletion_blur_auc": cam_del_blur,

        "gradcam_insertion_blur_auc": cam_ins_blur,

        "random_deletion_zero_auc": random_deletion_mean,

        "random_insertion_zero_auc": random_insertion_mean

    })

    if (index + 1) % 50 == 0:

        print(
            f"Processed {index + 1}/{NUM_IMAGES} images"
        )

        gc.collect()

        if device.type == "cuda":
            torch.cuda.empty_cache()


# ------------------------------------------------------------
# 10. SAVE INDIVIDUAL RESULTS
# ------------------------------------------------------------

csv_path = OUTPUT_DIR / "large_scale_results.csv"

with open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=all_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(all_results)

print("\nIndividual results saved:", csv_path)


# ------------------------------------------------------------
# 11. STATISTICAL SUMMARY
# ------------------------------------------------------------

metric_names = [
    "gradcam_deletion_zero_auc",
    "gradcam_insertion_zero_auc",
    "gradcam_deletion_blur_auc",
    "gradcam_insertion_blur_auc",
    "random_deletion_zero_auc",
    "random_insertion_zero_auc"
]

summary_path = OUTPUT_DIR / "statistical_summary.csv"

summary = []

print("\n" + "=" * 70)
print("STATISTICAL SUMMARY")
print("=" * 70)

for metric in metric_names:

    values = np.array([
        row[metric]
        for row in all_results
    ])

    mean = np.mean(values)
    std = np.std(values, ddof=1)

    sem = std / np.sqrt(len(values))

    ci_lower = mean - 1.96 * sem
    ci_upper = mean + 1.96 * sem

    summary.append({

        "metric": metric,

        "mean": mean,

        "standard_deviation": std,

        "ci_95_lower": ci_lower,

        "ci_95_upper": ci_upper

    })

    print("\n", metric)

    print("Mean:", round(mean, 4))

    print("Standard deviation:", round(std, 4))

    print(
        "Approximate 95% CI:",
        round(ci_lower, 4),
        "-",
        round(ci_upper, 4)
    )

with open(
    summary_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=summary[0].keys()
    )

    writer.writeheader()
    writer.writerows(summary)


# ------------------------------------------------------------
# 12. PLOT MEAN CURVES
# ------------------------------------------------------------

gradcam_del_mean = np.mean(
    gradcam_deletion_curves,
    axis=0
)

gradcam_ins_mean = np.mean(
    gradcam_insertion_curves,
    axis=0
)

random_del_mean = np.mean(
    random_deletion_curves,
    axis=0
)

random_ins_mean = np.mean(
    random_insertion_curves,
    axis=0
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5)
)

axes[0].plot(
    fractions,
    gradcam_del_mean,
    marker="o",
    label="Grad-CAM"
)

axes[0].plot(
    fractions,
    random_del_mean,
    marker="s",
    label="Random"
)

axes[0].set_title("Deletion Test")

axes[0].set_xlabel("Fraction of pixels removed")

axes[0].set_ylabel("Target-class confidence")

axes[0].legend()
axes[0].grid(True)


axes[1].plot(
    fractions,
    gradcam_ins_mean,
    marker="o",
    label="Grad-CAM"
)

axes[1].plot(
    fractions,
    random_ins_mean,
    marker="s",
    label="Random"
)

axes[1].set_title("Insertion Test")

axes[1].set_xlabel("Fraction of pixels restored")

axes[1].set_ylabel("Target-class confidence")

axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

plot_path = OUTPUT_DIR / "large_scale_curves.png"

plt.savefig(
    plot_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# ------------------------------------------------------------
# 13. FINAL OUTPUT
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("LARGE-SCALE VALIDATION COMPLETED")
print("=" * 70)

print("Evaluated images:", len(all_results))

print("Random seeds:", len(RANDOM_SEEDS))

print("CSV:", csv_path)

print("Summary:", summary_path)

print("Graph:", plot_path)

print("=" * 70)
