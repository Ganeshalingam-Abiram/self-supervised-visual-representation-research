
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from tqdm import tqdm


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_DIR = "./datasets/raw"
SAVE_DIR = "./results/checkpoints"

BATCH_SIZE = 64
EPOCHS = 1
TRAIN_SAMPLES = 2000

LEARNING_RATE = 0.0003
TEMPERATURE = 0.5

os.makedirs(SAVE_DIR, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 55)
print("SIMCLR SELF-SUPERVISED TRAINING")
print("=" * 55)

print("\nDevice:", device)

if device.type == "cuda":

    print("GPU:", torch.cuda.get_device_name(0))

    print(
        "GPU Memory:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / 1024**3,
            2
        ),
        "GB"
    )


# ==========================================
# 2. TWO-VIEW IMAGE AUGMENTATION
# ==========================================

class TwoViewTransform:

    def __init__(self):

        self.transform = transforms.Compose([

            transforms.RandomResizedCrop(
                32,
                scale=(0.2, 1.0)
            ),

            transforms.RandomHorizontalFlip(),

            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        0.4, 0.4, 0.4, 0.1
                    )
                ],
                p=0.8
            ),

            transforms.RandomGrayscale(
                p=0.2
            ),

            transforms.ToTensor()

        ])

    def __call__(self, image):

        view1 = self.transform(image)
        view2 = self.transform(image)

        return view1, view2


# ==========================================
# 3. LOAD CIFAR-10 DATASET
# ==========================================

print("\nLoading CIFAR-10 dataset...")

dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False,
    transform=TwoViewTransform()
)

subset_size = min(
    TRAIN_SAMPLES,
    len(dataset)
)

subset = Subset(
    dataset,
    range(subset_size)
)

train_loader = DataLoader(

    subset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    # Windows multiprocessing compatibility
    num_workers=0,

    pin_memory=(device.type == "cuda"),

    drop_last=True

)

print("Total training images:", len(subset))
print("Batch size:", BATCH_SIZE)
print("Number of batches:", len(train_loader))


# ==========================================
# 4. SIMCLR RESNET-18 MODEL
# ==========================================

class SimCLR(nn.Module):

    def __init__(self, projection_dim=128):

        super().__init__()

        backbone = models.resnet18(
            weights=None
        )

        # CIFAR-10 architecture adaptation

        backbone.conv1 = nn.Conv2d(
            3,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        backbone.maxpool = nn.Identity()

        feature_dim = backbone.fc.in_features

        backbone.fc = nn.Identity()

        self.encoder = backbone

        self.projector = nn.Sequential(

            nn.Linear(
                feature_dim,
                512
            ),

            nn.ReLU(),

            nn.Linear(
                512,
                projection_dim
            )

        )

    def forward(self, x):

        features = self.encoder(x)

        projections = self.projector(
            features
        )

        return features, projections


model = SimCLR(
    projection_dim=128
).to(device)

print("\nSimCLR model initialized.")

print(
    "Total parameters:",
    sum(
        p.numel()
        for p in model.parameters()
    )
)


# ==========================================
# 5. NT-XENT CONTRASTIVE LOSS
# ==========================================

class NTXentLoss(nn.Module):

    def __init__(self, temperature=0.5):

        super().__init__()

        self.temperature = temperature

    def forward(self, z1, z2):

        batch_size = z1.size(0)

        z1 = F.normalize(
            z1,
            dim=1
        )

        z2 = F.normalize(
            z2,
            dim=1
        )

        # Combine both augmented views

        z = torch.cat(
            [z1, z2],
            dim=0
        )

        similarity = torch.matmul(
            z,
            z.T
        )

        similarity = similarity / self.temperature

        # Remove self-similarity

        mask = torch.eye(
            2 * batch_size,
            device=z.device,
            dtype=torch.bool
        )

        similarity = similarity.masked_fill(
            mask,
            float("-inf")
        )

        # Identify positive pairs

        targets = (

            torch.arange(
                2 * batch_size,
                device=z.device
            )

            + batch_size

        ) % (2 * batch_size)

        loss = F.cross_entropy(
            similarity,
            targets
        )

        return loss


criterion = NTXentLoss(
    temperature=TEMPERATURE
)


# ==========================================
# 6. OPTIMIZER AND MIXED PRECISION
# ==========================================

optimizer = torch.optim.Adam(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=1e-4

)

scaler = torch.amp.GradScaler(

    "cuda",

    enabled=(device.type == "cuda")

)


# ==========================================
# 7. SIMCLR TRAINING LOOP
# ==========================================

print("\nStarting training...")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for batch_idx, (views, labels) in enumerate(progress):

        # DataLoader returns:
        # views = [view1_batch, view2_batch]
        # labels = CIFAR-10 class labels

        view1, view2 = views

        # Move both views to GPU

        view1 = view1.to(
            device,
            non_blocking=True
        )

        view2 = view2.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        # Mixed precision forward pass

        with torch.amp.autocast(

            device_type=device.type,

            dtype=torch.float16,

            enabled=(device.type == "cuda")

        ):

            _, z1 = model(view1)

            _, z2 = model(view2)

            loss = criterion(
                z1,
                z2
            )

        # Backpropagation

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        total_loss += loss.item()

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    average_loss = (
        total_loss / len(train_loader)
    )

    print(
        f"\nEpoch {epoch + 1} Average Loss: "
        f"{average_loss:.4f}"
    )


# ==========================================
# 8. SAVE MODEL CHECKPOINT
# ==========================================

checkpoint_path = os.path.join(
    SAVE_DIR,
    "simclr_smoke_test.pth"
)

torch.save(

    {

        "epoch": EPOCHS,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "loss": average_loss,

        "batch_size": BATCH_SIZE,

        "train_samples": subset_size,

        "temperature": TEMPERATURE

    },

    checkpoint_path

)

print("\nCheckpoint saved:")
print(checkpoint_path)


# ==========================================
# 9. GPU MEMORY INFORMATION
# ==========================================

if device.type == "cuda":

    print(

        "\nGPU memory allocated:",

        round(
            torch.cuda.memory_allocated() / 1024**2,
            2
        ),

        "MB"

    )

    print(

        "GPU memory reserved:",

        round(
            torch.cuda.memory_reserved() / 1024**2,
            2
        ),

        "MB"

    )


# ==========================================
# 10. COMPLETION
# ==========================================

print("\n" + "=" * 55)

print("SIMCLR TRAINING PIPELINE COMPLETED")

print("=" * 55)
