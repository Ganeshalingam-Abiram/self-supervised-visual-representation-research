
import os
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATA_DIR = "./datasets/raw"
SAVE_DIR = "./results/checkpoints"
RESULTS_DIR = "./results"

BATCH_SIZE = 64
EPOCHS = 50

LEARNING_RATE = 0.0003
TEMPERATURE = 0.5
PROJECTION_DIM = 128

NUM_WORKERS = 0
RANDOM_SEED = 42

# Set True only when continuing an interrupted run
RESUME_TRAINING = False

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

LATEST_CHECKPOINT = os.path.join(
    SAVE_DIR,
    "simclr_full_latest.pth"
)

FINAL_CHECKPOINT = os.path.join(
    SAVE_DIR,
    "simclr_full_final.pth"
)

HISTORY_FILE = os.path.join(
    RESULTS_DIR,
    "simclr_training_history.csv"
)


# ==========================================
# 2. REPRODUCIBILITY AND DEVICE
# ==========================================

torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

torch.backends.cudnn.benchmark = True

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("SIMCLR FULL SELF-SUPERVISED PRETRAINING")
print("=" * 60)

print("\nDevice:", device)

if device.type == "cuda":

    print("GPU:", torch.cuda.get_device_name(0))

    gpu_memory = (
        torch.cuda.get_device_properties(0).total_memory
        / 1024**3
    )

    print("GPU Memory:", round(gpu_memory, 2), "GB")


# ==========================================
# 3. TWO-VIEW AUGMENTATION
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
                        0.4,
                        0.4,
                        0.4,
                        0.1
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
# 4. LOAD FULL CIFAR-10 TRAINING DATASET
# ==========================================

print("\nLoading full CIFAR-10 training dataset...")

train_dataset = datasets.CIFAR10(

    root=DATA_DIR,

    train=True,

    download=False,

    transform=TwoViewTransform()

)

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True,

    num_workers=NUM_WORKERS,

    pin_memory=(device.type == "cuda"),

    drop_last=True

)

print("Total training images:", len(train_dataset))
print("Batch size:", BATCH_SIZE)
print("Batches per epoch:", len(train_loader))
print("Total epochs:", EPOCHS)


# ==========================================
# 5. SIMCLR RESNET-18 MODEL
# ==========================================

class SimCLR(nn.Module):

    def __init__(self, projection_dim=128):

        super().__init__()

        backbone = models.resnet18(
            weights=None
        )

        # Adapt ResNet-18 for CIFAR-10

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
    projection_dim=PROJECTION_DIM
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
# 6. NT-XENT CONTRASTIVE LOSS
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

        # Combine two views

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

        # Positive pair indices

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
# 7. OPTIMIZER AND SCHEDULER
# ==========================================

optimizer = torch.optim.Adam(

    model.parameters(),

    lr=LEARNING_RATE,

    weight_decay=1e-4

)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(

    optimizer,

    T_max=EPOCHS

)

scaler = torch.amp.GradScaler(

    "cuda",

    enabled=(device.type == "cuda")

)


# ==========================================
# 8. RESUME TRAINING IF REQUIRED
# ==========================================

start_epoch = 0
loss_history = []

if RESUME_TRAINING and os.path.exists(LATEST_CHECKPOINT):

    print("\nLoading previous checkpoint...")

    checkpoint = torch.load(
        LATEST_CHECKPOINT,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    scaler.load_state_dict(
        checkpoint["scaler_state_dict"]
    )

    start_epoch = checkpoint["epoch"]

    loss_history = checkpoint["loss_history"]

    print("Resuming from epoch:", start_epoch + 1)

elif RESUME_TRAINING:

    print("\nNo checkpoint found. Starting from scratch.")


# ==========================================
# 9. FULL SIMCLR TRAINING
# ==========================================

print("\nStarting full SimCLR pretraining...")

for epoch in range(start_epoch, EPOCHS):

    model.train()

    total_loss = 0.0

    progress = tqdm(

        train_loader,

        desc=f"Epoch {epoch + 1}/{EPOCHS}"

    )

    for batch_idx, (views, labels) in enumerate(progress):

        # Extract two augmented views

        view1, view2 = views

        # Move views to GPU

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

    # Calculate epoch average loss

    average_loss = (
        total_loss / len(train_loader)
    )

    loss_history.append({

        "epoch": epoch + 1,

        "loss": average_loss,

        "learning_rate": optimizer.param_groups[0]["lr"]

    })

    print(
        f"\nEpoch {epoch + 1}/{EPOCHS}"
        f" | Average Loss: {average_loss:.4f}"
    )

    # Update learning rate

    scheduler.step()

    # ======================================
    # 10. SAVE CHECKPOINT AFTER EACH EPOCH
    # ======================================

    checkpoint_data = {

        "epoch": epoch + 1,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "scaler_state_dict": scaler.state_dict(),

        "loss_history": loss_history,

        "loss": average_loss,

        "batch_size": BATCH_SIZE,

        "temperature": TEMPERATURE,

        "learning_rate": LEARNING_RATE

    }

    temporary_path = LATEST_CHECKPOINT + ".tmp"

    torch.save(
        checkpoint_data,
        temporary_path
    )

    os.replace(
        temporary_path,
        LATEST_CHECKPOINT
    )

    print("Checkpoint updated:", LATEST_CHECKPOINT)


# ==========================================
# 11. SAVE FINAL MODEL
# ==========================================

if loss_history:

    final_checkpoint = {

        "epoch": loss_history[-1]["epoch"],

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "scaler_state_dict": scaler.state_dict(),

        "loss_history": loss_history,

        "loss": loss_history[-1]["loss"]

    }

    torch.save(
        final_checkpoint,
        FINAL_CHECKPOINT
    )

    print("\nFinal model saved:")
    print(FINAL_CHECKPOINT)


# ==========================================
# 12. SAVE TRAINING HISTORY
# ==========================================

if loss_history:

    with open(
        HISTORY_FILE,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=[
                "epoch",
                "loss",
                "learning_rate"
            ]

        )

        writer.writeheader()

        writer.writerows(loss_history)

    print("\nTraining history saved:")
    print(HISTORY_FILE)


# ==========================================
# 13. GPU MEMORY INFORMATION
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
# 14. COMPLETION
# ==========================================

print("\n" + "=" * 60)

print("FULL SIMCLR PRETRAINING COMPLETED")

print("=" * 60)
