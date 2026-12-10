
import os
import random
import csv
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm


# ============================================================
# EXPERIMENT 26: MULTI-SEED SIMCLR PRETRAINING
# ============================================================

PROJECT_ROOT = Path(".")

DATASET_ROOT = PROJECT_ROOT / "datasets" / "raw"

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "multi_seed_validation"
)

# Five experimental seeds
SEEDS = [11, 22, 33, 42, 55]

# Original SimCLR training settings
EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.0001
TEMPERATURE = 0.5
PROJECTION_DIM = 128

NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EXISTING_SEED_42 = (
    PROJECT_ROOT
    / "results"
    / "checkpoints"
    / "simclr_full_final.pth"
)

CURRENT_SEED = None


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# ============================================================
# 2. TWO-VIEW AUGMENTATION
# Same as original SimCLR experiment
# ============================================================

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


# ============================================================
# 3. SIMCLR MODEL
# Same CIFAR-10 ResNet-18 architecture
# ============================================================

class SimCLR(nn.Module):

    def __init__(self, projection_dim=128):

        super().__init__()

        self.encoder = models.resnet18(
            weights=None
        )

        self.encoder.conv1 = nn.Conv2d(
            3,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.encoder.maxpool = nn.Identity()

        feature_dim = self.encoder.fc.in_features

        self.encoder.fc = nn.Identity()

        self.projector = nn.Sequential(

            nn.Linear(
                feature_dim,
                512
            ),

            nn.ReLU(inplace=True),

            nn.Linear(
                512,
                projection_dim
            )

        )

    def forward(self, x):

        features = self.encoder(x)

        projections = self.projector(features)

        return features, projections


# ============================================================
# 4. NT-XENT CONTRASTIVE LOSS
# Exact implementation from original experiment
# ============================================================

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

        z = torch.cat(
            [z1, z2],
            dim=0
        )

        similarity = torch.matmul(
            z,
            z.T
        )

        similarity = similarity / self.temperature

        mask = torch.eye(
            2 * batch_size,
            device=z.device,
            dtype=torch.bool
        )

        similarity = similarity.masked_fill(
            mask,
            float("-inf")
        )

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


# ============================================================
# 5. CHECKPOINT SAVING
# ============================================================

def save_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    scheduler,
    scaler,
    loss_history,
    generator
):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "scaler_state_dict": scaler.state_dict(),

        "loss_history": loss_history,

        "batch_size": BATCH_SIZE,

        "temperature": TEMPERATURE,

        "learning_rate": LEARNING_RATE,

        "weight_decay": WEIGHT_DECAY,

        "projection_dim": PROJECTION_DIM,

        "seed": CURRENT_SEED,

        "generator_state": generator.get_state(),

        "python_rng_state": random.getstate(),

        "numpy_rng_state": np.random.get_state(),

        "torch_rng_state": torch.get_rng_state(),

        "cuda_rng_state": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        )

    }

    temporary_path = str(path) + ".tmp"

    torch.save(
        checkpoint,
        temporary_path
    )

    os.replace(
        temporary_path,
        path
    )


# ============================================================
# 6. TRAINING HISTORY
# ============================================================

def save_history(history_file, loss_history):

    with open(
        history_file,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=[
                "epoch",
                "loss",
                "learning_rate",
                "seed"
            ]

        )

        writer.writeheader()

        writer.writerows(loss_history)


# ============================================================
# 7. REUSE EXISTING SEED 42
# ============================================================

def prepare_seed_42():

    destination_folder = (
        OUTPUT_ROOT / "simclr_seed_42"
    )

    destination_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    destination = (
        destination_folder / "simclr_final.pth"
    )

    if destination.exists():

        checkpoint = torch.load(
            destination,
            map_location="cpu",
            weights_only=False
        )

        if checkpoint.get("epoch") != 50:

            raise RuntimeError(
                "Existing seed 42 checkpoint "
                "does not contain 50 epochs."
            )

        if "model_state_dict" not in checkpoint:

            raise RuntimeError(
                "Seed 42 checkpoint has no model weights."
            )

        print("Seed 42 checkpoint already prepared.")

        return

    if not EXISTING_SEED_42.exists():

        raise FileNotFoundError(
            f"Seed 42 checkpoint not found: "
            f"{EXISTING_SEED_42}"
        )

    checkpoint = torch.load(
        EXISTING_SEED_42,
        map_location="cpu",
        weights_only=False
    )

    if checkpoint.get("epoch") != 50:

        raise RuntimeError(
            "Existing seed 42 checkpoint "
            "does not contain 50 epochs."
        )

    if "model_state_dict" not in checkpoint:

        raise RuntimeError(
            "Seed 42 checkpoint has no model weights."
        )

    shutil.copy2(
        EXISTING_SEED_42,
        destination
    )

    print("Existing seed 42 checkpoint copied.")

    print("Destination:", destination)


# ============================================================
# 8. TRAIN ONE SIMCLR SEED
# ============================================================

def train_seed(seed):

    global CURRENT_SEED

    CURRENT_SEED = seed

    print("\n" + "=" * 65)

    print(
        f"SIMCLR PRETRAINING — SEED {seed}"
    )

    print("=" * 65)

    set_seed(seed)

    output_folder = (
        OUTPUT_ROOT
        / f"simclr_seed_{seed}"
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    latest_checkpoint = (
        output_folder / "simclr_latest.pth"
    )

    final_checkpoint = (
        output_folder / "simclr_final.pth"
    )

    history_file = (
        output_folder / "training_history.csv"
    )

    # --------------------------------------------------------
    # Skip an already completed seed
    # --------------------------------------------------------

    if final_checkpoint.exists():

        existing = torch.load(
            final_checkpoint,
            map_location="cpu",
            weights_only=False
        )

        if (
            existing.get("epoch") == EPOCHS
            and existing.get("seed") == seed
        ):

            print(
                f"Seed {seed} already completed. "
                "Skipping."
            )

            return

    # --------------------------------------------------------
    # CIFAR-10 dataset
    # --------------------------------------------------------

    train_dataset = datasets.CIFAR10(

        root=str(DATASET_ROOT),

        train=True,

        download=False,

        transform=TwoViewTransform()

    )

    generator = torch.Generator()

    generator.manual_seed(seed)

    train_loader = DataLoader(

        train_dataset,

        batch_size=BATCH_SIZE,

        shuffle=True,

        num_workers=NUM_WORKERS,

        pin_memory=(DEVICE.type == "cuda"),

        drop_last=True,

        generator=generator

    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = SimCLR(
        projection_dim=PROJECTION_DIM
    ).to(DEVICE)

    criterion = NTXentLoss(
        temperature=TEMPERATURE
    )

    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY

    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(

        optimizer,

        T_max=EPOCHS

    )

    scaler = torch.amp.GradScaler(

        "cuda",

        enabled=(DEVICE.type == "cuda")

    )

    loss_history = []

    start_epoch = 0

    # --------------------------------------------------------
    # Resume interrupted training
    # --------------------------------------------------------

    if latest_checkpoint.exists():

        print("Resuming interrupted training...")

        checkpoint = torch.load(

            latest_checkpoint,

            map_location=DEVICE,

            weights_only=False

        )

        if checkpoint.get("seed") != seed:

            raise RuntimeError(
                "Checkpoint seed mismatch."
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

        loss_history = checkpoint["loss_history"]

        start_epoch = checkpoint["epoch"]

        generator.set_state(
            checkpoint["generator_state"]
        )

        random.setstate(
            checkpoint["python_rng_state"]
        )

        np.random.set_state(
            checkpoint["numpy_rng_state"]
        )

        torch.set_rng_state(
            checkpoint["torch_rng_state"]
        )

        if (
            torch.cuda.is_available()
            and checkpoint["cuda_rng_state"] is not None
        ):

            torch.cuda.set_rng_state_all(
                checkpoint["cuda_rng_state"]
            )

        print(
            f"Resuming from epoch {start_epoch + 1}"
        )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    for epoch in range(start_epoch, EPOCHS):

        model.train()

        total_loss = 0.0

        progress = tqdm(

            train_loader,

            desc=(
                f"Seed {seed} | "
                f"Epoch {epoch + 1}/{EPOCHS}"
            )

        )

        for views, _ in progress:

            view1, view2 = views

            view1 = view1.to(
                DEVICE,
                non_blocking=True
            )

            view2 = view2.to(
                DEVICE,
                non_blocking=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            with torch.amp.autocast(

                device_type=DEVICE.type,

                dtype=torch.float16,

                enabled=(DEVICE.type == "cuda")

            ):

                _, z1 = model(view1)

                _, z2 = model(view2)

                loss = criterion(
                    z1,
                    z2
                )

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

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        loss_history.append({

            "epoch": epoch + 1,

            "loss": average_loss,

            "learning_rate": current_lr,

            "seed": seed

        })

        print(
            f"\nSeed {seed} | "
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Average Loss: {average_loss:.4f}"
        )

        scheduler.step()

        # Save checkpoint after every epoch

        save_checkpoint(

            latest_checkpoint,

            epoch + 1,

            model,

            optimizer,

            scheduler,

            scaler,

            loss_history,

            generator

        )

        # Save CSV training history

        save_history(
            history_file,
            loss_history
        )

    # --------------------------------------------------------
    # Final model checkpoint
    # --------------------------------------------------------

    save_checkpoint(

        final_checkpoint,

        EPOCHS,

        model,

        optimizer,

        scheduler,

        scaler,

        loss_history,

        generator

    )

    print("\nSeed completed:", seed)

    print("Final checkpoint:", final_checkpoint)

    print(
        "Final loss:",
        f"{loss_history[-1]['loss']:.4f}"
    )


# ============================================================
# 9. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    print("=" * 65)

    print(
        "EXPERIMENT 26: MULTI-SEED SIMCLR PRETRAINING"
    )

    print("=" * 65)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("Epochs:", EPOCHS)

    print("Batch size:", BATCH_SIZE)

    print("Learning rate:", LEARNING_RATE)

    print("Temperature:", TEMPERATURE)

    print("Seeds:", SEEDS)

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    # Reuse existing seed 42 model

    prepare_seed_42()

    # Train remaining seeds

    for seed in SEEDS:

        if seed == 42:

            continue

        train_seed(seed)

    print("\n" + "=" * 65)

    print("EXPERIMENT 26 FINISHED")

    print("=" * 65)
