
import torch
import torch.nn as nn
import torchvision.models as models

# ==========================================
# 1. Device Configuration
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 50)
print("SIMCLR MODEL DEVELOPMENT")
print("=" * 50)

print("\nDevice:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "Total GPU Memory:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / (1024 ** 3), 2
        ), "GB"
    )

# ==========================================
# 2. Define SimCLR Model
# ==========================================

class SimCLR(nn.Module):

    def __init__(self, projection_dim=128):

        super(SimCLR, self).__init__()

        # ResNet-18 backbone
        self.encoder = models.resnet18(
            weights=None
        )

        # Modify first convolution for CIFAR-10
        self.encoder.conv1 = nn.Conv2d(
            3, 64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        # Remove max pooling
        self.encoder.maxpool = nn.Identity()

        # Get feature dimension
        feature_dim = self.encoder.fc.in_features

        # Remove original classification layer
        self.encoder.fc = nn.Identity()

        # Projection Head
        self.projector = nn.Sequential(

            nn.Linear(feature_dim, 512),

            nn.ReLU(),

            nn.Linear(512, projection_dim)

        )

    def forward(self, x):

        # Extract features
        features = self.encoder(x)

        # Project features
        projections = self.projector(features)

        return features, projections


# ==========================================
# 3. Initialize Model
# ==========================================

model = SimCLR(
    projection_dim=128
).to(device)

print("\nModel created successfully!")

# ==========================================
# 4. Test Model
# ==========================================

batch_size = 16

dummy_images = torch.randn(
    batch_size, 3, 32, 32
).to(device)

model.eval()

with torch.no_grad():

    features, projections = model(dummy_images)

print("\nModel Test Results:")

print("Input shape:", dummy_images.shape)

print("Feature shape:", features.shape)

print("Projection shape:", projections.shape)

# ==========================================
# 5. Model Information
# ==========================================

total_parameters = sum(
    p.numel() for p in model.parameters()
)

trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("\nModel Information:")

print("Total parameters:", f"{total_parameters:,}")

print("Trainable parameters:", f"{trainable_parameters:,}")

# ==========================================
# 6. GPU Memory Information
# ==========================================

if torch.cuda.is_available():

    allocated = torch.cuda.memory_allocated() / (1024 ** 2)

    reserved = torch.cuda.memory_reserved() / (1024 ** 2)

    print("\nGPU Memory:")

    print("Allocated:", round(allocated, 2), "MB")

    print("Reserved:", round(reserved, 2), "MB")

print("\n" + "=" * 50)
print("SIMCLR MODEL DEVELOPMENT COMPLETED")
print("=" * 50)

print("Next stage: Contrastive Learning Loss")
