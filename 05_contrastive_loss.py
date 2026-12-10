
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 1. Configuration
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

batch_size = 16
projection_dim = 128
temperature = 0.5

print("=" * 50)
print("SIMCLR CONTRASTIVE LOSS")
print("=" * 50)

print("\nDevice:", device)

# ==========================================
# 2. Define NT-Xent Loss
# ==========================================

class NTXentLoss(nn.Module):

    def __init__(self, temperature=0.5):

        super().__init__()

        self.temperature = temperature

    def forward(self, z1, z2):

        batch_size = z1.shape[0]

        # Normalize feature vectors
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        # Combine both augmented views
        z = torch.cat([z1, z2], dim=0)

        # Calculate similarity matrix
        similarity = torch.matmul(
            z, z.T
        )

        # Apply temperature scaling
        similarity = similarity / self.temperature

        # Remove self-similarity
        mask = torch.eye(
            2 * batch_size,
            device=z.device,
            dtype=torch.bool
        )

        similarity = similarity.masked_fill(
            mask, float("-inf")
        )

        # Positive pair indices
        targets = (
            torch.arange(
                2 * batch_size,
                device=z.device
            ) + batch_size
        ) % (2 * batch_size)

        # Calculate cross entropy loss
        loss = F.cross_entropy(
            similarity,
            targets
        )

        return loss


# ==========================================
# 3. Create Test Projection Vectors
# ==========================================

z1 = torch.randn(
    batch_size,
    projection_dim,
    device=device,
    requires_grad=True
)

z2 = torch.randn(
    batch_size,
    projection_dim,
    device=device,
    requires_grad=True
)

print("\nTest Configuration:")

print("Batch size:", batch_size)
print("Projection dimension:", projection_dim)
print("Temperature:", temperature)

# ==========================================
# 4. Initialize Loss Function
# ==========================================

criterion = NTXentLoss(
    temperature=temperature
)

print("\nNT-Xent Loss initialized successfully!")

# ==========================================
# 5. Calculate Contrastive Loss
# ==========================================

loss = criterion(z1, z2)

print("\nContrastive Loss Results:")

print("Loss value:", round(loss.item(), 4))

# ==========================================
# 6. Test Backpropagation
# ==========================================

loss.backward()

print("\nGradient Verification:")

print("View 1 gradient available:",
      z1.grad is not None)

print("View 2 gradient available:",
      z2.grad is not None)

print("View 1 gradient norm:",
      round(z1.grad.norm().item(), 6))

print("View 2 gradient norm:",
      round(z2.grad.norm().item(), 6))

# ==========================================
# 7. Completion
# ==========================================

print("\n" + "=" * 50)

print("CONTRASTIVE LOSS TEST COMPLETED")

print("=" * 50)

print("\nNext stage: SimCLR Training Pipeline")
