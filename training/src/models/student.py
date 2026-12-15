import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=2):
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=5, stride=stride,
            padding=2, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)

        self.conv2 = nn.Conv1d(
            out_channels, out_channels,
            kernel_size=3, padding=1,
            bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.skip = nn.Sequential(
            nn.Conv1d(
                in_channels, out_channels,
                kernel_size=1, stride=stride,
                bias=False
            ),
            nn.BatchNorm1d(out_channels)
        )

    def forward(self, x):
        residual = self.skip(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class IMUStudent(nn.Module):
    def __init__(self, input_channels=6, num_classes=52):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(
                input_channels, 48,
                kernel_size=7, stride=2,
                padding=3, bias=False
            ),
            nn.BatchNorm1d(48),
            nn.ReLU()
        )

        self.blocks = nn.Sequential(
            ResidualBlock(48, 64),
            ResidualBlock(64, 96),
            ResidualBlock(96, 128)
        )

        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x, valid_mask):
        if x.ndim != 3 or x.shape[-1] != 6:
            raise ValueError("Expected input [batch, time, 6]")

        if valid_mask.shape != x.shape[:2]:
            raise ValueError("Invalid mask dimensions")

        valid_mask = valid_mask.bool()
        lengths = valid_mask.sum(dim=1)

        if not torch.all(lengths > 0):
            raise ValueError("Empty recording")

        x = x.masked_fill(~valid_mask.unsqueeze(-1), 0)
        x = x.transpose(1, 2)

        x = self.stem(x)
        x = self.blocks(x)

        # Four stride-2 reductions: total factor 16.
        output_lengths = (lengths + 15) // 16
        positions = torch.arange(
            x.shape[-1], device=x.device
        )

        output_mask = (
            positions.unsqueeze(0) <
            output_lengths.unsqueeze(1)
        )

        weights = output_mask.unsqueeze(1).to(x.dtype)

        pooled = (x * weights).sum(dim=-1)
        pooled = pooled / weights.sum(dim=-1).clamp(min=1)

        return self.classifier(pooled)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = IMUStudent().to(device)

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    teacher_parameters = 12478708

    print("\n========== COMPACT STUDENT ==========")
    print("Device:", device)
    print("Student parameters:", f"{parameters:,}")
    print(
        "Reduction factor:",
        f"{teacher_parameters / parameters:.2f}x"
    )
    print(
        "Estimated INT8 weight size:",
        f"{parameters / (1024**2):.3f} MiB"
    )

    x = torch.randn(4, 256, 6, device=device)

    mask = torch.zeros(
        4, 256, dtype=torch.bool, device=device
    )

    mask[0, :40] = True
    mask[1, :80] = True
    mask[2, :128] = True
    mask[3, :256] = True

    logits = model(x, mask)

    targets = torch.tensor(
        [0, 1, 2, 3], device=device
    )

    loss = F.cross_entropy(logits, targets)
    loss.backward()

    print("Output shape:", tuple(logits.shape))
    print("Loss:", round(loss.item(), 4))
    print(
        "All logits finite:",
        bool(torch.isfinite(logits).all())
    )
    print("Backward pass successful!")
