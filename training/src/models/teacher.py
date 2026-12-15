import math
import torch
import torch.nn as nn


class IMUTransformerTeacher(nn.Module):
    def __init__(
        self,
        input_channels=13,
        num_classes=52,
        d_model=320,
        n_heads=8,
        num_layers=10,
        ff_dim=1280,
        max_len=256,
        dropout=0.1,
    ):
        super().__init__()

        self.max_len = max_len
        self.input_channels = input_channels

        # Local motion feature extraction
        self.conv = nn.Sequential(
            nn.Conv1d(input_channels, 128, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(128, 128, 5, padding=2),
            nn.GELU(),
        )

        self.projection = nn.Linear(128, d_model)

        # Sinusoidal positional encoding
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) *
            (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer(
            "positional_encoding",
            pe.unsqueeze(0),
            persistent=False,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x, valid_mask):
        # x: [batch, time, channels]
        # valid_mask: [batch, time], True = real data

        if x.ndim != 3:
            raise ValueError("Expected [batch, time, channels]")

        batch, steps, channels = x.shape

        if channels != self.input_channels:
            raise ValueError("Incorrect channel count")

        if steps > self.max_len:
            raise ValueError("Sequence exceeds max_len")

        if valid_mask.shape != (batch, steps):
            raise ValueError("Incorrect mask shape")

        valid_mask = valid_mask.bool()

        if not valid_mask.any(dim=1).all():
            raise ValueError("Empty sequence detected")

        # Mask padded inputs before convolution
        x = x.masked_fill(~valid_mask.unsqueeze(-1), 0)

        x = x.transpose(1, 2)
        x = self.conv(x)
        x = x.transpose(1, 2)

        x = self.projection(x)
        x = x + self.positional_encoding[:, :steps]

        x = self.encoder(
            x,
            src_key_padding_mask=~valid_mask,
        )

        # Mask-aware temporal pooling
        weights = valid_mask.unsqueeze(-1).to(x.dtype)
        pooled = (x * weights).sum(dim=1)
        pooled = pooled / weights.sum(dim=1).clamp(min=1)

        return self.head(pooled)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = IMUTransformerTeacher().to(device)

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Device:", device)
    print("Trainable parameters:", f"{parameters:,}")
    print("Parameters in millions:", round(parameters / 1e6, 3))

    # Synthetic forward-pass test, not training
    x = torch.randn(2, 256, 13, device=device)

    mask = torch.zeros(2, 256, dtype=torch.bool, device=device)
    mask[0, :50] = True
    mask[1, :110] = True

    model.eval()

    with torch.no_grad():
        logits = model(x, mask)

    print("Input shape:", tuple(x.shape))
    print("Output shape:", tuple(logits.shape))
    print("All outputs finite:", bool(torch.isfinite(logits).all()))
    print("Forward pass successful!")
