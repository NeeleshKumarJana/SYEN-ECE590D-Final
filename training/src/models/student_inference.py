import torch
import torch.nn as nn


class IMUStudentEmbedded(nn.Module):
    """
    Fixed-length inference wrapper for the trained IMUStudent.

    imu:       [batch, 256, 6], zero-padded
    pool_mask: [batch, 16], float32 (1=valid, 0=padding)
    """

    def __init__(self, student):
        super().__init__()

        self.stem = student.stem
        self.blocks = student.blocks
        self.classifier = student.classifier

    def forward(self, imu, pool_mask):
        features = imu.transpose(1, 2)

        features = self.stem(features)
        features = self.blocks(features)

        weights = pool_mask.unsqueeze(1)

        pooled = (features * weights).sum(dim=-1)
        pooled = pooled / weights.sum(dim=-1).clamp(min=1)

        return self.classifier(pooled)
