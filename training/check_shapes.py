"""Exercise the original model interfaces on a padded synthetic stroke."""
import json
from pathlib import Path

import numpy as np
import torch

from src.data.preprocess import transform
from src.models.student import IMUStudent
from src.models.student_inference import IMUStudentEmbedded
from src.models.teacher import IMUTransformerTeacher

config = json.loads((Path(__file__).parent / "configs/onhw_fold0_trainval.json").read_text())
signal, mask = transform(np.zeros((79, 13)), config)
x = torch.from_numpy(signal)[None]
valid = torch.from_numpy(mask)[None]
imu = x[:, :, [0, 1, 2, 6, 7, 8]]
pool = valid.reshape(1, 16, 16).any(dim=2).float()
teacher = IMUTransformerTeacher().eval()
student = IMUStudent().eval()
with torch.inference_mode():
    target = teacher(x, valid)
    prediction = student(imu, valid)
    embedded = IMUStudentEmbedded(student).eval()(imu, pool)
    assert target.shape == prediction.shape == (1, 52)
    assert torch.isfinite(target).all()
    torch.testing.assert_close(embedded, prediction)
print("Teacher and student outputs agree in shape. Student wrapper matches.")
