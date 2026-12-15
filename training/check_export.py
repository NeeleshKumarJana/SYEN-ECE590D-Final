"""Check the link between the archived LiteRT export and Teensy weight arrays."""
from hashlib import sha256
from pathlib import Path
import re

import numpy as np

here = Path(__file__).resolve().parent
model = (here / "student_embedded_fp32_integer_quant.tflite").read_bytes()
header = (here.parent / "firmware/SyenFeatures/Weights.h").read_text()
assert header.splitlines()[0] == "// Derived from SYEN sha256 " + sha256(model).hexdigest()
arrays = re.findall(r"int8_t (w\d+)\[\] SYEN_ROM = \{([^}]+)", header)
assert len(arrays) == 11
for name, data in arrays:
    weights = np.fromstring(data.strip().rstrip(","), dtype=np.int8, sep=",")
    assert weights.size and weights.tobytes() in model, name
print("Verified model SHA-256 and all 11 INT8 weight arrays.")
