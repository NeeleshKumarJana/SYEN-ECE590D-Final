# From OnHW to the pen

The teacher sees 13 sensor channels. The student sees only the six that correspond to the pen’s accelerometer and gyroscope. Both learn 52 letter classes. For the pen, I reuse the 128 values before the CNN’s output layer. The [Teensy classifier](../firmware/SyenFeatures/Adapt.h) joins those values with 26 distances to my handwriting to recognize capitals.

## Check the deployed weights

Run `python training/check_export.py` from the repository root with NumPy installed. It verifies the SHA-256 recorded in [Weights.h](../firmware/SyenFeatures/Weights.h) and looks for each of its 11 INT8 weight arrays in the supplied LiteRT file. These checks establish where the weights came from. They do not measure accuracy or establish identical runtime outputs.

## Train the two networks

Run the following commands from this directory. The original training scripts use CUDA and bfloat16. Use a CUDA-capable PyTorch environment with NumPy. The original run used PyTorch 2.9.1. The CPU interface check uses synthetic inputs and requires no dataset.

```powershell
python -m check_shapes
```

Obtain the writer-independent OnHW-chars fold `onhw2_both_indep_0` from the dataset provider under its terms. Place the trusted files `X_train.npy`, `y_train.npy`, `X_test.npy` and `y_test.npy` under `datasets/onhw_indep_fold0/`. The loader expects the original variable-length recordings. Keep the official test set separate.

```powershell
python -m scripts.create_splits
python -m scripts.train_teacher --epochs 15 --run-name teacher_fold0_15epochs
python -m scripts.train_student_kd
```

1. [Split and normalize](scripts/create_splits.py). After removing empty recordings, the original split used 20,976 training and 2,340 validation examples. This command regenerates the index file and overwrites the supplied training configuration. [Preprocessing](src/data/preprocess.py) pads short strokes and resamples long ones to 256 time steps.
2. [Train the Transformer](src/models/teacher.py). The training script saves the best validation checkpoint to `results/teacher_fold0_15epochs/best_teacher.pt`. The run name matters because the next script loads that path.
3. [Distill the CNN](scripts/train_student_kd.py). A frozen teacher supplies logits for the training samples. The [student](src/models/student.py) uses channels 0, 1, 2, 6, 7 and 8. Its loss gives equal weight to label cross-entropy and temperature-scaled KL divergence at T = 3. The best checkpoint goes to `results/student_6ch_distilled_v1/best_student.pt`.

## Export and evaluate

Install ONNX and ONNX Runtime in the training environment. The [inference wrapper](src/models/student_inference.py) takes a fixed-size signal and a pooling mask. The following commands export the distilled student and prepare 624 representative inputs for LiteRT calibration.

```powershell
python -m scripts.export_embedded_onnx
python -m scripts.prepare_litert_calibration
python -m scripts.prepare_litert_int8
```

**Conversion boundary.** The original external ONNX-to-LiteRT command and the generator for the Teensy weight header were absent from the source archive. The repository includes the resulting pen model and header. Calibration alone does not produce a new firmware image.

**OnHW evaluation.** The original [evaluation script](scripts/evaluate_official_test.py) also loads a supervised baseline and a QDQ model. Run these commands to supply its required inputs. The baseline is independent of distillation. QDQ is an evaluation format only.

```powershell
python -m scripts.train_student
python -m scripts.quantize_embedded_onnx
python -m scripts.evaluate_official_test
python -m scripts.prepare_official_litert_test
```

The LiteRT checks require NumPy and `ai-edge-litert`. The verification script also imports ONNX Runtime. Restore these files under `results/` before running the corresponding checks.

| Directory | Expected files |
| --- | --- |
| `student_6ch_litert/` | `student_embedded_fp32_float32.tflite` |
| `student_6ch_litert_int8_attempt/` | `student_embedded_fp32_integer_quant.tflite` and `student_embedded_fp32_full_integer_quant.tflite` |

Only the first integer variant is included here, next to this README. Copy it to the indicated directory for verification. The original FP32 and full-integer benchmark files must be supplied separately.

```powershell
python -m scripts.verify_litert_int8
python -m scripts.evaluate_official_litert_int8
```

The [official LiteRT evaluation](scripts/evaluate_official_litert_int8.py) uses the **full_integer_quant** file. The Teensy header matches **integer_quant**. Their hashes differ. The reported full-integer benchmark therefore cannot establish the pen’s accuracy. The [four-session evaluation](../docs/EVALUATION.md) covers the personalized Joint classifier separately.
