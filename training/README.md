# Original OnHW training scope

The available teacher script and six-channel adapter come from the original training project. They are included for inspection. They depend on its src package, data split, configuration and separately obtained OnHW data. Run the teacher script as a module from the original training root, with its own PyTorch environment. The Studio environment only needs NumPy and pyserial.

The original experiment used a 10-layer, 8-head Transformer with 13 inputs per time step and 52 output classes. The student was a six-channel residual 1D CNN trained using true labels and softened teacher targets with temperature 3 and mixing coefficient 0.5. The supervised and distilled student accuracies were 67.32% and 70.70% on the reported OnHW test. The FP32 and INT8 LiteRT exports scored 70.79% and 70.27%.

This snapshot provides the deployed inference weights in firmware/SyenFeatures/Weights.h and the personalization training code in experiments/study.py. Full teacher-to-student training and conversion are not reproduced here. The embedded weights identify an integer export whose file digest differs from the full-integer benchmark export. Their binary equivalence has not been established. The firmware host test verifies the stored CNN probe outputs.

Dataset reference: OnHW-chars, On-Device Handwriting Recognition, writer-independent fold 0. Obtain the dataset under its original terms. No OnHW source recordings are included.
