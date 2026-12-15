# SYEN
**On-device handwriting recognition with a Teensy 4.1 and a six-axis IMU**

Neelesh Kumar Jana · UMass Amherst · ECE 590D On-Device Deep Learning

I built SYEN to recognize handwriting from the motion of a pen. For each capital letter, the Teensy 4.1 combines features from a quantized CNN with dynamic time warping (DTW) distances to my recorded strokes. It sends its prediction to Studio over USB.

## Live demonstration

In this demo, I write **WHAT IS AN LLM** one letter at a time and draw **∞** to send the question to Qwen. The answer appears in Studio at about **2:50**.

https://github.com/user-attachments/assets/f9e03071-6291-4191-beaa-84c9d51b0c50

> **Public source release.** The embedded CNN, classifier code and evaluation predictions are included. The author’s motion traces, derived template banks and personal gesture files are excluded. An already-programmed ASK1 board can stream its Joint predictions directly to Studio. The original personalized model requires the separate data described below.

## Verify without a pen

Use Python 3.11. Run these commands from the repository root in Windows PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe studio/check.py
.\.venv\Scripts\python.exe experiments/verify.py
```

On Linux or macOS, create the environment with `python3 -m venv .venv` and use `.venv/bin/python` in place of the Windows interpreter path. The optional `python tests/firmware.py` check requires a C++17 compiler named `g++`.

| Check | What it exercises |
| --- | --- |
| [Studio smoke test](studio/check.py) | Simulated USB strokes and Ollama responses, gesture handling, one-time submission and local HTTP server |
| [Session replay](experiments/verify.py) | Checks the saved trial-level results. Add `--replay` only with the private study files. |
| [Kernel model](experiments/kernel.py) | With local training inputs, recomputes all 362 × 362 motion similarities and exports new coefficients |
| [Firmware host test](tests/firmware.py) | Runs embedded CNN probes, DTW identity and final-layer training on the host CPU |

Without Bank.h the host test trains on temporary synthetic data to check the code path. It does not reproduce the reported accuracy. The host test skips raw sensor encoding when the original configuration is unavailable. It does not validate I²C, USB timing or board compilation. Generated results go to `experiments/results/`.

## Run the physical demo

1. Follow [hardware and firmware setup](docs/HARDWARE.md). Keep a working ASK1 board as is. Close Arduino Serial Monitor before connecting Studio.
2. Install the dependencies above. Run `Start.cmd` on Windows or `python studio/studio.py` in the activated environment. Open the loopback URL printed in the terminal if the browser does not open.
3. In **Settings**, select the Teensy serial port. Rest the tip on paper, press Enter, wait for the cue, write one capital within 1.75 seconds and hold still. Space inserts a word break. Backspace undoes a letter.
4. Open **Model predictions**. **Joint net** is the board output. **SYEN final** follows Joint unless you restore the personal letter bank. A missing gesture file does not prevent letter capture.
5. Optional local assistant (requires the restored `studio/letters.npz`): install Ollama, run `ollama pull qwen2.5:3b` and start Ollama. Put your own `submit.npy` in `studio/` or close Studio and run `python tools/enroll.py COM4` with your actual port. Record several ∞ examples, save each with **y**, quit with **q** and reopen Studio. After writing a question, use Shift+Enter and draw ∞. A rejected gesture in this mode leaves the text unchanged.

## Restoring a personalized build

For a fresh board build, supply the matching normalization header as described in [hardware setup](docs/HARDWARE.md). Place the original `strokes.npz` and `extra.npz` under `experiments/`. Run `python experiments/study.py` and `python experiments/kernel.py`. Copy the generated `experiments/results/Bank.h` into `firmware/SyenFeatures/` and `experiments/results/letters.npz` into `studio/` before flashing and restarting. Keep these files local. Without these data, you can still run the public checks above.

## Recognition pipeline

**Training.** A 13-channel Transformer trained on OnHW provides soft targets for a six-channel residual CNN. The student uses acceleration and angular velocity, with 228,660 parameters. The firmware embeds integer CNN weights. See [training scope](training/README.md) for source availability.

**Personalization.** The board extracts a 128-value CNN representation and 26 dynamic time warping (DTW) scores. It concatenates those vectors into a 154-input classifier with hidden layers of 64 and 32 units and 26 outputs. On startup, the board runs 40 gradient updates on each classifier's last layer using cached activations. The Joint output layer has 858 trainable parameters. The CNN remains frozen.

**Studio.** By default, Studio displays the Teensy’s Joint prediction. With the optional 362-stroke bank loaded, Studio scores the 48 × 6 trace using kernel ridge regression, adds 0.10 to the board’s candidate and displays the highest-scoring letter. This can change the result. A separate IMU matcher detects ∞. Qwen runs locally through Ollama.

## Results and scope

| Experiment | Result | Evaluation |
| --- | ---: | --- |
| Distilled student | 70.70% | Reported OnHW fold 0, 7,956 recordings, 52 classes |
| INT8 LiteRT export | 70.27% | Same OnHW benchmark, reported separately from the board |
| Five-letter transfer pilot | 8 to 15 correct out of 20 | Same held-out strokes before and after fitting a personal head |
| Joint classifier | **256/312 (82.1%)** | Offline four-session replay, one writer, 26 capitals |
| Teensy processing | **95.5 ms median** | 50 live captures, excludes acquisition and response generation |

The OnHW and personal experiments have different writers and class counts. The session result measures the Joint design on held-out strokes. The complete 362-example Studio model still needs independent evaluation. See [experimental protocol](docs/EVALUATION.md).

## Source map

- [Teensy sketch and headers](firmware/SyenFeatures/) contain the sensor driver, quantized model and adaptation code.
- [Studio](studio/) contains the local web interface and serial bridge.
- [Experiments](experiments/) contains archived predictions and training, replay and scoring scripts.
- [Training](training/) contains the available original training and preprocessing sources.
