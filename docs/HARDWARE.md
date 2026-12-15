# Hardware and firmware

The tested assembly used a Teensy 4.1, SparkFun LSM6DSO breakout and a USB data cable. Secure the sensor to the pen in the same orientation as the recordings. The reference firmware expects I²C address 0x6B and WHO_AM_I 0x6C.

| Teensy 4.1 | SparkFun breakout |
| --- | --- |
| 3.3 V | 3.3 V |
| GND | GND |
| Pin 18 | SDA |
| Pin 19 | SCL |

## Existing board

If Studio reports a connected ASK1 board, skip reflashing. A question mark sent over USB serial requests status. Expect the identifiers `SYFEAT1 fa980606c916e012 feature312 ASK1` and a READY suffix. Close any serial monitor before launching Studio.

## Fresh build

First restore Bank.h using the README. The sketch also requires the generated file `firmware/SyenFeatures/LocalHead.h`. If it is missing, copy it from the working ASK1 sketch or generate it from the original project in PowerShell.

```powershell
$env:SYEN_ROOT = 'C:\Syen_590D'
python firmware/prepare.py
```

The generator reads `configs/onhw_fold0_trainval.json` under that root, selects channels 0, 1, 2, 6, 7 and 8, and checks the normalization and label-map fingerprint. It needs no external model file because the sketch already contains Weights.h. Without the original configuration or matching generated header, a fresh sensor build is incomplete. Never substitute arbitrary normalization values.

Open the extracted folder's `firmware/SyenFeatures/SyenFeatures.ino` in Arduino IDE. The reference setup used Teensy core 1.60.0, Teensy 4.1, 600 MHz and USB Serial. Keep every header alongside the sketch. Verify, upload and close Serial Monitor. The sketch uses Wire and configures both sensors at 104 Hz. The fixed capture includes a 350 ms lead-in, a 1.75 s writing interval and a 300 ms settling interval.

If the board reports a CNN self-test or training error, check that the generated headers and weights are from the same build. If a device is busy, close older Studio instances. Gesture enrollment requires exclusive access to the port.
