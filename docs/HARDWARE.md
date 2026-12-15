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

From the repository root, generate the normalization header using the included OnHW configuration.

```powershell
$env:SYEN_ROOT = (Resolve-Path .\training).Path
python firmware/prepare.py
```

The script verifies the channel statistics and label order against fingerprint `fa980606c916e012` and writes `firmware/SyenFeatures/LocalHead.h`. No OnHW recordings are needed for this step.

The sketch also needs `Bank.h` from the [personalized build](../README.md#restoring-a-personalized-build). This file contains writer-specific data and is excluded from the public repository. The synthetic test bank cannot reproduce the demo.

Open the extracted folder's `firmware/SyenFeatures/SyenFeatures.ino` in Arduino IDE. The reference setup used Teensy core 1.60.0, Teensy 4.1, 600 MHz and USB Serial. Keep every header alongside the sketch. Verify, upload and close Serial Monitor. The sketch uses Wire and configures both sensors at 104 Hz. The fixed capture includes a 350 ms lead-in, a 1.75 s writing interval and a 300 ms settling interval.

If the board reports a CNN self-test or training error, check that the generated headers and weights are from the same build. If a device is busy, close older Studio instances. Gesture enrollment requires exclusive access to the port.
