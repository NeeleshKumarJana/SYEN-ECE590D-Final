import numpy as np

from src.data.preprocess import transform


ONHW_IMU_CHANNELS = [0, 1, 2, 6, 7, 8]


class OnHWSixChannelAdapter:
    """
    Convert raw six-channel OnHW IMU signals into the
    exact input format expected by Syen's INT8 model.

    This adapter expects OnHW sensor units, NOT
    uncalibrated Arduino readings.
    """

    def __init__(self, config):
        self.config = config

        if int(config["channels"]) != 13:
            raise ValueError("Expected 13-channel training configuration")

        self.mean = np.asarray(
            config["mean"], dtype=np.float32
        )

        if self.mean.shape != (13,):
            raise ValueError("Unexpected training mean shape")

    def prepare(self, raw6):
        raw6 = np.asarray(raw6, dtype=np.float32)

        if raw6.ndim != 2 or raw6.shape[1] != 6:
            raise ValueError(
                "Expected raw six-channel data shaped (N, 6)"
            )

        if len(raw6) == 0:
            raise ValueError("Empty sensor recording")

        if not np.isfinite(raw6).all():
            raise ValueError("Non-finite sensor values")

        # Reconstruct the 13-channel input interface.
        # Unused channels are filled with training means.
        # They are discarded before model inference.
        proxy13 = np.broadcast_to(
            self.mean, (len(raw6), 13)
        ).copy()

        proxy13[:, ONHW_IMU_CHANNELS] = raw6

        # Reuse the ORIGINAL training transformation.
        normalized13, valid_mask = transform(
            proxy13, self.config
        )

        normalized13 = np.asarray(
            normalized13, dtype=np.float32
        )

        valid_mask = np.asarray(
            valid_mask, dtype=bool
        )

        if normalized13.shape != (256, 13):
            raise RuntimeError("Unexpected normalized shape")

        if valid_mask.shape != (256,):
            raise RuntimeError("Unexpected valid mask shape")

        imu = normalized13[
            :, ONHW_IMU_CHANNELS
        ].T[None, :, :].copy()

        valid_length = int(valid_mask.sum())

        pool_length = (valid_length + 15) // 16

        pool = (
            np.arange(16)[None, :] < pool_length
        ).astype(np.float32)

        return imu, pool
