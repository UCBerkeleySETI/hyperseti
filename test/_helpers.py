"""Shared synthetic observation and hit-table helpers for CPU/GPU tests."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from hyperseti.processing.screening import SCREEN_FLAGS


def _make_synthetic_h5(
    path: Path,
    n_time: int = 16,
    n_beam: int = 2,
    n_chan: int = 512,
    fch1: float = 1420.0,
    foff: float = -1e-6,
    tsamp: float = 10.0,
    tstart: float = 60000.0,
    source: str = "SYNTH_SRC",
):
    rng = np.random.default_rng(7)
    data = rng.normal(100.0, 2.0, size=(n_time, n_beam, n_chan)).astype("float32")
    # Inject a drifting tone in beam 0 around chan 256 and in beam 1 around chan 300
    for t in range(n_time):
        c0 = 256 + int(round(0.5 * t))
        if 0 <= c0 < n_chan:
            data[t, 0, c0] += 50.0
        c1 = 300 - int(round(0.25 * t))
        if 0 <= c1 < n_chan:
            data[t, 1, c1] += 40.0

    with h5py.File(path, "w") as h5:
        dset = h5.create_dataset("data", data=data)
        dset.attrs["source_name"] = source
        dset.attrs["tstart"] = tstart
        dset.attrs["tsamp"] = tsamp
        dset.attrs["fch1"] = fch1
        dset.attrs["foff"] = foff
        dset.attrs["src_raj"] = 12.0
        dset.attrs["src_dej"] = -30.0
        dset.attrs["telescope_id"] = 6
    return data


def _make_hits_df(
    fch1: float = 1420.0,
    foff: float = -1e-6,
    tsamp: float = 10.0,
    n_time: int = 16,
):
    duration = n_time * tsamp
    return pd.DataFrame({
        "drift_rate": [-0.5 * (foff * 1e6) / tsamp, 0.0, 0.25 * (foff * 1e6) / tsamp],
        "f_start": [fch1 + 256 * foff, fch1 + 10 * foff, fch1 + 300 * foff],
        "snr": [50.0, 30.0, 40.0],
        "driftrate_idx": [4, 2, 1],
        "channel_idx": [256, 10, 300],
        "gulp_channel_idx": [256, 10, 300],
        "beam_idx": [0, 0, 1],
        "boxcar_size": [1, 1, 2],
        "extent_lower": [-1, 0, -1],
        "extent_upper": [1, 0, 2],
        "duration": [duration, duration, duration],
        "f_end": [
            fch1 + 256 * foff + (-0.5 * (foff * 1e6) / tsamp) * duration / 1e6,
            fch1 + 10 * foff,
            fch1 + 300 * foff + (0.25 * (foff * 1e6) / tsamp) * duration / 1e6,
        ],
        "hit_sk": [0.95, 1.1, 12.0],
        "blk_sk": [1.01, 1.02, 2.5],
        "flag_frac": [0.0, 0.0, 0.1],
        "screen_pass": [True, True, False],
        "screen_flags": [0, 0, SCREEN_FLAGS["blk_sk"] | SCREEN_FLAGS["hit_sk"]],
        "b0_gulp_mean": [100.0, 0.0, 100.0],
        "b0_gulp_std": [2.0, 2.0, 2.0],
        "b1_gulp_mean": [100.0, 100.0, 100.0],
        "b1_gulp_std": [2.0, 2.0, 2.0],
        "n_poly": [1, 1, 1],
        "b0_gulp_poly_c0": [0.0, 0.0, 0.0],
        "b0_gulp_poly_c1": [0.0, 0.0, 0.0],
        "b1_gulp_poly_c0": [0.0, 0.0, 0.0],
        "b1_gulp_poly_c1": [0.0, 0.0, 0.0],
        "note": ["carrier", "edge", "rfi"],
    })
