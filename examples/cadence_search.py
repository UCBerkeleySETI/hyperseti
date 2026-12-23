"""cadence_search.py: ON-OFF cadence event search & RFI screening example.

Demonstrates both:
  1. Pure CPU execution on a synthetic ABACAD cadence (`find_events`,
     `SeticoreEventSearch`, `HDBSCANEventSearch`, `screen_hits`, and `plot_event`).
  2. How to run an end-to-end GPU cadence search (`find_et_cadence`) on real
     `.h5` / `.fil` files on a CUDA machine.

Run directly without a GPU:
    python examples/cadence_search.py
"""
import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.time import Time

import hyperseti
from hyperseti import HitDatabase, from_metadata
from hyperseti.cadence import HDBSCANEventSearch, Scan, find_events, parse_cadence


FCH1_MHZ = 1420.0
DF_HZ = 2.79
DT_S = 18.0
N_TIME = 16
N_CHAN = 512


def _drift_freq(f0_mhz: float, drift_hz_s: float, t_s: float) -> float:
    return f0_mhz + drift_hz_s * t_s / 1e6


def build_synthetic_cadence():
    """Construct an ABACAD synthetic cadence with an ON-only signal, RFI, and dummy data arrays."""
    times = [0, 300, 600, 900, 1200, 1500]
    on_flags = parse_cadence('ABACAD', len(times))

    # True ON-only signal + persistent ON/OFF RFI + zero-drift DC spike within [0, N_CHAN)
    f_sig, d_sig = FCH1_MHZ + 220 * DF_HZ / 1e6, 0.25
    f_rfi, d_rfi = FCH1_MHZ + 80 * DF_HZ / 1e6, -0.20
    f_dc = FCH1_MHZ + 40 * DF_HZ / 1e6

    rng = np.random.default_rng(7)
    scans = []
    data_arrays = []
    for idx, (t_s, is_on) in enumerate(zip(times, on_flags)):
        rows = [
            [_drift_freq(f_rfi, d_rfi, t_s), d_rfi, 28.0, 12.0, 0],
            [f_dc, 0.0, 500.0, 0.05, 0],
        ]
        if is_on:
            rows.append([_drift_freq(f_sig, d_sig, t_s), d_sig, 42.0, 0.45, 0])

        df = pd.DataFrame(rows, columns=['f_start', 'drift_rate', 'snr', 'ddsk', 'beam_idx'])
        scans.append(
            Scan(
                hits=df,
                tstart=60000.0 + t_s / 86400.0,
                tsamp=DT_S,
                n_time=N_TIME,
                fch1=FCH1_MHZ,
                foff=DF_HZ / 1e6,
                n_chan=N_CHAN,
                is_on=is_on,
                source='TARGET' if is_on else f'OFF_{idx}',
                filename=f'cadence_scan_{idx}.h5',
            )
        )

        # Synthetic spectrogram for plot_event visualization
        cube = rng.normal(0.0, 1.0, size=(N_TIME, 1, N_CHAN)).astype('float32')
        if is_on:
            for ti in range(N_TIME):
                ch = int(round((_drift_freq(f_sig, d_sig, t_s + ti * DT_S) - FCH1_MHZ) * 1e6 / DF_HZ))
                if 0 <= ch < N_CHAN:
                    cube[ti, 0, ch] += 15.0
        md = {
            'frequency_start': FCH1_MHZ * u.MHz,
            'time_start': Time(scans[-1].tstart, format='mjd'),
            'time_step': DT_S * u.s,
            'frequency_step': DF_HZ * u.Hz,
            'dims': ('time', 'beam_id', 'frequency'),
        }
        data_arrays.append(from_metadata(cube, md))
    return scans, data_arrays


def main():
    print(f"hyperseti {hyperseti.__version__} (HAS_CUPY={hyperseti.HAS_CUPY})")
    scans, data_arrays = build_synthetic_cadence()

    # 1. Screen hits against GBT seticore2 RFI rules (CPU-only)
    screened_scan0 = hyperseti.screen_hits(scans[0].hits, 'gbt_seticore2', telescope='GBT')
    print("\n--- Screened ON scan 0 hits ---")
    print(screened_scan0[['f_start', 'drift_rate', 'snr', 'screen_pass', 'screen_flags']])

    # 2. Seticore event search (multi-beam aware + drift-interval OFF veto)
    ev_seticore = find_events(scans, method='seticore', wiggle_on=10, wiggle_off=25, max_drift_diff=0.05)
    print(f"\n--- SeticoreEventSearch: {ev_seticore['event_id'].nunique()} event(s) ---")
    print(ev_seticore[['event_id', 'scan_idx', 'f_start', 'drift_rate', 'snr', 'beam_idx']])

    # 3. HDBSCAN midpoint + SK/property event search and full hit labeling
    hdb = HDBSCANEventSearch(drift_tol=0.05, ddsk_tol=0.75)
    labeled = hdb.label_hits(scans)
    ev_hdbscan = hdb.find_events(scans)
    print(f"\n--- HDBSCANEventSearch: {ev_hdbscan['event_id'].nunique()} event(s) ---")
    print(labeled[['scan_idx', 'is_on', 'f_start', 'drift_rate', 'rfi_reason', 'is_event']])

    # 4. Save/inspect with HitDatabase & plot_event using synthetic DataArrays
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, 'cadence.hitdb')
        with HitDatabase(db_path, mode='a') as db:
            for i, sc in enumerate(scans):
                db.add_obs(f'scan_{i}', sc.hits, input_filename=sc.filename)
            print("\n--- HitDatabase summary ---")
            print(db.summary()[['obs_id', 'n_hits', 'max_snr']])

        fig, axes = hyperseti.plot_event(
            ev_seticore, scans, event_id=0, padding=32, data_arrays=data_arrays,
        )
        out_png = os.path.join(tmpdir, 'event_0.png')
        fig.savefig(out_png)
        plt.close(fig)
        print(f"Saved sample event plot to {out_png}")

    # 5. Equivalent GPU cadence workflow on real HDF5/Filterbank files:
    #
    # from hyperseti.cadence import find_et_cadence
    # config = hyperseti.default_config('cadence')   # 'optimal' plan, for accurate drift extrapolation
    # events, scans = find_et_cadence(
    #     ['on1.h5', 'off1.h5', 'on2.h5', 'off2.h5', 'on3.h5', 'off3.h5'],
    #     config,
    #     pattern='ABACAD',
    #     off_threshold=10.0,
    #     method='hdbscan',
    #     method_kwargs={'drift_tol': 0.05, 'ddsk_tol': 0.75},
    #     gulp_size=2**18,
    # )


if __name__ == '__main__':
    main()
