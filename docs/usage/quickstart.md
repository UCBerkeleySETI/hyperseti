# Quickstart

## Installation

Hyperseti requires **Python 3.11 or above**. Searching data with the CUDA dedoppler kernels (`find_et`, `findET`) requires an NVIDIA GPU and `cupy`, while analysis, plotting, screening, cadence event search, and file conversion work on **CPU without CuPy**.

### CPU-only (laptop / no GPU)

Installing `hyperseti` on its own does not require or install `cupy`:

```bash
pip install git+https://github.com/UCBerkeleySETI/hyperseti
```

Add optional Cap'n Proto `.hits` support if desired (and `jupyterlab` + `ipywidgets` for interactive notebook browsing):

```bash
pip install "hyperseti[capnp] @ git+https://github.com/UCBerkeleySETI/hyperseti"
```

### With an NVIDIA GPU (CUDA)

Install a matching CuPy extra (`cuda12`, `cuda13`, `cuda11`, or `gpu`):

```bash
pip install "hyperseti[cuda12] @ git+https://github.com/UCBerkeleySETI/hyperseti"
```

Or create a `conda` / `mamba` environment with `cupy` first:

```bash
conda create -n hyper -c nvidia -c conda-forge python=3.11 cupy jupyterlab ipywidgets
conda activate hyper
pip install git+https://github.com/UCBerkeleySETI/hyperseti
```

JupyterLab and `ipywidgets` are optional, but useful for interactive browsing (`HitBrowser.interact()`).

### From a clone, for development

hyperseti uses [uv](https://docs.astral.sh/uv/) or [pixi](https://pixi.sh) for development
environments; both read `pyproject.toml` and its lock file (`uv.lock`, `pixi.lock`).

```bash
git clone https://github.com/UCBerkeleySETI/hyperseti && cd hyperseti

# uv: PyPI packages in .venv (add --extra cuda12 for the GPU search)
uv sync --extra cuda12
uv run --extra cuda12 pytest

# or pixi: conda-forge packages, with CuPy and the CUDA libraries in the 'gpu' environment
pixi run -e gpu test
pixi run -e docs docs
```

## Using hyperseti without a GPU

All non-kernel workflows work on CPU-only systems:

* **Data I/O & slicing**: `load_data`, `from_h5`, `from_fil`, `from_setigen`, `from_metadata`, `DataArray.sel()`, `DataArray.sel_freq()`
* **Hit databases & browsing**: `HitDatabase` (`summary`, `query`, `to_dataframe`, `browse_obs`) and `HitBrowser` (`summary`, `filter`, `query`, `screen`, `extract_hit`, `view_hit` including `'dedoppler'`, `'ddsk'`, `'dual'`, and `'triple'`, `view_hits`, `plot_hits`, `plot_summary`, `interact`, `to_csv`, `to_dat`, `to_hits`, `to_stamps`)
* **Plotting**: `imshow_waterfall`, `imshow_dedopp`, `plot_spectrum`, `overlay_hits`, `plot_hits`, `plot_hit_summary`, `plot_screening_summary`, `plot_cadence_diagnostics`, `plot_waterfall_and_dedopp`, `plot_event`
* **RFI screening & cadence search**: `screen_hits`, `describe_flags`, `find_events`, `SeticoreEventSearch`, `HDBSCANEventSearch`, `CadenceResult`
* **Preprocessing & CLI conversion**: `normalize`, `apply_boxcar`, `blank_hit`, `blank_hits`, `default_config`, `resolve_config`, `hsconvert`

```python
import hyperseti

# Inspect a hit database produced on a GPU node, filter hits, and plot stamps on a laptop
with hyperseti.HitDatabase('survey.hitdb') as db:
    print(db.summary())
    with db.browse_obs('voyager_0011', data_dir='./data') as browser:
        filtered = browser.filter(min_snr=20, abs_min_drift=0.05)
        fig, axes = filtered.view_hit(0, padding=128, plot='dual', overlay_hit=True)

# Re-screen or run ON-OFF cadence search on saved hit tables
screened = hyperseti.screen_hits(hit_table, 'gbt_seticore2', telescope='GBT')
events = hyperseti.find_events(scans, method='hdbscan', drift_tol=0.05, accel_tol=1e-4)
hyperseti.plot_event(events, scans, event_id=0)
```

Calling a GPU-only function (`find_et`, `GulpPipeline`, `hitsearch`, or running `findET` on data) without CuPy installed raises a clear `ImportError` explaining how to add the CUDA extra (`pip install hyperseti[cuda12]`).

## Example pipeline (GPU)

This example searches one coarse channel of a Green Bank Telescope observation of Voyager 1,
which is also the file the unit tests use
([download it here](https://bldata.berkeley.edu/seti_benchmarking/voyager/single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5)).
Importing `hyperseti.test_data` downloads and caches it for you, and `hyperseti.test_data.voyager_h5`
then holds its path.

The simplest way to run a search is with a built-in preset (or one-line parameter overrides):

```python
import hyperseti
from hyperseti.test_data import voyager_h5

# Use the built-in 'wideband' preset (boxcar trials up to 512 channels, moving-average bandpass)
with hyperseti.find_et(voyager_h5, 'wideband', max_dd=5.0, threshold=15.0) as hb:
    print(hb.summary())
    print(hb.hit_table[['f_start', 'drift_rate', 'snr', 'boxcar_size', 'ddsk']])
    fig, axes = hb.view_hit(0, padding=128, plot='dual', overlay_hit=True)
```

You can inspect or customize any preset with `hyperseti.default_config(...)` or supply a full explicit config dictionary:

```python
config = hyperseti.default_config('standard', max_dd=10.0, threshold=20.0)
print(config)
```

```python
config = {
    # Options left out take the defaults (hyperseti.config.DEFAULT_CONFIG), so this only sets
    # what differs from them. The defaults turn on SK flagging, normalisation with a
    # moving-average bandpass, DC-spike removal and the doppler smearing correction.
    'preprocess': {
        'blank_extrema': {'threshold': 10000},  # Blank ridiculously bright signals before search
    },
    'dedoppler': {
        'kernel': 'ddsk',                       # Doppler + kurtosis doppler (ddsk)
        'max_dd': 10.0,                         # Maximum drift rate, 10 Hz/s
        'plan': 'stepped'                       # Dedoppler trial spacing plan (stepped = less memory)
    },
    'hitsearch': {
        'threshold': 20,                        # SNR threshold above which to consider a hit
    },
    'pipeline': {
        'n_boxcar': 1,                          # Number of boxcar trials (N stages, up to 2^(N-1) channels);
                                                # combines with the smearing correction
    }
}

with hyperseti.find_et(
    voyager_h5, config,
    gulp_size=2**18,  # Channels per gulp: a divisor of the 2^20-channel coarse channel
    filename_out='./test_voyager_hits.csv',
    log_output=True,
    log_config=True,
) as hit_browser:
    print(hit_browser.hit_table)
    hit_browser.view_hit(0, padding=128, plot='dual')
```

## Loading files

Hyperseti loads filterbank files in HDF5 and sigproc format, and can also generate a `DataArray` from a [setigen](https://github.com/bbrzycki/setigen) `Frame`.

```python
from hyperseti.io import load_data          # Loads HDF5/Filterbank/setigen
from hyperseti.io import from_h5            # Loads .h5 HDF5 files
from hyperseti.io import from_fil           # Loads .fil files
from hyperseti.io import from_setigen       # Converts setigen Frame into DataArray

d = from_h5('path/to/data.h5')
```

## Simulated data from setigen

To test a search on simulated data, create a `Frame` with [setigen](https://github.com/bbrzycki/setigen), convert it
with `from_setigen`, normalize it, and run the dedoppler step on GPU:

```python
import cupy as cp
import matplotlib.pyplot as plt
from astropy import units as u

import setigen as stg
import hyperseti
from hyperseti.dedoppler import dedoppler

# Create synthetic data with a drifting tone using setigen
frame = stg.Frame(fchans=512 * u.pixel, tchans=16 * u.pixel, df=2.8 * u.Hz, dt=18.25 * u.s, fch1=1420 * u.MHz)
frame.add_noise(x_mean=10, noise_type='chi2')
frame.add_signal(
    stg.constant_path(f_start=frame.get_frequency(256), drift_rate=0.5 * u.Hz / u.s),
    stg.constant_t_profile(level=frame.get_intensity(snr=30)),
    stg.gaussian_f_profile(width=5 * u.Hz),
    stg.constant_bp_profile(level=1),
)

# Convert to DataArray, move to GPU, normalize, and dedoppler
d = hyperseti.from_setigen(frame)
d.data = cp.asarray(d.data)
d = hyperseti.normalize(d)
dedopp_array = dedoppler(d, boxcar_size=1, max_dd=2.0, plan='optimal')

# Plot waterfall / dedoppler side-by-side
fig, axes = hyperseti.plot_waterfall_and_dedopp(d, dedopp_array)
```

## Loading 'duck' arrays

A hyperseti `DataArray` can also be created from any array that acts like a NumPy array (i.e. using 'duck typing'), along with a metadata dictionary that defines its axes using `from_metadata()`. Similarly, once you have a `DataArray` you can split out its metadata using `split_metadata()`:

```python
from datetime import datetime
import numpy as np
from astropy import units as u
from astropy.time import Time
from hyperseti import from_metadata

metadata_in = {'frequency_start': 1000*u.MHz,
               'time_start': Time(datetime.now()),
               'time_step': 1.0*u.s,
               'frequency_step': 1.0*u.Hz,
               'dims': ('time', 'beam_id', 'frequency')}

test_data = np.zeros(shape=(16, 1, 2**20), dtype='float32')

d_array = from_metadata(test_data, metadata_in)
```
