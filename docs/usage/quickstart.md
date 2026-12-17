# Quickstart

## Installation

Hyperseti requires **Python 3.11 or above**. Searching data with the CUDA dedoppler kernels (`find_et`, `findET`) requires an NVIDIA GPU and `cupy`, while analysis, plotting, screening, cadence event search, and file conversion work on **CPU without CuPy**.

### CPU-only (laptop / no GPU)

Installing `hyperseti` on its own does not require or install `cupy`:

```bash
pip install git+https://github.com/UCBerkeleySETI/hyperseti
```

Add optional notebook widgets or Cap'n Proto `.hits` support if desired:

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

## Using hyperseti without a GPU

All non-kernel workflows work on CPU-only systems:

* **Data I/O & slicing**: `load_data`, `from_h5`, `from_fil`, `from_setigen`, `from_metadata`, `DataArray.sel()`
* **Hit databases & browsing**: `HitDatabase` (`summary`, `query`, `to_dataframe`, `browse_obs`) and `HitBrowser` (`filter`, `query`, `extract_hit`, `view_hit` including `'dedoppler'`, `'ddsk'`, and `'dual'` views, `view_hits`, `interact`, `to_csv`, `to_dat`, `to_hits`)
* **Plotting**: `imshow_waterfall`, `imshow_dedopp`, `overlay_hits`, `plot_event`
* **RFI screening & cadence search**: `screen_hits`, `describe_flags`, `find_events`, `SeticoreEventSearch`, `HDBSCANEventSearch`
* **Preprocessing & CLI conversion**: `normalize`, `moving_average_bandpass`, `apply_boxcar`, `blank_hit`, `blank_hits`, `hsconvert`

```python
import hyperseti

# Inspect a hit database produced on a GPU node, filter hits, and plot stamps on a laptop
with hyperseti.HitDatabase('survey.hitdb') as db:
    print(db.summary())
    browser = db.browse_obs('voyager_0011', data_dir='./data')

    filtered = browser.filter(min_snr=20, abs_min_drift=0.05)
    filtered.view_hit(0, padding=128, plot='dual', overlay_hit=True)
    filtered.close()

# Re-screen or run ON-OFF cadence search on saved hit tables
screened = hyperseti.screen_hits(hit_table, 'gbt_seticore2', telescope='GBT')
events = hyperseti.find_events(scans, method='hdbscan')
hyperseti.plot_event(events, scans, event_id=0)
```

Calling a GPU-only function (`find_et`, `GulpPipeline`, `hitsearch`, or running `findET` on data) without CuPy installed raises a clear `ImportError` explaining how to add the CUDA extra (`pip install hyperseti[cuda12]`).

## Example pipeline (GPU)

This example searches one coarse channel of a Green Bank Telescope observation of Voyager 1,
which is also the file the unit tests use
([download it here](https://bldata.berkeley.edu/seti_benchmarking/voyager/single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5)).
Importing `hyperseti.test_data` downloads and caches it for you, and `hyperseti.test_data.voyager_h5`
then holds its path.

```python
from hyperseti.pipeline import find_et

voyager_h5 = 'single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5'

config = {
    'preprocess': {
        'sk_flag': True,                        # Apply spectral kurtosis flagging
        'normalize': True,                      # Normalize data
        'blank_edges': {'n_chan': 32},          # Blank edge channels
        'blank_extrema': {'threshold': 10000},  # Blank ridiculously bright signals before search
        'poly_fit': 5                           # Subtract a 5th-order polynomial bandpass
    },
    'dedoppler': {
        'kernel': 'ddsk',                       # Doppler + kurtosis doppler (ddsk)
        'max_dd': 10.0,                         # Maximum drift rate, 10 Hz/s
        'min_dd': None,                         # Minimum drift rate (None means -max_dd)
        'apply_smearing_corr': True,            # Correct for smearing within dedoppler kernel
                                                # Note: set to False if using multiple boxcars
        'plan': 'stepped'                       # Dedoppler trial spacing plan (stepped = less memory)
    },
    'hitsearch': {
        'threshold': 20,                        # SNR threshold above which to consider a hit
        'min_fdistance': None                   # Automatic calculation of min. channel spacing between hits
    },
    'pipeline': {
        'n_boxcar': 1,                          # Number of boxcar trials (N stages, up to 2^(N-1) channels)
                                                # Use EITHER n_boxcar > 1 OR apply_smearing_corr, not both
        'merge_boxcar_trials': True             # Merge hits at same frequency that are found in multiple boxcars
    }
}

hit_browser = find_et(voyager_h5, config,
                gulp_size=2**18,  # Channels per gulp: a divisor of the 2^20-channel coarse channel
                filename_out='./test_voyager_hits.csv',
                log_output=True,
                log_config=True
                )

# find_et returns a hit browser object that makes it easy to plot hits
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
with `from_setigen`, and run the stages yourself. This example runs the dedoppler step on GPU and plots the waterfall
next to the dedoppler output:

```python
import cupy as cp
import matplotlib.pyplot as plt

import setigen as stg
from hyperseti.io import from_setigen
from hyperseti.dedoppler import dedoppler
from hyperseti.plotting import imshow_waterfall, imshow_dedopp

# Create data using setigen
frame = stg.Frame(...)

# Convert data into hyperseti DataArray
d = from_setigen(frame)
d.data = cp.asarray(d.data)     # Copy to GPU

# Run dedoppler
dedopp_array = dedoppler(d, boxcar_size=1, max_dd=8.0, plan='optimal')

# Plot waterfall / dedoppler
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8, 3))
imshow_waterfall(d, ax=ax0)
imshow_dedopp(dedopp_array, ax=ax1)
fig.tight_layout()
```

![image](https://user-images.githubusercontent.com/713251/164058073-88ccf3b1-b4a1-4160-b650-fca37770f96d.png)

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
