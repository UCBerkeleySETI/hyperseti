# Quickstart

## Installation

hyperseti uses the GPU heavily, so it needs a working CUDA environment and
Python 3.8 or above.  hyperseti relies upon `cupy`, which is easiest to install using `conda` (or `mamba`). 

To install from conda/mamba package:

```
conda install -c technosignatures hyperseti
```

If starting from scratch, this should get you most of the way there:

```
conda create -n hyper -c nvidia -c conda-forge python=3.10 cupy jupyterlab ipywidgets
```

Jupyterlab and ipywidgets are optional, but useful for a base environment.

From there:

```
conda activate hyper
pip install git+https://github.com/ucberkeleyseti/hyperseti
```


## Example pipeline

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
        'blank_edges': {'n_chan': 32},          # Blank edges channels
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
with `from_setigen`, and run the stages yourself. This example runs the dedoppler step and plots the waterfall
next to the dedoppler output:

```python
import cupy as cp
import pylab as plt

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
plt.figure(figsize=(8, 3))
plt.subplot(1, 2, 1)
imshow_waterfall(d)
plt.subplot(1, 2, 2)
imshow_dedopp(dedopp_array)
plt.tight_layout()
```

![image](https://user-images.githubusercontent.com/713251/164058073-88ccf3b1-b4a1-4160-b650-fca37770f96d.png)

## Loading 'duck' arrays

A hyperseti `DataArray` can also be created from any array that acts like a Numpy array (i.e. using 'duck typing'), along with a metadata dictionary that defines its axes using `from_metadata()`. Similarly, once you have a `DataArray` you can split out its metadata using
`data_array.split_metadata()`:

```python
from datetime import datetime
import numpy as np
from astropy import units as u
from astropy.time import Time
from hyperseti.io import from_metadata

metadata_in = {'frequency_start': 1000*u.MHz,
               'time_start': Time(datetime.now()),
               'time_step': 1.0*u.s, 
               'frequency_step': 1.0*u.Hz,
               'dims': ('time', 'beam_id', 'frequency')}

test_data = np.zeros(shape=(16, 1, 2**20), dtype='float32')

d_array = from_metadata(test_data, metadata_in)
```