## hyperseti

<p align="right">
<a href="https://codecov.io/github/UCBerkeleySETI/hyperseti" > 
 <img src="https://codecov.io/github/UCBerkeleySETI/hyperseti/branch/master/graph/badge.svg?token=YGW53OTFQA"/> 
 </a>
<a href='https://hyperseti.readthedocs.io/en/latest/?badge=latest'>
    <img src='https://readthedocs.org/projects/hyperseti/badge/?version=latest' alt='Documentation Status' />
</a>
</p>

`Hyperseti` is a GPU-accelerated code for searching radio astronomy spectral datasets for
narrowband technosignatures that indicate the presence of intelligent (i.e. technologically capable)
life beyond Earth. It was developed as part of the Breakthrough Listen initiative, which seeks to
quantify the prevalence of intelligent life within the Universe.

Hyperseti is built around a brute-force dedoppler CUDA code, with a Python frontend, and is intended as
the spiritual successor to the [turboSETI](https://github.com/UCBerkeleySETI/turbo_seti/) package.
A search runs these stages, each configured from one Python dict or YAML file:

* preprocessing: DC spike removal, spectral kurtosis flagging, and bandpass removal to convert the data to S/N;
* dedoppler: brute-force search over drift rates, optionally with dedopplered spectral kurtosis (DDSK);
* hit search: peak finding with boxcar trials and iterative blanking, plus interference features for each hit;
* screening: optional telescope-specific interference rules, including the seticore2 rules for the Green Bank Telescope;
* cadence search: matching hits across ON and OFF scans to find events.

Hits can be written as CSV, a hyperseti hit database, a turboSETI `.dat` file or a seticore `.hits` file.

### Installation

Hyperseti uses the GPU heavily, so it needs a working CUDA environment and Python 3.8 or above.
It relies on `cupy`, which is easiest to install with `conda` (or `mamba`):

```
conda install -c technosignatures hyperseti
```

To install the latest version from GitHub instead, create an environment with `cupy` and install with `pip`:

```
conda create -n hyper -c nvidia -c conda-forge python=3.10 cupy
conda activate hyper
pip install git+https://github.com/ucberkeleyseti/hyperseti
```

### Example

This example searches one coarse channel of a Green Bank Telescope observation of Voyager 1
([download it here](https://bldata.berkeley.edu/seti_benchmarking/voyager/single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5));
the unit tests use the same file.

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
        'apply_smearing_corr': True,            # Correct for smearing within dedoppler kernel
        'plan': 'stepped'                       # Dedoppler trial spacing plan (stepped = less memory)
    },
    'hitsearch': {
        'threshold': 20,                        # SNR threshold above which to consider a hit
    },
    'pipeline': {
        'merge_boxcar_trials': True             # Merge hits at same frequency that are found in multiple boxcars
    }
}

hit_browser = find_et(voyager_h5, config, gulp_size=2**18)
display(hit_browser.hit_table)

hit_browser.view_hit(0, padding=128, plot='dual')
```

### Documentation

The full documentation is at [hyperseti.readthedocs.io](https://hyperseti.readthedocs.io). Good places to start are:

* the [quickstart](https://hyperseti.readthedocs.io/en/latest/usage/quickstart.html), for installation, loading data and a first search;
* the [pipeline config](https://hyperseti.readthedocs.io/en/latest/usage/config.html) page, for every search option;
* the [command-line tools](https://hyperseti.readthedocs.io/en/latest/usage/cli.html), for running a search without writing Python.
