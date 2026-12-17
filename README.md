## hyperseti

<p align="right">
<a href='https://hyperseti.readthedocs.io/en/latest/?badge=latest'>
    <img src='https://readthedocs.org/projects/hyperseti/badge/?version=latest' alt='Documentation Status' />
</a>
</p>

`Hyperseti` is a GPU-accelerated code for searching radio astronomy spectral datasets for
narrowband technosignatures that indicate the presence of intelligent (i.e. technologically capable)
life beyond Earth. It was developed as part of the Breakthrough Listen initiative, which seeks to
quantify the prevalence of intelligent life within the Universe.

Hyperseti is built around a brute-force dedoppler CUDA kernel with a Python frontend, and is intended as
the spiritual successor to the [turboSETI](https://github.com/UCBerkeleySETI/turbo_seti/) package.
A search runs these stages, each configured from one Python dict or YAML file:

* preprocessing: DC spike removal, spectral kurtosis flagging, and bandpass normalization to S/N;
* dedoppler: brute-force search over drift rates, optionally with dedopplered spectral kurtosis (DDSK);
* hit search: peak finding with boxcar trials and iterative blanking, plus interference features for each hit;
* screening: optional telescope-specific interference rules, including the seticore2 rules for the Green Bank Telescope;
* cadence search: matching hits across ON and OFF scans to find events (both `seticore` and `hdbscan` methods).

Hits can be written as CSV, a hyperseti hit database (`.hitdb`), a turboSETI `.dat` file, or a seticore `.hits` file.

### Installation

Hyperseti requires **Python 3.11 or above**.

* **Running a search** (`find_et`, `findET`, CUDA kernels) requires an NVIDIA GPU and `cupy`.
* **Inspecting results, plotting, screening, cadence event search, and converting files** (`HitDatabase`, `HitBrowser`, `imshow_*`, `plot_event`, `screen_hits`, `find_events`, `hsconvert`, `DataArray`, `normalize`, `apply_boxcar`) all work on **CPU without CuPy**.

#### Without a GPU (CPU-only)

Install directly with `pip` (does not pull in `cupy`):

```bash
pip install git+https://github.com/UCBerkeleySETI/hyperseti
```

#### With an NVIDIA GPU (CUDA)

Install with a matching CuPy extra (`cuda12`, `cuda13`, `cuda11`, or `gpu`):

```bash
pip install "hyperseti[cuda12] @ git+https://github.com/UCBerkeleySETI/hyperseti"
```

Or with `conda` / `mamba`:

```bash
conda create -n hyper -c nvidia -c conda-forge python=3.11 cupy
conda activate hyper
pip install --no-deps git+https://github.com/UCBerkeleySETI/hyperseti   # or pip install ...
```

### Examples

#### 1. GPU pipeline search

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
        'blank_edges': {'n_chan': 32},          # Blank edge channels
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

#### 2. Inspecting saved hits without a GPU

On a laptop or CPU-only environment, you can browse saved hit databases, screen hits, run cadence event searches, and plot waterfall/dedoppler stamps:

```python
import hyperseti

with hyperseti.HitDatabase('survey.hitdb') as db:
    print(db.summary())
    browser = db.browse_obs('voyager')
    top_hits = browser.filter(min_snr=25, abs_min_drift=0.05)
    top_hits.view_hits(plot='waterfall')
    top_hits.view_hit(0, padding=128, plot='dual', overlay_hit=True)
```

### Documentation & Changelog

* See [CHANGELOG.md](CHANGELOG.md) for recent changes and bug fixes.
* Full documentation is at [hyperseti.readthedocs.io](https://hyperseti.readthedocs.io). Good places to start are:
  * the [quickstart](https://hyperseti.readthedocs.io/en/latest/usage/quickstart.html), for installation, CPU vs GPU usage, loading data and a first search;
  * the [pipeline config](https://hyperseti.readthedocs.io/en/latest/usage/config.html) page, for every search option;
  * the [command-line tools](https://hyperseti.readthedocs.io/en/latest/usage/cli.html), for running a search or converting outputs without writing Python.
