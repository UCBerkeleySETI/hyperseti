## hyperseti

<p align="right">
<a href='https://hyperseti.readthedocs.io/en/latest/?badge=latest'>
    <img src='https://readthedocs.org/projects/hyperseti/badge/?version=latest' alt='Documentation Status' />
</a>
</p>

Hyperseti is a GPU-accelerated package for searching radio astronomy spectral datasets for
narrowband technosignatures that could indicate technologically capable life beyond Earth. It was
developed as part of the Breakthrough Listen initiative, which seeks to quantify the prevalence of
intelligent life in the Universe.

Hyperseti is the successor to [turboSETI](https://github.com/UCBerkeleySETI/turbo_seti/). By
default, its dedoppler search runs on the GPU with the `jetsum` kernel, an implementation of the
Efficient Summation of Arbitrary Masks (ESAM; Gupta et al. 2025) algorithm that searches drift
rates, Doppler smearing, and signal widths (boxcar or Lorentzian) together without storing a full
dedoppler plane in GPU memory. The brute-force `ddsk` and `dedoppler` CUDA kernels remain
available alongside it. A search runs the following stages, each configured from one Python
dictionary or YAML file:

* preprocessing: preflagging coarse-channel edges and known-interference bands, adaptive DC-spike
  removal, channel flagging (`sk`, `iqrm`, or `sumthreshold`), bandpass flattening and
  normalization to signal-to-noise ratio (S/N; moving median with median absolute deviation by
  default), and optional block spectral kurtosis (SK); bitshuffle-LZ4 HDF5 files are decompressed
  directly on the GPU when read with `space='gpu'`;
* dedoppler: ESAM search over drift rates (`jetsum`, the default), with Doppler smearing
  correction, optional boxcar or Lorentzian matched-filter width banks, and drift-path spectral
  kurtosis (`ddsk`) computed at each hit, or a brute-force search with `ddsk` or `dedoppler`;
* hit search: GPU peak finding with iterative blanking and comb-aware blanking (`comb_blanking`),
  per-hit interference features, and rest-frame frequency correction (`barycentric`, `lsrk`, or
  `topocentric`);
* classification: cross-gulp component grouping, signal morphology classification, and
  known-carrier catalogue matching (`classify_hits`);
* screening: optional telescope-specific interference rules, including the `gbt_seticore2` rules
  for the Green Bank Telescope and `multibeam` coincidence checks;
* cadence search: matching hits across ON and OFF scans to find events, with the `seticore`,
  `hdbscan` and `track` methods.

Hits can be written as CSV, a hyperseti hit database (`.hitdb`, a Hive-partitioned directory of
Parquet files that pandas, DuckDB, or Polars can also read directly), a turboSETI `.dat` file, a
seticore `.hits` file, or per-hit cutouts (`.stamps.h5`).

### Installation

Hyperseti requires Python 3.11 or above.

* Running a search (`find_et`, `find_et_batch`, `find_et_cadence`, `findET`, and the CUDA kernels)
  requires an NVIDIA GPU and `cupy`. The default `jetsum` kernel is installed automatically as a
  dependency and does not require a GPU to install.
* Inspecting results, plotting, classifying, screening, cadence event search, and converting files
  (`HitDatabase`, `HitBrowser`, `imshow_*`, `plot_event`, `classify_hits`, `screen_hits`,
  `find_events`, `hsconvert`, `DataArray`, `normalize`, `apply_boxcar`) all work on a CPU without
  CuPy.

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
pip install git+https://github.com/UCBerkeleySETI/hyperseti
```

#### From a clone, for development

Hyperseti uses [uv](https://docs.astral.sh/uv/) or [pixi](https://pixi.sh) for development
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

### Examples

#### 1. GPU pipeline search

This example searches one coarse channel of a Green Bank Telescope observation of Voyager 1
([download it here](https://bldata.berkeley.edu/seti_benchmarking/voyager/single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5));
the unit tests use the same file.

```python
import hyperseti
from hyperseti.test_data import voyager_h5

# Use a built-in preset (or a dict: keys you leave out take the defaults in hyperseti.DEFAULT_CONFIG)
with hyperseti.find_et(voyager_h5, 'wideband', max_dd=5.0, threshold=15.0) as hb:
    print(hb.summary())
    print(hb.hit_table[['f_start', 'drift_rate', 'snr', 'boxcar_size', 'ddsk']])
    fig, axes = hb.view_hit(0, padding=128, plot='dual', overlay_hit=True)
```

Or from the command line without writing Python:

```bash
findET single_coarse_guppi_59046_80036_DIAG_VOYAGER-1_0011.rawspec.0000.h5 --preset wideband --max-dd 5.0 --threshold 15 -o hits.hitdb
```

#### 2. Inspecting saved hits without a GPU

On a laptop or CPU-only environment, you can browse saved hit databases, screen hits, run cadence event searches, and plot waterfall/dedoppler stamps:

```python
import hyperseti

with hyperseti.HitDatabase('survey.hitdb') as db:
    print(db.summary())
    with db.browse_obs('voyager') as browser:
        top_hits = browser.filter(min_snr=25, abs_min_drift=0.05)
        top_hits.plot_summary()
        top_hits.view_hits(plot='waterfall')
        top_hits.view_hit(0, padding=128, plot='dual', overlay_hit=True)
```

### Using hyperseti with AI agents

* [`skills/hyperseti/SKILL.md`](skills/hyperseti/SKILL.md) is an [Agent Skill](https://agentskills.io) that tells agents how to run searches and read hits. For Claude Code, copy or link the folder to `~/.claude/skills/hyperseti`.
* `hyperseti-mcp` is an MCP server (install the `mcp` extra) that offers searches, hit tables, screening, and plots as tools. For example, in Claude Code:

  ```bash
  claude mcp add hyperseti --env HYPERSETI_MCP_ROOTS=/path/to/data -- hyperseti-mcp
  ```

* [`AGENTS.md`](AGENTS.md) is for agents working on the hyperseti code itself.

### Documentation and tutorials

* See [CHANGELOG.md](CHANGELOG.md) for recent changes and bug fixes.
* See the Voyager 1 Jupyter tutorials in [docs/tutorials/](docs/tutorials/):
  * `01_voyager_quickstart.ipynb` covers a single-file search, boxcar trials, `HitBrowser`, and reloading results on a CPU.
  * `02_voyager_cadence.ipynb` runs a six-scan ABACAD cadence, shows Voyager's acceleration, compares `seticore` and `hdbscan`, and plots events with `plot_event`.
  * `03_rfi_screening_and_diagnostics.ipynb` covers SK features, `gbt_seticore2` screening, and HDBSCAN comb and property radio-frequency interference (RFI) vetoing.
* Full documentation is at [hyperseti.readthedocs.io](https://hyperseti.readthedocs.io). Good places to start are:
  * the [quickstart](https://hyperseti.readthedocs.io/en/latest/usage/quickstart.html), for installation, CPU and GPU usage, loading data, and a first search;
  * the [pipeline config](https://hyperseti.readthedocs.io/en/latest/usage/config.html) page, for every search option and preset;
  * the [command-line tools](https://hyperseti.readthedocs.io/en/latest/usage/cli.html), for running a search or converting outputs without writing Python.
