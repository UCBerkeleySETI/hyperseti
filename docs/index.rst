.. hyperseti documentation master file, created by
   sphinx-quickstart on Fri Mar 24 14:41:40 2023.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Hyperseti: a narrowband radio technosignature search code
=========================================================

.. Seasonal banner; switch back to figs/hyperseti-robot-web.jpg after Christmas.
.. image:: figs/hyperseti-robot-xmas-web.jpg
   :width: 90 %
   :alt: hyperseti robot celebrating the holidays while searching for signals
   :align: center


Hyperseti is a GPU-accelerated code for searching radio astronomy spectral datasets for
narrowband technosignatures that indicate the presence of intelligent (i.e. technologically capable)
life beyond Earth. It was developed as part of the Breakthrough Listen initiative, which seeks to
quantify the prevalence of intelligent life within the Universe.

.. admonition:: Hyperseti 2.0.0 is out!
   :class: release-announcement

   **Hyperseti 2.0.0** is a major release introducing a new ESAM search kernel and Lorentzian
   filter bank, comb-aware blanking and signal classification, a redesigned v2 configuration,
   Parquet hit databases, and full CPU-only inspection workflows:

   * **ESAM search kernel & Lorentzian filter bank:** ``dedoppler.kernel: jetsum`` searches drift
     rates, Doppler smearing, and boxcar widths together without storing a dedoppler plane (~9×
     faster with 10 boxcar widths and ~4× less GPU memory), while ``dedoppler.jetsum.lorentzian``
     adds a Lorentzian matched-filter bank for spectrally broadened, plasma-scattered signals.
   * **Smarter search & RFI mitigation:** calibrated combined boxcar + smearing matched filter,
     exact raw-power drift-path spectral kurtosis (``ddsk``), comb-aware iterative blanking
     (``comb_blanking``), post-search morphology classification and extensible YAML carrier/RFI
     catalogues (``classify_hits``), and ``gbt_seticore2`` / multi-beam screening.
   * **Upgraded preprocessing & rest frames:** robust moving-median bandpass with MAD noise
     estimation as default, adaptive DC-spike leakage blanking (``n_chan: 'auto'``), GPU ``iqrm``
     and ``sumthreshold`` flagging, known-RFI ``preflag`` lists (including ``gbt_known_rfi``),
     coarse-channel-aligned overlapping gulps, and exact rest-frame frequencies (``barycentric``,
     ``lsrk``, and ``topocentric``).
   * **Schema-validated v2 config & CLI:** stage-grouped YAML layout (``pipeline``, ``observation``,
     ``preprocess``, ``dedoppler``, ``hitsearch``, ``classification``, ``screening``, ``output``)
     with ``'auto'`` derived defaults, ``hyperseti_check_config`` validation, and an expanded
     ``findET`` CLI supporting multi-file runs, end-to-end cadences, multi-GPU splitting, and
     background gulp prefetching.
   * **Parquet hit databases, cadences & AI agent support:** Hive-partitioned ``.hitdb`` Parquet
     directories (~10× faster queries, readable by pandas, DuckDB, and Polars), per-hit
     ``.stamps.h5`` cutouts, injection-recovery tools, upgraded ``HitBrowser`` and CPU-only
     workflows without CuPy, ``HDBSCANEventSearch`` cadence clustering, ``TrackEventSearch`` cadence
     matching for crowded bands, plus the ``hyperseti-mcp`` MCP server and Agent Skill.

   See the `Changelog <https://github.com/UCBerkeleySETI/hyperseti/blob/master/CHANGELOG.md>`_ for
   full details, or get started with the :doc:`quickstart <usage/quickstart>` and
   :doc:`Voyager 1 tutorials <tutorials/01_voyager_quickstart>`.

.. mermaid::

   block-beta
       %% A snake: the top row reads left to right, the bottom row right to left
       columns 11
       data(["Load data"]):2 space pre["Preprocess"]:2 space dd["Dedoppler"]:2 space hs["Find hits"]:2
       space:11
       ev(["Events"]):2 space cad["Cadence filter"]:2 space out(["Save hits"]):2 space cls["Classify & screen"]:2

       data --> pre
       pre --> dd
       dd --> hs
       hs --> cls
       cls --> out
       out --> cad
       cad --> ev

       classDef io fill:#f5ebe0,stroke:#834b26,stroke-width:1.5px,color:#332e31
       classDef stage fill:#fdf6ec,stroke:#a55a27,stroke-width:1.5px,color:#332e31
       classDef accept fill:#eaf5ee,stroke:#2e7d4f,stroke-width:1.5px,color:#1b4d31

       class data,out io
       class pre,dd,hs,cls,cad stage
       class ev accept

.. toctree::
   :maxdepth: 2
   :caption: Hyperseti usage

   usage/quickstart
   usage/config
   usage/cli
   usage/data_array
   usage/hit_browser
   usage/plotting
   usage/hit_db
   usage/outputs
   usage/screening
   usage/cadence
   usage/injection

.. toctree::
   :maxdepth: 1
   :caption: Tutorials (Voyager 1)

   tutorials/01_voyager_quickstart
   tutorials/02_voyager_cadence
   tutorials/03_rfi_screening_and_diagnostics

.. toctree::
   :maxdepth: 2
   :caption: Theory of operation

   pipeline/preprocessing
   pipeline/dedoppler
   pipeline/hitsearch
   pipeline/cadence_filtering

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
   technotes/index

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
