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

   **Hyperseti 2.0.0** is a major release introducing a redesigned pipeline configuration, faster
   storage and search kernels, new RFI mitigation tools, and full CPU-only inspection workflows:

   * **Schema-validated v2 config & CLI:** stage-grouped YAML layout (``preprocess``, ``dedoppler``,
     ``hitsearch``, ``screening``, ``output``) with ``'auto'`` derived defaults,
     ``hyperseti_check_config`` validation, and an expanded ``findET`` CLI supporting multi-file
     runs, end-to-end cadences, multi-GPU splitting, and background gulp prefetching.
   * **Upgraded preprocessing & rest frames:** robust moving-median bandpass with MAD noise
     estimation as default, GPU ``iqrm`` and ``sumthreshold`` flagging, known-RFI ``preflag`` lists
     (including ``gbt_known_rfi``), coarse-channel-aligned overlapping gulps, and exact rest-frame
     frequencies (``barycentric``, ``lsrk``, and ``topocentric``).
   * **Smarter search & RFI mitigation:** calibrated combined boxcar + smearing matched filter,
     comb-aware iterative blanking (``comb_blanking``), post-search morphology classification and
     carrier/RFI catalog matching (``classify_hits``), and ``gbt_seticore2`` / multi-beam screening.
   * **Parquet hit databases & CPU-only workflows:** Hive-partitioned ``.hitdb`` Parquet directories
     (~10× faster queries, readable by pandas, DuckDB, and Polars), per-hit ``.stamps.h5`` cutouts,
     injection-recovery tools, upgraded ``HitBrowser`` and plotting, and full CPU-only inspection
     without CuPy.
   * **Cadence filtering & AI agent support:** ``HDBSCANEventSearch`` (midpoint track clustering
     with comb and property RFI vetoing) alongside ``SeticoreEventSearch``, plus the
     ``hyperseti-mcp`` MCP server and Agent Skill.

   See the `Changelog <https://github.com/UCBerkeleySETI/hyperseti/blob/master/CHANGELOG.md>`_ for
   full details, or get started with the :doc:`quickstart <usage/quickstart>` and
   :doc:`Voyager 1 tutorials <tutorials/01_voyager_quickstart>`.

.. mermaid::

   flowchart TD
       data(["<b>Raw filterbank / HDF5 / setigen</b><br/>load_data · plan_gulps"])

       subgraph gulp ["Per-gulp GPU pipeline"]
           direction TB
           pre["<b>1. Preprocess</b><br/>preflag · DC spike · SK / IQRM / SumThreshold · normalize"]
           dd["<b>2. Dedoppler & matched filter</b><br/>dedoppler / ddsk · smear_corr & boxcar trials"]
           hs["<b>3. Hitsearch & iterative blanking</b><br/>3-stage GPU peak finder · comb-aware track blanking"]
           pre --> dd --> hs
           hs -->|"blank hit tracks & repeat<br/>(up to max_iter)"| dd
       end

       subgraph post ["Post-search analysis & outputs"]
           direction TB
           cls["<b>4. Classify, screen & rest frame</b><br/>classify_hits · screen_hits · f_corrected (barycentric / LSRK)"]
           out(["<b>HitBrowser & outputs</b><br/>.hitdb (Parquet) · .csv · .dat · .hits · .stamps.h5"])
           cls --> out
       end

       cad["<b>5. Cadence filtering</b><br/>SeticoreEventSearch · HDBSCANEventSearch"]
       ev(["<b>Candidate events</b><br/>CadenceResult · plot_event"])

       data --> pre
       hs -->|"owned hits<br/>across gulps"| cls
       out -->|"ON / OFF scans"| cad --> ev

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
   :maxdepth: 1
   :caption: Reference

   api

.. toctree::
   :maxdepth: 1
   :caption: Technical notes

   technotes/index
   technotes/01_api_and_metadata
   technotes/02_the_data_array
   technotes/03_logging
   technotes/04_sk_flag
   technotes/05_peak_finding_comparison
   technotes/06_doppler_smearing
   technotes/07_ddsk_dedoppler_spectral_kurtosis
   technotes/08_current_state_2022.04.29
   technotes/09_sk_flagging_revisited
   technotes/10_mars_hyperseti_0p3
   technotes/11_gpu_kernels_and_blanking
   technotes/12_cadence_clustering_and_screening
   technotes/13_cyberether_flowgraph_study
   technotes/14_pipeline_comparison
   technotes/15_config_v2_and_parquet_hitdb
   technotes/16_normalization_and_gpu_flagging
   technotes/17_rest_frame_corrections
   technotes/18_lband_performance_optimization
   technotes/19_agent_support_and_mcp_server
   technotes/20_comb_aware_blanking
   technotes/21_esam
   technotes/22_dedoppler_deconvolution
   technotes/23_lband_v2_cross_pipeline_comparison
   technotes/24_jetsum_kernel

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
