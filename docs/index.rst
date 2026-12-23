.. hyperseti documentation master file, created by
   sphinx-quickstart on Fri Mar 24 14:41:40 2023.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

Hyperseti: a narrowband radio technosignature search code
=========================================================

.. image:: figs/hyperseti-robot-web.jpg
   :width: 90 %
   :alt: hyperseti robot searching for signals
   :align: center


Hyperseti is a GPU-accelerated code for searching radio astronomy spectral datasets for
narrowband technosignatures that indicate the presence of intelligent (i.e. technologically capable)
life beyond Earth. It was developed as part of the Breakthrough Listen initiative, which seeks to
quantify the prevalence of intelligent life within the Universe.

.. mermaid::

   flowchart LR
       load["Load & plan gulps (load_data, plan_gulps)"] --> pre["Preprocess (preflag, DC spike, SK/IQRM/SumThreshold, normalize)"]
       pre --> dd["Dedoppler & smear/boxcar (dedoppler / ddsk, smear_corr)"]
       dd --> hs["Hitsearch & iterative blanking (find peaks, blank tracks)"]
       hs -->|"more iterations"| dd
       hs --> post["Classify, screen & rest frame (classify_hits, screen_hits, f_corrected)"]
       post --> out["HitBrowser & outputs (.hitdb, .csv, .dat, .hits)"]
       out -->|"ON/OFF scans"| cad["Cadence filtering (SeticoreEventSearch / HDBSCANEventSearch)"]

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

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
