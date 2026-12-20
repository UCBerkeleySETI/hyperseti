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


`Hyperseti` is a GPU-accelerated code for searching radio astronomy spectral datasets for
narrowband technosignatures that indicate the presence of intelligent (i.e. technologically capable)
life beyond Earth. It was developed as part of the Breakthrough Listen initiative, which seeks to
quantify the prevalence of intelligent life within the Universe.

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
   technotes/index

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
