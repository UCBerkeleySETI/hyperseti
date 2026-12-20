API reference
=============

This reference is generated from the docstrings in the hyperseti source code. Most searches need only
``find_et`` (or ``find_et_cadence`` for a cadence) and the ``HitBrowser`` it returns; the lower-level
functions are listed for when you want to run or test one pipeline stage on its own. The GPU kernel
managers in ``hyperseti.kernels`` are internal; their common interface is the abstract
``KernelManager`` class below.

Running a search
----------------

.. automodule:: hyperseti.pipeline
   :members: find_et, GulpPipeline, search_gulps, plan_gulps, auto_overlap, write_hit_output

.. automodule:: hyperseti.config
   :members: DEFAULT_CONFIG, merge_config

.. automodule:: hyperseti.survey
   :members: find_et_batch, iter_find_et, run_cadence

.. automodule:: hyperseti.cadence
   :members: find_et_cadence, find_events, CadenceResult, Scan, EventSearch, SeticoreEventSearch, HDBSCANEventSearch, prefilter_candidates, midpoint_frequency_diff, find_frequency_combs, register_event_search, get_event_search, parse_cadence, check_cadence

Loading data
------------

.. autofunction:: hyperseti.io.load_data

.. autofunction:: hyperseti.io.from_h5

.. autofunction:: hyperseti.io.from_fil

.. autofunction:: hyperseti.io.from_setigen

.. autofunction:: hyperseti.io.from_metadata

.. autofunction:: hyperseti.io.load_config

.. autofunction:: hyperseti.io.default_config

.. autofunction:: hyperseti.io.resolve_config

.. automodule:: hyperseti.data_array
   :members: DataArray, split_metadata

.. automodule:: hyperseti.dimension_scale
   :members: DimensionScale, TimeScale, ArrayBasedDimensionScale

Pipeline stages
---------------

.. automodule:: hyperseti.normalize
   :members: normalize, moving_average_bandpass

.. automodule:: hyperseti.kurtosis
   :members:

.. automodule:: hyperseti.blanking
   :members:

.. automodule:: hyperseti.rfi
   :members: block_sk, hit_features, n_accumulations

.. automodule:: hyperseti.dedoppler
   :members:

.. automodule:: hyperseti.filter
   :members:

.. automodule:: hyperseti.hits
   :members:

.. automodule:: hyperseti.coarse_channel
   :members:

Working with results
--------------------

.. automodule:: hyperseti.hit_browser
   :members:

.. automodule:: hyperseti.io.hit_db
   :members:

.. automodule:: hyperseti.io.hit_writers
   :members: write_dat, write_hits_capnp, read_hits_capnp, drift_steps, incoherent_power

.. automodule:: hyperseti.io.stamps
   :members: write_stamps, read_stamps

.. automodule:: hyperseti.barycentric
   :members:

.. automodule:: hyperseti.screening
   :members: screen_hits, load_rules, describe_flags, SCREEN_FLAGS

.. automodule:: hyperseti.plotting
   :members: imshow_waterfall, imshow_dedopp, plot_spectrum, overlay_hits, plot_hits, plot_hit_summary, plot_screening_summary, plot_cadence_diagnostics, plot_waterfall_and_dedopp, plot_event

.. automodule:: hyperseti.convert
   :members: load_hit_table, convert

Simulation and sensitivity
--------------------------

.. automodule:: hyperseti.injection
   :members:

Utilities
---------

.. automodule:: hyperseti.log
   :members:

.. automodule:: hyperseti.utils
   :members:

.. autoclass:: hyperseti.kernels.kernel_manager.KernelManager
   :members:
