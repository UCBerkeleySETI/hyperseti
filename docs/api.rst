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
   :members: find_et, find_et_batch, iter_find_et, GulpPipeline, search_gulps, plan_gulps, auto_overlap, Gulp, create_kernel_managers

.. automodule:: hyperseti.config
   :members: DEFAULT_CONFIG, CONFIG_PRESETS, PRESET_CHANGES, preset_config, default_config, load_config, resolve_config, merge_config, max_boxcar

.. automodule:: hyperseti.cadence
   :members: find_et_cadence, run_cadence, find_events, CadenceResult, Scan, EventSearch, SeticoreEventSearch, HDBSCANEventSearch, TrackEventSearch, check_events, search_events, register_event_search, get_event_search, parse_cadence, check_cadence

.. automodule:: hyperseti.cadence.cluster
   :members: pairwise_track_distance, cluster_tracks_hdbscan, summarize_tracks, find_frequency_combs, prefilter_candidates, fast_group_off_tracks, cluster_track_properties_hdbscan, midpoint_frequency_diff

.. automodule:: hyperseti.cadence.track
   :members: View, TrackTolerances, match_tracks

Loading data
------------

.. autofunction:: hyperseti.io.load_data

.. autofunction:: hyperseti.io.from_h5

.. autofunction:: hyperseti.io.from_fil

.. autofunction:: hyperseti.io.from_setigen

.. autofunction:: hyperseti.core.data_array.from_metadata

.. automodule:: hyperseti.core.data_array
   :members: DataArray, split_metadata

.. automodule:: hyperseti.core.dimension_scale
   :members: DimensionScale, TimeScale, ArrayBasedDimensionScale

Pipeline stages
---------------

.. automodule:: hyperseti.processing.preprocess.preflag
   :members:

.. automodule:: hyperseti.processing.preprocess.dc_spike
   :members:

.. automodule:: hyperseti.processing.preprocess.flagging
   :members: FLAGGING_METHODS, NEEDS_TIME_STEPS, sk

.. automodule:: hyperseti.processing.preprocess.flagging.kurtosis
   :members:

.. automodule:: hyperseti.processing.preprocess.flagging.iqrm
   :members:

.. automodule:: hyperseti.processing.preprocess.flagging.sumthreshold
   :members:

.. automodule:: hyperseti.processing.preprocess.normalize
   :members: normalize, normalize_cutout

.. automodule:: hyperseti.processing.preprocess.bandpass
   :members: moving_average_bandpass, moving_median_bandpass

.. automodule:: hyperseti.processing.preprocess.blank_extrema
   :members:

.. automodule:: hyperseti.processing.preprocess.block_sk
   :members: block_sk

.. automodule:: hyperseti.processing.dedoppler.transform
   :members:

.. automodule:: hyperseti.processing.dedoppler.plans
   :members:

.. automodule:: hyperseti.processing.dedoppler.smearing
   :members:

.. automodule:: hyperseti.processing.dedoppler.jetsum
   :members:

.. automodule:: hyperseti.processing.hitsearch.search
   :members:

.. automodule:: hyperseti.processing.hitsearch.merge
   :members:

.. automodule:: hyperseti.processing.hitsearch.features
   :members:

.. automodule:: hyperseti.processing.hitsearch.blanking
   :members:

.. automodule:: hyperseti.processing.hitsearch.comb
   :members:

.. automodule:: hyperseti.processing.hitsearch.extent
   :members:

.. automodule:: hyperseti.utils.filter
   :members:

.. automodule:: hyperseti.observation.coarse_channel
   :members:

.. automodule:: hyperseti.observation.telescopes
   :members:

Working with results
--------------------

.. automodule:: hyperseti.viz.hit_browser
   :members:

.. automodule:: hyperseti.io.hit_db
   :members:

.. automodule:: hyperseti.io.hit_writers
   :members: write_dat, write_hits_capnp, read_hits_capnp, drift_steps, incoherent_power

.. automodule:: hyperseti.processing.output.write
   :members: write_hit_output, stamps_filename

.. automodule:: hyperseti.io.stamps
   :members: write_stamps, read_stamps

.. automodule:: hyperseti.observation.barycentric
   :members:

.. automodule:: hyperseti.processing.screening.screen
   :members: screen_hits, load_rules, describe_flags, multibeam_coincidence, SCREEN_FLAGS

.. automodule:: hyperseti.processing.classification.classify
   :members: classify_hits, group_components, classify_signals, identify_rfi_sources, load_catalog, SIGNAL_CLASSES, CLASSIFICATION_COLUMNS

.. automodule:: hyperseti.viz.plotting
   :members: PlotAxes, imshow_waterfall, imshow_dedopp, plot_spectrum, overlay_hits, plot_hits, plot_hit_summary, plot_screening_summary, plot_cadence_diagnostics, plot_waterfall_and_dedopp, plot_event

.. automodule:: hyperseti.cli.convert
   :members: load_hit_table, convert

Simulation and sensitivity
--------------------------

.. automodule:: hyperseti.injection
   :members:

Utilities
---------

.. automodule:: hyperseti.utils.log
   :members:

.. automodule:: hyperseti.utils.timing
   :members:

.. automodule:: hyperseti.utils.drift
   :members:

.. automodule:: hyperseti.utils.extent
   :members:

.. automodule:: hyperseti.utils.cutout
   :members:

.. automodule:: hyperseti.utils.stats
   :members: sk_offset, n_accumulations, compute_sk, resolve_sk_column, robust_stats

.. automodule:: hyperseti.utils.masks
   :members:

.. automodule:: hyperseti.utils.gpu
   :members: HAS_CUPY, require_cupy, is_cupy_array, to_numpy, as_gpu, as_gpu_list, array_module

.. automodule:: hyperseti.cli.findET
   :members: run, build_parser, build_config, OUTPUT_TYPES

.. automodule:: hyperseti.cli.check_config
   :members:

.. automodule:: hyperseti.cli.convert_hitdb
   :members:

.. automodule:: hyperseti.cli.tsdat
   :members:

.. automodule:: hyperseti.mcp_server
   :members:

.. autoclass:: hyperseti.kernels.kernel_manager.KernelManager
   :members:
