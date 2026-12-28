"""CPU-only unit tests for Stage 2: plotting, HitDatabase, HitBrowser, and exports."""

import matplotlib
matplotlib.use("Agg")

from pathlib import Path
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.time import Time

import hyperseti
from hyperseti.cadence import Scan
from hyperseti.core.data_array import DataArray, from_metadata
from hyperseti.core.dimension_scale import ArrayBasedDimensionScale, DimensionScale
from hyperseti.viz import HitBrowser
from hyperseti.io.hit_db import HitDatabase, generate_metadata
from hyperseti.io.hit_db_schema import get_col_schema, get_schema
from hyperseti.viz.plotting import _get_extent
from hyperseti.viz import imshow_dedopp, imshow_waterfall, overlay_hits, plot_event
from hyperseti.processing.screening import SCREEN_FLAGS


def _make_synthetic_h5(path: Path, n_time: int = 16, n_beam: int = 2, n_chan: int = 512,
                       fch1: float = 1420.0, foff: float = -1e-6, tsamp: float = 10.0,
                       tstart: float = 60000.0, source: str = "SYNTH_SRC"):
    rng = np.random.default_rng(7)
    data = rng.normal(100.0, 2.0, size=(n_time, n_beam, n_chan)).astype("float32")
    # Inject a drifting tone in beam 0 around chan 256 and in beam 1 around chan 300
    for t in range(n_time):
        c0 = 256 + int(round(0.5 * t))
        if 0 <= c0 < n_chan:
            data[t, 0, c0] += 50.0
        c1 = 300 - int(round(0.25 * t))
        if 0 <= c1 < n_chan:
            data[t, 1, c1] += 40.0

    with h5py.File(path, "w") as h5:
        dset = h5.create_dataset("data", data=data)
        dset.attrs["source_name"] = source
        dset.attrs["tstart"] = tstart
        dset.attrs["tsamp"] = tsamp
        dset.attrs["fch1"] = fch1
        dset.attrs["foff"] = foff
        dset.attrs["src_raj"] = 12.0
        dset.attrs["src_dej"] = -30.0
        dset.attrs["telescope_id"] = 6
    return data


def _make_hits_df(fch1: float = 1420.0, foff: float = -1e-6, tsamp: float = 10.0, n_time: int = 16):
    duration = n_time * tsamp
    return pd.DataFrame({
        "drift_rate": [-0.5 * (foff * 1e6) / tsamp, 0.0, 0.25 * (foff * 1e6) / tsamp],
        "f_start": [fch1 + 256 * foff, fch1 + 10 * foff, fch1 + 300 * foff],
        "snr": [50.0, 30.0, 40.0],
        "driftrate_idx": [4, 2, 1],
        "channel_idx": [256, 10, 300],
        "gulp_channel_idx": [256, 10, 300],
        "beam_idx": [0, 0, 1],
        "boxcar_size": [1, 1, 2],
        "extent_lower": [-1, 0, -1],
        "extent_upper": [1, 0, 2],
        "duration": [duration, duration, duration],
        "f_end": [
            fch1 + 256 * foff + (-0.5 * (foff * 1e6) / tsamp) * duration / 1e6,
            fch1 + 10 * foff,
            fch1 + 300 * foff + (0.25 * (foff * 1e6) / tsamp) * duration / 1e6,
        ],
        "hit_sk": [0.95, 1.1, 12.0],
        "blk_sk": [1.01, 1.02, 2.5],
        "flag_frac": [0.0, 0.0, 0.1],
        "screen_pass": [True, True, False],
        "screen_flags": [0, 0, SCREEN_FLAGS["blk_sk"] | SCREEN_FLAGS["hit_sk"]],
        "b0_gulp_mean": [100.0, 0.0, 100.0],
        "b0_gulp_std": [2.0, 2.0, 2.0],
        "b1_gulp_mean": [100.0, 100.0, 100.0],
        "b1_gulp_std": [2.0, 2.0, 2.0],
        "n_poly": [1, 1, 1],
        "b0_gulp_poly_c0": [0.0, 0.0, 0.0],
        "b0_gulp_poly_c1": [0.0, 0.0, 0.0],
        "b1_gulp_poly_c0": [0.0, 0.0, 0.0],
        "b1_gulp_poly_c1": [0.0, 0.0, 0.0],
        "note": ["carrier", "edge", "rfi"],
    })


def test_top_level_cpu_exports():
    for sym in (
        "DataArray", "from_metadata", "split_metadata", "load_data", "from_h5", "from_fil",
        "HitBrowser", "HitDatabase", "imshow_waterfall", "imshow_dedopp",
        "overlay_hits", "plot_event", "screen_hits", "describe_flags",
        "find_events", "find_et_cadence",
    ):
        assert hasattr(hyperseti, sym), f"Missing top-level export: {sym}"


def test_plotting_extents_pcolormesh_and_overlays(tmp_path):
    h5_path = tmp_path / "plot_obs.h5"
    _make_synthetic_h5(h5_path, foff=-1.5e-6)  # -1.5 Hz channels
    hits = _make_hits_df(foff=-1.5e-6)

    with hyperseti.load_data(h5_path) as ds:
        # Sub-2 Hz channel spacing must not collapse via integer floor division
        cut = ds.sel({"frequency": slice(100, 101)})
        ex_x0, ex_x1, ex_y0, ex_y1 = _get_extent(cut, "frequency", "timestep")
        assert np.isclose(abs(ex_x1 - ex_x0), 1.5)
        assert (ex_y0, ex_y1) == (16.0, 0.0)

        ex_c = _get_extent(cut, "channel", "time_elapsed")
        # Pixels are centred on their channel: channel 100 spans [99.5, 100.5)
        assert ex_c == (99.5, 100.5, 160.0, 0.0)

        ex_mhz = _get_extent(ds, "frequency_mhz", "timestep")
        assert np.isclose(ex_mhz[0], 1420.0)

        with pytest.raises(ValueError):
            _get_extent(ds, "bad_x", "timestep")
        with pytest.raises(ValueError):
            _get_extent(ds, "channel", "bad_y")

        # Waterfall with ax=, percentile=, log=True, and drift-path overlay
        fig, ax = plt.subplots()
        ret_fig, ret_ax = imshow_waterfall(
            ds, xaxis="frequency", yaxis="time_elapsed",
            ax=ax, percentile=(1, 99), log=True,
        )
        assert ret_fig is fig and ret_ax is ax
        overlay_hits(hits.iloc[0], ax=ax)
        assert len(ax.lines) == 1
        assert len(ax.collections) == 1
        plt.close(fig)

    # Stepped dedoppler array should trigger pcolormesh rendering cleanly
    dr_stepped = np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0])
    dd_arr = DataArray(
        np.ones((len(dr_stepped), 1, 64), dtype="float32"),
        ("drift_rate", "beam_id", "frequency"),
        {
            "drift_rate": ArrayBasedDimensionScale("drift_rate", dr_stepped, "Hz/s"),
            "beam_id": DimensionScale("beam_id", 0, 1, 1),
            "frequency": DimensionScale("frequency", 1420.0, -1e-6, 64, "MHz"),
        },
        {"source": "STEPPED"},
    )
    fig, ax = plt.subplots()
    imshow_dedopp(dd_arr, xaxis="frequency_mhz", yaxis="driftrate", ax=ax)
    assert len(ax.collections) == 1  # QuadMesh from pcolormesh
    overlay_hits(hits.iloc[:1], ax=ax)
    assert len(ax.collections) == 2
    plt.close(fig)

    # Legacy pyplot colorbar workflow: imshow_dedopp(..., show_colorbar=False); plt.colorbar()
    fig_cb = plt.figure()
    plt.clf()
    imshow_dedopp(dd_arr, xaxis="channel", yaxis="driftrate", show_colorbar=False)
    cb = plt.colorbar()
    assert cb is not None
    plt.close(fig_cb)


def test_plot_event_cadence(tmp_path):
    arrays = []
    scans = []
    t0 = 60000.0
    for idx, is_on in enumerate((True, False, True, False)):
        p = tmp_path / f"scan_{idx}.h5"
        _make_synthetic_h5(p, tstart=t0 + idx * (200.0 / 86400.0), source="TARGET" if is_on else "OFF")
        ds = hyperseti.load_data(p)
        arrays.append(ds)
        hits = _make_hits_df().iloc[:1].copy() if is_on else _make_hits_df().iloc[0:0].copy()
        scans.append(Scan.from_data_array(hits, ds, is_on=is_on))

    events = pd.concat([
        scans[0].hits.assign(event_id=0, scan_idx=0, filename=scans[0].filename),
        scans[2].hits.assign(event_id=0, scan_idx=2, filename=scans[2].filename),
    ], ignore_index=True)

    try:
        fig, axes = plot_event(events, scans, event_id=0, padding=32, data_arrays=arrays)
        assert len(axes) == 4
        assert "ON [0]" in axes[0].get_title(loc="left")
        assert "OFF [1]" in axes[1].get_title(loc="left")
        plt.close(fig)

        # Also test loading via data_dir when data_arrays is not supplied
        fig2, axes2 = plot_event(events, scans, event_id=0, padding=32, data_dir=tmp_path)
        assert len(axes2) == 4
        plt.close(fig2)
    finally:
        for ds in arrays:
            ds.close()


@pytest.mark.parametrize("db_name", ["survey.hitdb", "survey.h5"])     # Parquet, HDF5
def test_hit_db_lifecycle_queries_and_schema(tmp_path, db_name):
    h5_path = tmp_path / "obs.h5"
    _make_synthetic_h5(h5_path)
    hits = _make_hits_df()
    db_path = tmp_path / db_name

    # Schema fixes
    assert get_col_schema("signal_extent")["units"] == "Hz"
    assert "_schema_path" not in get_schema()
    with pytest.raises(KeyError):
        get_col_schema("sub_b0_col")

    md = generate_metadata()
    assert "created_at" in md and "username" not in md

    # mode='a' initializes CLASS/VERSION and appends without wiping
    with HitDatabase(db_path, mode="a") as db:
        db.add_obs("obs1", hits, input_filename=h5_path, config={"dedoppler": {"max_dd": 5.0}})
        assert "obs1" in db
        assert len(db) == 1
        if db.format == "hdf5":
            assert db.h5.attrs["CLASS"] == "HYPERSETI_DB"
        else:
            assert db.h5 is None and os.path.isfile(db_path / "_hitdb.yaml")

        with pytest.raises(ValueError, match="overwrite=True"):
            db.add_obs("obs1", hits)

        db.add_obs("obs1", hits.iloc[:2], input_filename=h5_path,
                   config={"dedoppler": {"max_dd": 5.0}}, overwrite=True)
        db.add_obs("obs2", hits.iloc[1:2], input_filename=h5_path)
        assert len(db) == 2

        summary = db.summary()
        assert list(summary["obs_id"]) == ["obs1", "obs2"]
        assert list(summary["n_hits"]) == [2, 1]

        all_df = db.to_dataframe()
        assert len(all_df) == 3
        assert "obs_id" in all_df.columns

        q_df = db.query("snr >= 45")
        assert len(q_df) == 1

        # String column round-trip & missing config returns None
        obs2_df = db["obs2"]
        assert list(obs2_df["note"]) == ["edge"]
        assert db.get_obs_config("obs2") is None
        assert db.get_obs_config("obs1")["dedoppler"]["max_dd"] == 5.0
        assert "HitDatabase" in db._repr_html_()

        db.remove_obs("obs2")
        assert "obs2" not in db

    # Safe repr & close behavior
    assert "(closed)" in repr(db)
    assert "(closed)" in db._repr_html_()
    db.close()

    # browse_obs with data_dir after moving file
    moved_dir = tmp_path / "moved"
    moved_dir.mkdir()
    moved_h5 = moved_dir / "obs.h5"
    h5_path.rename(moved_h5)

    with HitDatabase(db_path, mode="r") as db:
        with pytest.raises(FileNotFoundError, match="data_array="):
            db.browse_obs("obs1")
        with db.browse_obs("obs1", data_dir=moved_dir) as hb:
            assert len(hb) == 2
            assert hb.config["dedoppler"]["max_dd"] == 5.0


def test_hit_browser_extraction_plotting_filtering_and_exports(tmp_path):
    h5_path = tmp_path / "browser.h5"
    _make_synthetic_h5(h5_path)
    hits = _make_hits_df()

    with hyperseti.load_data(h5_path) as ds:
        hb = HitBrowser(ds, hits, config={"dedoppler": {"max_dd": 4.0}})
        assert len(hb) == 3
        assert "SYNTH_SRC" in repr(hb)
        assert "HitBrowser" in hb._repr_html_()

        # Chained filter / query / sort
        filtered = hb.filter(screen_pass=True, min_snr=25.0).sort_values("snr", ascending=True)
        assert len(filtered) == 2
        assert filtered.hit_table.iloc[0]["snr"] == 30.0
        q_hb = hb.query("beam_idx == 1")
        assert len(q_hb) == 1

        # extract_hit: edge clamping (channel 10 with padding=64 -> [0, 75)), mean == 0.0, beam 1 preprocessing
        edge_cut = hb.extract_hit(1, padding=64, space="cpu")
        assert edge_cut.shape[2] == 10 + 64 + 1
        b1_cut = hb.extract_hit(hb.hit_table.iloc[2], padding=32, space="cpu")
        assert b1_cut.shape[1] == 2

        # Rich hit_summary with decoded screen_flags
        summ = hb.hit_summary(2)
        assert "blk_sk" in summ["screen_flags"].iloc[0]
        assert "hit_sk" in summ["screen_flags"].iloc[0]

        # view_hit on negative foff zero-drift hit (must have >= 32 drift rows, not 1!)
        fig, ax = hb.view_hit(1, padding=32, plot="dedoppler", show_summary=False, overlay_hit=True)
        assert len(ax.images[0].get_array()) >= 32
        plt.close(fig)

        # view_hit in dual and ddsk modes on CPU without CuPy
        fig_d, (ax1, ax2) = hb.view_hit(0, padding=32, plot="dual", show_summary=False,
                                        overlay_hit=True, xaxis="frequency")
        assert len(ax1.lines) == 1 and len(ax2.collections) == 1
        plt.close(fig_d)

        fig_sk, ax_sk = hb.view_hit(0, padding=32, plot="ddsk", show_summary=False)
        assert ax_sk is not None
        plt.close(fig_sk)

        # Contact-sheet view_hits
        fig_grid, axes_grid = hb.view_hits(ncols=2, max_hits=3, padding=32)
        assert axes_grid.shape == (2, 2)
        assert not axes_grid[1, 1].get_visible()
        plt.close(fig_grid)

        # Exports: to_db (append mode), to_csv, to_dat
        db_out = tmp_path / "exports.hitdb"
        hb.to_db(db_out, "run1")
        hb.to_db(db_out, "run2")
        with HitDatabase(db_out, mode="r") as db:
            assert db.list_obs() == ["run1", "run2"]
            assert db.get_obs_config("run1")["dedoppler"]["max_dd"] == 4.0

        csv_out = tmp_path / "hits.csv"
        dat_out = tmp_path / "hits.dat"
        hb.to_csv(csv_out)
        hb.to_dat(dat_out)
        assert csv_out.exists()
        assert "max_drift_rate:   4.000000" in dat_out.read_text()
