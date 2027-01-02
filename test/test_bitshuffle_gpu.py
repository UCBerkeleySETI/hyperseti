"""Tests for GPU bitshuffle + LZ4 decompression under the DataArray space='gpu' pattern."""
from __future__ import annotations

import h5py
import hdf5plugin
import numpy as np
import pytest

from hyperseti.io import from_h5
from hyperseti.io.bitshuffle import BitshuffleReader
from hyperseti.io.hdf5 import HDF5DatasetProxy
from hyperseti.test_data import voyager_h5
from hyperseti.utils.gpu import HAS_CUPY, cp, to_numpy


def _write_h5(path, data: np.ndarray, *, chunks=None, compression='bitshuffle_lz4',
              foff: float = -2.7939677e-6, fch1: float = 1500.0, tsamp: float = 18.253611):
    """Write a filterbank-style HDF5 file with the requested chunking and compression."""
    kwargs = {}
    if chunks is not None:
        kwargs['chunks'] = chunks
    if compression == 'bitshuffle_lz4':
        kwargs.update(hdf5plugin.Bitshuffle(nelems=0, cname='lz4'))
    elif compression == 'bitshuffle_none':
        kwargs.update(hdf5plugin.Bitshuffle(nelems=0, cname='none'))
    elif compression == 'gzip':
        kwargs['compression'] = 'gzip'
    elif compression is None:
        pass
    else:
        raise ValueError(compression)

    with h5py.File(path, 'w') as h5:
        d = h5.create_dataset('data', data=data, **kwargs)
        d.attrs['fch1'] = fch1
        d.attrs['foff'] = foff
        d.attrs['tsamp'] = tsamp
        d.attrs['tstart'] = 59000.0
        d.attrs['nchans'] = data.shape[2]
        d.attrs['nifs'] = data.shape[1]
        d.attrs['source_name'] = 'SYNTH'
        h5.attrs['CLASS'] = 'FILTERBANK'
    return path


# ---------------------------------------------------------------------------
# CPU-only tests (run in both default and GPU environments)
# ---------------------------------------------------------------------------

def test_reader_eligibility_and_fallbacks(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.gamma(50.0, 1e6, size=(8, 1, 16384)).astype('<f4')

    p_ok = _write_h5(tmp_path / 'ok.h5', x, chunks=(1, 1, 8192), compression='bitshuffle_lz4')
    p_raw = _write_h5(tmp_path / 'raw.h5', x, chunks=(1, 1, 8192), compression=None)
    p_contig = _write_h5(tmp_path / 'contig.h5', x, chunks=None, compression=None)
    p_gzip = _write_h5(tmp_path / 'gzip.h5', x, chunks=(1, 1, 8192), compression='gzip')
    p_nolz4 = _write_h5(tmp_path / 'nolz4.h5', x, chunks=(1, 1, 8192), compression='bitshuffle_none')
    p_u8 = _write_h5(tmp_path / 'u8.h5', np.zeros((8, 1, 16384), dtype='u1'),
                     chunks=(1, 1, 8192), compression='bitshuffle_lz4')

    with h5py.File(p_ok, 'r') as h5:
        r = BitshuffleReader(h5['data'], str(p_ok))
        assert r.eligible and r.ineligible_reason is None
        r.close()

    for path in (p_raw, p_contig, p_gzip, p_nolz4, p_u8):
        with h5py.File(path, 'r') as h5:
            r = BitshuffleReader(h5['data'], str(path))
            assert not r.eligible and r.ineligible_reason is not None
            assert r.stage((slice(None), slice(None), slice(0, 4096))) is None
            r.close()


def test_incremental_walk_cache_and_cleanup(tmp_path):
    rng = np.random.default_rng(2)
    x = rng.gamma(50.0, 1e6, size=(4, 1, 65536)).astype('<f4')
    p = _write_h5(tmp_path / 'inc.h5', x, chunks=(1, 1, 65536), compression='bitshuffle_lz4')

    with h5py.File(p, 'r') as h5:
        r = BitshuffleReader(h5['data'], str(p))
        assert r.eligible
        # Sequential overlapping gulps inside one chunk should extend _walked incrementally
        s0 = r.stage((slice(None), slice(None), slice(0, 16384)))
        assert s0 is not None and s0.out_shape == (4, 1, 16384)
        assert all(len(v) == 9 for v in r._walked.values())         # 8 blocks + end

        s1 = r.stage((slice(None), slice(None), slice(16384 - 192, 32768 + 192)))
        assert s1 is not None and s1.out_shape == (4, 1, 16384 + 384)
        assert all(len(v) == 18 for v in r._walked.values())        # extended to block 17

        s2 = r.stage((slice(None), slice(None), slice(32768, 65536)))
        assert s2 is not None and s2.out_shape == (4, 1, 32768)
        assert all(len(v) == 33 for v in r._walked.values())        # full 32 blocks cached

        # Re-reading an interior sub-range hits the complete cache directly
        s3 = r.stage((slice(1, 3), slice(None), slice(5000, 12000)))
        assert s3 is not None and s3.out_shape == (2, 1, 7000)

        # Non-unit stride returns None (signals caller fallback)
        assert r.stage((slice(None), slice(None), slice(0, 8192, 2))) is None

        assert r._fd is not None
        r.close()
        assert r._fd is None
        assert len(r._walked) == 0


def test_from_h5_gpu_decompress_flag_and_close(tmp_path):
    x = np.ones((4, 1, 4096), dtype='<f4')
    p = _write_h5(tmp_path / 'flag.h5', x, chunks=(1, 1, 4096), compression='bitshuffle_lz4')

    with pytest.raises(ValueError, match="gpu_decompress"):
        from_h5(p, gpu_decompress='bogus')

    with from_h5(p, gpu_decompress=False) as ds_raw:
        assert isinstance(ds_raw.data, h5py.Dataset)
        assert np.array_equal(ds_raw.sel({'frequency': slice(0, 1024)}, space='cpu').data, x[:, :, :1024])

    with from_h5(p, gpu_decompress='auto') as ds:
        assert isinstance(ds.data, HDF5DatasetProxy)
        assert ds.fh.id.valid
        assert np.array_equal(ds.sel({'frequency': slice(0, 1024)}, space='cpu').data, x[:, :, :1024])
    assert not ds.fh.id.valid


# ---------------------------------------------------------------------------
# GPU tests (skipped cleanly without CuPy / CUDA)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_CUPY, reason="CuPy / CUDA required")
@pytest.mark.parametrize(
    "shape,chunks,slices",
    [
        # Standard BL single-row large chunk + unaligned overlap
        ((16, 1, 65536), (1, 1, 65536), [
            {'frequency': slice(0, 16384)},
            {'frequency': slice(16384 - 192, 32768 + 192)},
            {'frequency': slice(32768 - 192, 49152 + 192)},
            {'frequency': slice(49152 - 192, 65536)},
            {'frequency': slice(123, 65000)},
        ]),
        # Multiple small chunks per row
        ((16, 1, 65536), (1, 1, 8192), [
            {'frequency': slice(0, 20000)},
            {'frequency': slice(8000, 25000)},
            {'time': slice(3, 11), 'frequency': slice(500, 17000)},
        ]),
        # Multi-row chunk
        ((16, 1, 32768), (16, 1, 8192), [
            {'frequency': slice(0, 32768)},
            {'time': slice(2, 13), 'frequency': slice(100, 19000)},
        ]),
        # Multi-beam (T, B, F)
        ((8, 3, 32768), (4, 1, 8192), [
            {'frequency': slice(100, 25000)},
            {'time': slice(1, 7), 'beam_id': slice(1, 3), 'frequency': slice(500, 18000)},
        ]),
        # Multi-beam packed inside a single chunk along beam_id
        ((8, 2, 16384), (4, 2, 8192), [
            {'frequency': slice(0, 16384)},
            {'time': slice(2, 6), 'beam_id': slice(1, 2), 'frequency': slice(250, 12345)},
        ]),
        # Trailing partial bitshuffle block (e.g. 1033216 / 999424 style, cc % 2048 == 1024)
        ((8, 1, 3 * 7168), (1, 1, 7168), [
            {'frequency': slice(0, 3 * 7168)},
            {'frequency': slice(5000, 15000)},
            {'frequency': slice(6000, 7168)},
        ]),
        # Non-divisible dataset shape (HDF5 edge-padded chunks in both time and frequency)
        ((15, 1, 50000), (8, 1, 16384), [
            {'frequency': slice(0, 50000)},
            {'time': slice(2, 15), 'frequency': slice(16000, 50000)},
        ]),
    ],
)
def test_gpu_bitshuffle_is_bit_exact(tmp_path, shape, chunks, slices):
    rng = np.random.default_rng(42)
    x = rng.gamma(102.0, 1e7, size=shape).astype('<f4')
    # Plant special IEEE-754 bit patterns to verify exact bit preservation
    x[0, 0, 0] = np.float32(-0.0)
    x[0, 0, 7] = np.float32(1e-40)                  # subnormal
    x[-1, -1, -1] = np.float32(3.1415927)
    p = _write_h5(tmp_path / 'exact.h5', x, chunks=chunks, compression='bitshuffle_lz4')

    with from_h5(p, gpu_decompress=True) as ds:
        assert ds.data.can_gpu_read
        for sel in slices:
            g = ds.sel(sel, space='gpu')
            c = ds.sel(sel, space='cpu')
            assert g.space == 'gpu'
            assert g.shape == c.shape
            g_np = to_numpy(g.data)
            assert np.array_equal(g_np.view(np.uint32), c.data.view(np.uint32))


@pytest.mark.skipif(not HAS_CUPY, reason="CuPy / CUDA required")
def test_sel_freq_iterate_empty_and_fallbacks_gpu(tmp_path):
    rng = np.random.default_rng(7)
    x = rng.gamma(50.0, 1e6, size=(8, 1, 32768)).astype('<f4')
    p_bs = _write_h5(tmp_path / 'bs.h5', x, chunks=(1, 1, 16384), compression='bitshuffle_lz4')
    p_raw = _write_h5(tmp_path / 'raw.h5', x, chunks=(1, 1, 16384), compression=None)

    with from_h5(p_bs) as ds:
        assert ds.data.can_gpu_read
        # sel_freq with space='gpu'
        f_mid = float(ds.frequency.start.to('MHz').value + 16000 * ds.frequency.step.to('MHz').value)
        g_sub = ds.sel_freq(f_mid - 0.01, f_mid + 0.01, space='gpu')
        c_sub = ds.sel_freq(f_mid - 0.01, f_mid + 0.01, space='cpu')
        assert g_sub.space == 'gpu'
        assert np.array_equal(to_numpy(g_sub.data), c_sub.data)

        # iterate_through_data with overlap and space='gpu'
        gpu_chunks = list(ds.iterate_through_data({'frequency': 8192}, overlap={'frequency': 192}, space='gpu'))
        cpu_chunks = list(ds.iterate_through_data({'frequency': 8192}, overlap={'frequency': 192}, space='cpu'))
        assert len(gpu_chunks) == len(cpu_chunks)
        for gc, cc in zip(gpu_chunks, cpu_chunks):
            assert gc.space == 'gpu'
            assert np.array_equal(to_numpy(gc.data), cc.data)

        # Strided slice falls back cleanly to CPU + as_gpu
        g_stride = ds.sel({'frequency': slice(10, 10000, 3)}, space='gpu')
        c_stride = ds.sel({'frequency': slice(10, 10000, 3)}, space='cpu')
        assert g_stride.space == 'gpu'
        assert np.array_equal(to_numpy(g_stride.data), c_stride.data)

        # Empty slice
        g_empty = ds.sel({'frequency': slice(100, 100)}, space='gpu')
        assert g_empty.space == 'gpu' and g_empty.shape == (8, 1, 0)

    # Uncompressed HDF5 falls back transparently on space='gpu'
    with from_h5(p_raw) as ds_raw:
        assert not ds_raw.data.can_gpu_read
        g = ds_raw.sel({'frequency': slice(100, 5000)}, space='gpu')
        assert g.space == 'gpu'
        assert np.array_equal(to_numpy(g.data), x[:, :, 100:5000])


@pytest.mark.skipif(not HAS_CUPY, reason="CuPy / CUDA required")
def test_corrupt_lz4_block_raises(tmp_path):
    rng = np.random.default_rng(9)
    x = rng.gamma(50.0, 1e6, size=(4, 1, 8192)).astype('<f4')
    p = _write_h5(tmp_path / 'corrupt.h5', x, chunks=(1, 1, 8192), compression='bitshuffle_lz4')

    # Flip bytes inside the first chunk's LZ4 payload (past the 12B header + 4B block length)
    with h5py.File(p, 'r') as h5:
        offsets = []
        h5['data'].id.chunk_iter(lambda c: offsets.append((c.byte_offset, c.size)))
    off, size = offsets[0]
    raw = bytearray(p.read_bytes())
    raw[off + 16:off + min(size, 64)] = b'\xff' * (min(size, 64) - 16)
    p.write_bytes(raw)

    with from_h5(p) as ds:
        assert ds.data.can_gpu_read
        with pytest.raises(ValueError, match="corrupt"):
            ds.sel({'frequency': slice(0, 8192)}, space='gpu')


@pytest.mark.skipif(not HAS_CUPY, reason="CuPy / CUDA required")
def test_decode_kernel_manager_lifecycle(tmp_path):
    from hyperseti.kernels import BitshuffleDecodeMan

    rng = np.random.default_rng(11)
    x = rng.gamma(50.0, 1e6, size=(4, 1, 16384)).astype('<f4')
    p = _write_h5(tmp_path / 'km.h5', x, chunks=(1, 1, 16384), compression='bitshuffle_lz4')

    with from_h5(p) as ds:
        staged = ds.data.stage_gpu((slice(None), slice(None), slice(100, 12000)))
        assert staged is not None
        km = BitshuffleDecodeMan()
        out1 = km.execute(staged)
        assert km.nbytes > 0
        assert 'bitshuffle_decode' in km.info()
        assert np.array_equal(to_numpy(out1), x[:, :, 100:12000])

        # Re-execute into preallocated buffer
        prealloc = cp.empty((4, 1, 11900), dtype=cp.float32)
        out2 = km.execute(staged, out=prealloc)
        assert out2 is prealloc
        assert np.array_equal(to_numpy(out2), x[:, :, 100:12000])

        # Free and re-use cleanly
        km.free()
        assert km.nbytes == 0
        out3 = km.execute(staged)
        assert np.array_equal(to_numpy(out3), x[:, :, 100:12000])
        km.free()


@pytest.mark.skipif(not HAS_CUPY, reason="CuPy / CUDA required")
def test_find_et_parity_and_memory_reuse(tmp_path):
    import hyperseti

    rng = np.random.default_rng(123)
    n_t, n_f = 16, 1 << 18
    x = rng.gamma(100.0, 1e6, size=(n_t, 1, n_f)).astype('<f4')
    # Inject two drifting signals across gulp boundaries
    for t in range(n_t):
        x[t, 0, 50000 + t] += 1.5e8
        x[t, 0, 131072 - 4 + t] += 1.5e8
    p = _write_h5(tmp_path / 'synth_bs.h5', x, chunks=(1, 1, 1 << 17), compression='bitshuffle_lz4')

    sv = {'dedoppler.kernel': 'ddsk', 'dedoppler.max_dd': 2.0, 'hitsearch.threshold': 10.0}
    with from_h5(p, gpu_decompress=False) as ds_cpu:
        hb_cpu = hyperseti.find_et(ds_cpu, gulp_size=1 << 16, verbose=False, set_values=sv)
    for prefetch in (True, False):
        with from_h5(p, gpu_decompress=True) as ds_gpu:
            assert ds_gpu.data.can_gpu_read
            hb_gpu = hyperseti.find_et(ds_gpu, gulp_size=1 << 16, prefetch=prefetch,
                                       verbose=False, set_values=sv)
        assert len(hb_gpu.hit_table) == len(hb_cpu.hit_table)
        assert len(hb_gpu.hit_table) >= 2
        assert np.allclose(hb_gpu.hit_table['snr'].to_numpy(), hb_cpu.hit_table['snr'].to_numpy(), atol=0, rtol=0)
        assert np.allclose(hb_gpu.hit_table['f_start'].to_numpy(), hb_cpu.hit_table['f_start'].to_numpy(), atol=0, rtol=0)

    # Voyager 1 real file parity
    with from_h5(voyager_h5, gpu_decompress=False) as ds_v_cpu:
        hb_v_cpu = hyperseti.find_et(ds_v_cpu, gulp_size=1 << 18, verbose=False, set_values=sv)
    with from_h5(voyager_h5, gpu_decompress=True) as ds_v_gpu:
        hb_v_gpu = hyperseti.find_et(ds_v_gpu, gulp_size=1 << 18, verbose=False, set_values=sv)
    assert len(hb_v_gpu.hit_table) == len(hb_v_cpu.hit_table)
    assert np.allclose(hb_v_gpu.hit_table['snr'].to_numpy(), hb_v_cpu.hit_table['snr'].to_numpy(), atol=0, rtol=0)

    # Repeated searches should reuse GPU memory pool without leaking
    pool = cp.get_default_memory_pool()
    for _ in range(2):
        with hyperseti.find_et(p, gulp_size=1 << 16, verbose=False, set_values=sv):
            pass
    before = pool.total_bytes()
    for _ in range(3):
        with hyperseti.find_et(p, gulp_size=1 << 16, verbose=False, set_values=sv):
            pass
    assert pool.total_bytes() <= int(before * 1.05) + (1 << 20)
