"""Time and GPU memory of a search with each dedoppler kernel, against the number of boxcar widths.

Searches one gulp of simulated noise with a few drifting tones. Run it on an idle GPU:

    pixi run -e gpu python benchmarks/search_kernels.py --widths 1 2 6 10
    pixi run -e gpu python benchmarks/search_kernels.py --n-chan 262144 --max-dd 4 --json out.json

``search`` is the time of one search pass (dedoppler, filters and peak finding, without
preprocessing or blanking), the median of several runs. ``peak`` is the largest amount of GPU
memory in use at any moment of a complete ``GulpPipeline.run()``, including the gulp itself and
preprocessing. ``pool`` is what CuPy has reserved by then, which is what other programs see.
Neither includes the CUDA context (roughly 200 MiB).
"""
from __future__ import annotations

import argparse
import json
import time

import cupy as cp
import numpy as np

from hyperseti.config import resolve_config
from hyperseti.injection import inject_signals, make_background
from hyperseti.utils.log import set_pipeline_log_level
from hyperseti.pipeline import GulpPipeline, create_kernel_managers

MIB = 2**20


class PeakMemory(cp.cuda.memory_hook.MemoryHook):
    """Largest number of bytes in use in the default memory pool."""
    name = 'PeakMemory'

    def __init__(self) -> None:
        self.peak = 0

    def malloc_postprocess(self, **kwargs) -> None:
        self.peak = max(self.peak, cp.get_default_memory_pool().used_bytes())


def make_gulp(n_chan: int, n_beam: int, n_time: int):
    """Simulated gulp in CPU memory: noise, and four tones of S/N 60 at different drift rates."""
    data = make_background(n_chan=n_chan, n_beam=n_beam, n_time=n_time, seed=1)
    tones = [{'channel': int(n_chan * f), 'drift_rate': d, 'snr': 60.0}
             for f, d in ((0.2, 0.1), (0.4, -0.7), (0.6, 1.9), (0.8, -3.4))]
    return inject_signals(data, tones)


def to_gpu(data):
    """Copy of a DataArray on the GPU."""
    return data.sel({'frequency': slice(0, data.shape[2])}, space='gpu')


def time_search(data, config: dict, n_run: int) -> list[float]:
    """Seconds taken by each of ``n_run`` search passes, after one pass to warm up."""
    managers, times = create_kernel_managers(), []
    for run in range(n_run + 1):
        pipeline = GulpPipeline(to_gpu(data), config, kernel_managers=managers)
        pipeline.preprocess()
        cp.cuda.Device().synchronize()
        start = time.perf_counter()
        pipeline._search_boxcar_trials()
        cp.cuda.Device().synchronize()
        if run:
            times.append(time.perf_counter() - start)
    return times


def measure_memory(data, config: dict) -> dict[str, float]:
    """GPU memory of one complete search, in MiB."""
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    managers = create_kernel_managers()
    with PeakMemory() as hook:
        GulpPipeline(to_gpu(data), config, kernel_managers=managers).run()
    return {'peak': hook.peak / MIB, 'pool': pool.total_bytes() / MIB,
            'workspace': sum(m.nbytes for m in managers.values()) / MIB}


def main() -> None:
    """Command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--kernels', nargs='+', default=['ddsk', 'jetsum'], choices=['dedoppler', 'ddsk', 'jetsum'])
    parser.add_argument('--widths', type=int, nargs='+', default=[1, 2, 4, 6, 8, 10], help='numbers of boxcar widths')
    parser.add_argument('--max-dd', type=float, nargs='+', default=[10.0], help='largest drift rates, Hz/s')
    parser.add_argument('--n-chan', type=int, nargs='+', default=[2**20], help='channels per gulp')
    parser.add_argument('--n-beam', type=int, nargs='+', default=[1])
    parser.add_argument('--n-time', type=int, nargs='+', default=[16])
    parser.add_argument('--plan', default='auto', choices=['auto', 'hybrid', 'stepped', 'optimal'])
    parser.add_argument('--threshold', type=float, default=20.0)
    parser.add_argument('--n-run', type=int, default=7, help='timed runs per case; 0 measures memory only')
    parser.add_argument('--json', help='also write the results to this file')
    args = parser.parse_args()
    set_pipeline_log_level(50)

    print(f"GPU: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}")
    print(f"{'kernel':>9} {'chan':>8} {'beam':>4} {'time':>4} {'max_dd':>6} {'widths':>6} | "
          f"{'search':>9} | {'peak':>9} {'pool':>9} {'workspace':>9}")
    rows = []
    for n_chan, n_beam, n_time in ((c, b, t) for c in args.n_chan for b in args.n_beam for t in args.n_time):
        data = make_gulp(n_chan, n_beam, n_time)
        for max_dd, n_width, kernel in ((d, w, k) for d in args.max_dd for w in args.widths for k in args.kernels):
            settings = dict(kernel=kernel, plan=args.plan, max_dd=max_dd, threshold=args.threshold, n_boxcar=n_width)
            row = dict(kernel=kernel, n_chan=n_chan, n_beam=n_beam, n_time=n_time, max_dd=max_dd, n_width=n_width,
                       **measure_memory(data, resolve_config('standard', **settings)))
            row['search_ms'] = None
            if args.n_run:
                times = time_search(data, resolve_config('standard', n_blank=1, **settings), args.n_run)
                row['search_ms'] = float(np.median(times)) * 1e3
            cp.get_default_memory_pool().free_all_blocks()
            rows.append(row)
            search = f"{row['search_ms']:6.1f} ms" if args.n_run else f"{'-':>9}"
            print(f"{kernel:>9} {n_chan:8d} {n_beam:4d} {n_time:4d} {max_dd:6g} {n_width:6d} | {search} | "
                  f"{row['peak']:5.0f} MiB {row['pool']:5.0f} MiB {row['workspace']:5.0f} MiB", flush=True)
    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(rows, fh, indent=1)


if __name__ == '__main__':
    main()
