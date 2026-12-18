"""Profile wavelet analysis and synthesis on the same (band, row, column) cube.

Compare the threaded dictionary with the deconvolution worker pool. A single
band runs in process. For multiple bands the report includes per-actor RSS
and USS. Use --no-ray to time only the threaded dictionary.

For individual transform kernels see profile_dwt2d.py.
"""

import argparse
import gc
from time import perf_counter

import numpy as np
import psutil
import pywt
from _common import setup_threads

from pfb_imaging.operators.band_worker import BandWorkerPool
from pfb_imaging.operators.psi import WaveletDictionary, WaveletDictionaryRay


def profile_psi(psi, data, warmup, repeats):
    """Report median and best timings, reconstruction error and sampled RSS growth."""
    print(f"\n{type(psi).__name__}")
    alpha = np.empty((psi.nband, psi.nbasis, psi.nymax, psi.nxmax))
    recovered = np.empty_like(data)
    for _ in range(warmup):
        psi.dot(data, alpha)
        psi.hdot(alpha, recovered)

    gc.collect()
    process = psutil.Process()
    rss_before = rss_peak = process.memory_info().rss
    dot_times, hdot_times = np.empty((2, repeats))
    for i in range(repeats):
        start = perf_counter()
        psi.dot(data, alpha)
        middle = perf_counter()
        psi.hdot(alpha, recovered)
        end = perf_counter()
        dot_times[i] = middle - start
        hdot_times[i] = end - middle
        rss_peak = max(rss_peak, process.memory_info().rss)

    round_trip = dot_times + hdot_times
    for name, times in (("dot", dot_times), ("hdot", hdot_times), ("round trip", round_trip)):
        print(f"  {name:12s} median {np.median(times) * 1e3:8.3f} ms, best {times.min() * 1e3:8.3f} ms")
    print(f"  Max round-trip error {np.max(np.abs(psi.nbasis * data - recovered)):.2e}")
    print(f"  Main process RSS grew by {(rss_peak - rss_before) / 1e6:.1f} MB during timing")
    return np.median(round_trip)


def print_actor_memory(actors):
    """Report per-actor memory, separating resident pages from private pages."""
    # deferred: the single-band and --no-ray benchmarks need no Ray runtime
    import ray

    memories = ray.get([actor.get_memory_mb.remote() for actor in actors])
    print(f"\n  {'actor':>8s}  {'RSS (MB)':>10s}  {'USS (MB)':>10s}  {'shared (MB)':>12s}")
    for i, info in enumerate(memories):
        print(f"  {i:>8d}  {info['rss']:10.1f}  {info['uss']:10.1f}  {info['rss'] - info['uss']:12.1f}")
    print(f"  Private memory across actors {sum(info['uss'] for info in memories):.1f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=512, help="Image columns")
    parser.add_argument("--ny", type=int, default=512, help="Image rows")
    parser.add_argument("--nband", type=int, default=4, help="Number of frequency bands")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations (includes JIT)")
    parser.add_argument("--repeats", type=int, default=10, help="Timed iterations")
    parser.add_argument("--nlevel", type=int, default=3, help="Maximum wavelet decomposition levels")
    parser.add_argument("--psi-nthreads", type=int, default=1, help="Threads per band")
    parser.add_argument("--no-ray", action="store_true", help="Skip WaveletDictionaryRay benchmark")
    parser.add_argument("--nthreads", type=int, default=None, help="Numba threads (default: all cores)")
    args = parser.parse_args()
    nx, ny, nband = args.nx, args.ny, args.nband
    bases = ("self", "db1", "db2", "db3", "db4", "db5")
    nlevel = min(args.nlevel, *(pywt.dwt_max_level(min(nx, ny), basis) for basis in bases[1:]))
    if nlevel < 1 or nx % 2 or ny % 2:
        parser.error("Use even image dimensions supporting at least one level for all bases")
    if nband < 1 or args.repeats < 1:
        parser.error("Use at least one band and one timed iteration")

    if not args.no_ray and nband > 1:
        # deferred: start workers before loading Numba's TBB threading layer
        import ray

        ray.init(ignore_reinit_error=True)

    nthreads = setup_threads(args.nthreads)
    data = np.random.default_rng(42).standard_normal((nband, ny, nx))
    print(f"Image {data.shape} ({data.nbytes / 1e6:.1f} MB), bases {bases}, levels={nlevel}")
    print(
        f"Numba threads={nthreads}, threads per band={args.psi_nthreads}, warmup={args.warmup}, repeats={args.repeats}"
    )
    with WaveletDictionary(nband, nx, ny, bases, nlevel, nthreads=args.psi_nthreads) as local:
        local_time = profile_psi(local, data, args.warmup, args.repeats)

    if args.no_ray:
        return
    workers = BandWorkerPool(nband, args.psi_nthreads)
    try:
        pooled = WaveletDictionaryRay(nband, nx, ny, bases, nlevel, nthreads=args.psi_nthreads, workers=workers)
        pooled_time = profile_psi(pooled, data, args.warmup, args.repeats)
        print(f"\nMedian round-trip time ratio (worker pool / threaded) {pooled_time / local_time:.2f}")
        if workers.actors:
            print_actor_memory(workers.actors)
    finally:
        workers.shutdown()


if __name__ == "__main__":
    main()
