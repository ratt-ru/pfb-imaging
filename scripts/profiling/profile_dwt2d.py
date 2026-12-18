"""Time forward and inverse 2D wavelet kernels on one image plane.

Run from the repository root with
``uv run python scripts/profiling/profile_dwt2d.py --nx 2048 --ny 1024``.
"""

import argparse
from functools import partial
from timeit import repeat

import numpy as np
import pywt
from _common import setup_threads

from pfb_imaging.operators.psi import make_band_dictionary
from pfb_imaging.wavelets import dwt2d, idwt2d_inplace


def profile_dwt2d(data, wavelet, nlevel, warmup, repeats):
    """Use the production band's filters, packing indices and scratch outside the timed region."""
    ny, nx = data.shape
    band = make_band_dictionary(nx, ny, (wavelet,), nlevel)
    coeffs = np.zeros((band.nymax, band.nxmax))
    recovered = band.image
    layout = (band.cbuff, band.iy[0], band.ix[0], band.sy[0], band.sx[0])
    forward = partial(dwt2d, data, coeffs, *layout, band.dec_lo[0], band.dec_hi[0], nlevel)
    inverse = partial(
        idwt2d_inplace,
        coeffs,
        recovered,
        *layout,
        band.spy[0],
        band.spx[0],
        band.rec_lo[0],
        band.rec_hi[0],
        nlevel,
    )

    def round_trip():
        forward()
        inverse()

    for _ in range(max(1, warmup)):
        round_trip()
    print(f"\n{wavelet}, {nlevel} levels, max round-trip error {np.max(np.abs(data - recovered)):.2e}")
    # Synthesis consumes the approximation blocks. Refresh them outside the timer.
    for name, operation, setup in (
        ("forward", forward, "pass"),
        ("in-place inverse", inverse, forward),
        ("round trip", round_trip, "pass"),
    ):
        times = np.asarray(repeat(operation, setup=setup, repeat=repeats, number=1)) * 1e3
        print(f"  {name:16s} median {np.median(times):8.3f} ms, best {times.min():8.3f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=2048, help="Image columns")
    parser.add_argument("--ny", type=int, default=2048, help="Image rows")
    parser.add_argument("--nlevel", type=int, default=3, help="Maximum decomposition levels")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup iterations")
    parser.add_argument("--repeats", type=int, default=30, help="Timed iterations")
    parser.add_argument("--nthreads", type=int, default=None, help="Numba threads (default: all cores)")
    args = parser.parse_args()
    if args.repeats < 1 or args.nlevel < 1 or args.nx % 2 or args.ny % 2:
        parser.error("Use even image dimensions, at least one level and at least one timed iteration")
    nthreads = setup_threads(args.nthreads)
    data = np.random.default_rng(42).standard_normal((args.ny, args.nx))
    print(f"Image {data.shape}, threads={nthreads}, warmup={args.warmup}, repeats={args.repeats}")

    for wavelet in ("db1", "db2", "db3", "db4", "db5"):
        nlevel = min(args.nlevel, pywt.dwt_max_level(min(data.shape), wavelet))
        if nlevel < 1:
            print(f"Skipping {wavelet}, no valid decomposition level")
            continue
        profile_dwt2d(data, wavelet, nlevel, args.warmup, args.repeats)


if __name__ == "__main__":
    main()
