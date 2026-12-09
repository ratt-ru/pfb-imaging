"""UVW synthesis and rephasing conventions."""

import numpy as np


def test_measures_uses_absolute_station_indices(needs_rephasing):
    # Deferred: this test exercises the optional measures runtime.
    from pfb_imaging.utils.astrometry import synthesize_uvw

    stations = np.array(
        [
            [5109360.0, 2006852.0, -3238948.0],
            [5109460.0, 2006652.0, -3238900.0],
            [5109420.0, 2006800.0, -3238913.0],
            [5109490.0, 2006900.0, -3238999.0],
        ]
    )
    a1 = np.array([0, 1, 2, 3])
    a2 = np.array([2, 0, 1, 2])
    times = np.full(4, 5e9)
    phase = np.array([1.0, -0.5])
    full = synthesize_uvw(stations, times, a1, a2, phase)
    rows = [3, 2]
    np.testing.assert_allclose(synthesize_uvw(stations, times[rows], a1[rows], a2[rows], phase), full[rows])
