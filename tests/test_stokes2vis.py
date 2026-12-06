"""Unit tests for pure helpers in utils/stokes2vis."""

import numpy as np
import pytest
from africanus.averaging import bda, time_and_channel
from numpy.testing import assert_allclose
from pfb_model_spec.utils.degrid import pixel_lm

from pfb_imaging.operators.gridder import wgridder_conventions
from pfb_imaging.utils.beam import beam_on_image_grid
from pfb_imaging.utils.stokes2vis import integration_edges, real_beam_maps


def test_real_maps_pass_through_with_zero_ratio():
    maps = [np.ones((3, 4)), 2.0 * np.ones((3, 4))]
    out, ratio = real_beam_maps(maps)
    assert out.shape == (2, 3, 4)
    assert out.dtype == np.float64
    assert ratio == 0.0
    assert_allclose(out[1], 2.0)


def test_complex_maps_keep_only_the_real_part():
    m = np.full((2, 2), 3.0 + 4.0j, dtype=np.complex64)
    out, ratio = real_beam_maps([m])
    assert out.dtype == np.float64
    assert_allclose(out[0], 3.0)
    assert ratio == pytest.approx(4.0 / 3.0)


def test_ratio_is_the_max_over_correlations():
    a = np.full((2, 2), 1.0 + 0.1j, dtype=np.complex64)
    b = np.full((2, 2), 1.0 + 0.5j, dtype=np.complex64)
    _, ratio = real_beam_maps([a, b])
    assert ratio == pytest.approx(0.5)


def test_zero_real_part_does_not_divide_by_zero():
    m = np.full((2, 2), 1.0j, dtype=np.complex64)
    out, ratio = real_beam_maps([m])
    assert_allclose(out[0], 0.0)
    assert np.isfinite(ratio)


def test_mixed_real_and_complex_maps():
    out, ratio = real_beam_maps([np.ones((2, 2)), np.full((2, 2), 1.0 + 0.25j)])
    assert out.shape == (2, 2, 2)
    assert ratio == pytest.approx(0.25)


def test_integration_edges_use_each_rows_own_interval():
    """A long edge integration widens the bound; one median interval would clip it (#327)."""
    time = np.array([10.0, 20.0, 30.0, np.nan])
    interval = np.array([8.0, 2.0, 2.0, np.nan])  # a long first integration, then a NaN fill row
    assert integration_edges(time, interval) == (6.0, 31.0)
    # no finite interval: fall back to the centroids' extent
    assert integration_edges(time[:3], np.full(3, np.nan)) == (10.0, 30.0)


def _tilted_beam(l_deg, m_deg):
    """Linear in l and m, so bilinear interpolation is exact and any mirror is a large error."""
    return 1.0 + 30.0 * l_deg + 10.0 * m_deg


@pytest.mark.parametrize("nx, ny", [(64, 64), (64, 48)])
def test_single_field_beam_orientation_matches_pixel_lm(nx, ny):
    """The single-field BEAM is East at low x, like the wgridder image and degrid (#355).

    It must agree with the sky (l, m) of each pixel under pfb's wgridder conventions
    (`pixel_lm`, which degrid evaluates its beam on). hci places its beam with the
    same function (#402).
    """
    cell_rad = 1e-5
    l_beam = np.linspace(-0.05, 0.05, 1025)
    m_beam = np.linspace(-0.04, 0.04, 801)
    mm, ll = np.meshgrid(m_beam, l_beam, indexing="ij")
    beam_small = _tilted_beam(ll, mm)[None]
    radec = np.deg2rad([45.0, -30.0])

    beam = beam_on_image_grid(beam_small, l_beam, m_beam, radec, radec, cell_rad, nx, ny)

    flip_u, flip_v, _, x0, y0 = wgridder_conventions(0.0, 0.0)
    geom = {"nx": nx, "ny": ny, "cell_rad": cell_rad, "x0": x0, "y0": y0, "flip_u": flip_u, "flip_v": flip_v}
    l_px, m_px = pixel_lm(geom)
    expected = _tilted_beam(np.rad2deg(l_px)[None, :], np.rad2deg(m_px)[:, None])
    assert beam[0, ny // 2, 4] > 1.0  # x = 4 is East of centre
    assert_allclose(beam[0], expected, rtol=0, atol=1e-9)


def _tracks(nant=6, ntime=24, nchan=8, ncorr=2, seed=0):
    """Rotating baselines from 5 m to 5 km, so BDA averages the short ones in time."""
    rng = np.random.default_rng(seed)
    a1, a2 = np.triu_indices(nant, 1)
    nbl = a1.size
    time = np.repeat(np.arange(ntime) * 8.0, nbl)
    length = np.geomspace(5.0, 5000.0, nbl)
    phase = np.repeat(np.arange(ntime) * 8.0 * 7.27e-5, nbl) + np.tile(rng.uniform(0, 2 * np.pi, nbl), ntime)
    lrow = np.tile(length, ntime)
    uvw = np.stack([lrow * np.cos(phase), lrow * np.sin(phase), 0.1 * lrow], axis=-1)
    flag = np.tile(rng.random((time.size, nchan, 1)) < 0.25, (1, 1, ncorr))
    # baseline 0 flagged throughout: every output bin it feeds is fully flagged
    flag[np.tile(np.arange(nbl) == 0, ntime)] = True
    freq = np.linspace(0.9e9, 1.6e9, nchan)
    return dict(
        time=time,
        interval=np.full(time.size, 8.0),
        ant1=np.tile(a1, ntime).astype(np.int32),
        ant2=np.tile(a2, ntime).astype(np.int32),
        uvw=uvw,
        freq=freq,
        chan_width=np.full(nchan, freq[1] - freq[0]),
        flag=flag,
    )


def test_averager_counts_conserve_the_raw_samples_through_both_averagers():
    """Channel averaging then BDA, chaining africanus' counts as pass 1 does (#432, ratt-ru/codex-africanus#367).

    Every unflagged raw sample is counted exactly once, a fully flagged output
    bin holds none once masked, and BDA combines already-averaged channels in time.
    """
    t = _tracks()
    flag, nrow = t["flag"], t["flag"].shape[0]
    rows = (t["time"], t["interval"], t["ant1"], t["ant2"])
    data = np.ones(flag.shape, np.complex128)

    kw = dict(uvw=t["uvw"], chan_freq=t["freq"], chan_width=t["chan_width"], time_bin_secs=1e-15, chan_bin_size=4)
    res = time_and_channel(*rows, flag=flag, weight_spectrum=np.ones(flag.shape), visibilities=data, **kw)
    assert res.counts.shape == res.flag.shape

    kw = dict(uvw=res.uvw, chan_freq=res.chan_freq, chan_width=res.chan_width, decorrelation=0.98, max_fov=3.0)
    kw["min_nchan"] = res.chan_freq.size
    out = bda(
        *rows,
        flag=res.flag,
        weight_spectrum=res.weight_spectrum,
        visibilities=res.visibilities,
        counts=res.counts,
        **kw,
    )
    out_flag = out.flag.reshape(-1, res.chan_freq.size, flag.shape[-1])
    counts = out.counts.reshape(out_flag.shape)
    assert out.offsets.size - 1 < nrow, "BDA averaged nothing in time; the chaining is untested"
    # the flags are shared by every correlation, so the counts are too
    assert (counts == counts[..., :1]).all()

    # stokes_vis' own masking of the result
    mask = ~out_flag.any(axis=-1)
    nsamp = np.where(mask, counts[..., 0], 0).astype(np.int64)
    assert nsamp.sum() == (~flag[..., 0]).sum()
    assert nsamp.max() > 4, "no output bin combined averaged channels in time"
    assert (~mask).any() and (nsamp[~mask] == 0).all()
    # an unflagged output visibility always stands for at least one raw sample
    assert (nsamp[mask] >= 1).all()
