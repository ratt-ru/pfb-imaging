"""Unit tests for pure helpers in utils/stokes2vis."""

import numpy as np
import pytest
import xarray as xr
from africanus.averaging import bda, time_and_channel
from numpy.testing import assert_allclose
from pfb_model_spec.utils.degrid import pixel_lm
from scipy.constants import c as lightspeed

from pfb_imaging.operators.gridder import wgridder_conventions
from pfb_imaging.utils.beam import beam_on_image_grid
from pfb_imaging.utils.stokes2vis import _stokes_weighted_variance, integration_edges, real_beam_maps, stokes_vis
from pfb_imaging.utils.weighting import UVSelection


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


@pytest.mark.parametrize("poltype, parallel", [("linear", "IQ"), ("circular", "IV")])
@pytest.mark.parametrize("nhands", [2, 4])
def test_stokes_weighted_variance_selects_the_independent_hand_pair(poltype, parallel, nhands):
    hands = np.array([2.0, 3.0, 5.0, 7.0])
    corr = list(parallel if nhands == 2 else "IQUV")
    weights = hands[[0, 3]] if nhands == 2 else hands
    w = np.arange(1, len(corr) + 1)[None, None, :]
    companion = _stokes_weighted_variance(weights[None, None], w, corr, poltype)
    for i, stokes in enumerate(corr):
        a, b = hands[[0, 3]] if stokes in parallel else hands[[1, 2]]
        assert_allclose(companion[0, 0, i], w[0, 0, i] * (1 / a + 1 / b) / 8)


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf])
def test_invalid_hand_variance_depends_on_whether_the_visibility_contributes(bad):
    hands = np.array([[[bad, 1.0], [bad, 1.0]]])
    companion = _stokes_weighted_variance(hands, np.array([[[0.0], [1.0]]]), ["I"], "linear")
    assert companion[0, 0, 0] == 0
    assert np.isposinf(companion[0, 1, 0])


@pytest.mark.parametrize(
    "chan_average, bda_decorr, mode, select_uv",
    [
        (1, 1.0, "l2", False),
        (2, 1.0, "l2", False),
        (1, 0.98, "l2", False),
        (2, 0.98, "l2", False),
        (2, 0.98, "minvar", False),
        (2, 0.98, "l2", True),
    ],
)
def test_scratch_noise_sigma_follows_visibility_average(tmp_path, chan_average, bda_decorr, mode, select_uv):
    # One short baseline, with all three integrations in one BDA bin.
    # The middle integration contributes no weight. In the last channel a
    # missing hand still gives positive L2 imaging weight and infinite variance.
    hands = np.array(
        [
            [[1, 3], [2, 4], [4, 2], [3, 0]],
            [[0, 0], [0, 0], [0, 0], [0, 0]],
            [[5, 2], [8, 1], [1, 6], [2, 0]],
        ],
        dtype=np.float32,
    )
    xx, yy = hands[..., 0], hands[..., 1]
    # Float32 imaging weights whose squares underflow or overflow. In the
    # first cross-hand output bin the two-stage precision also exceeds float32.
    cross = xx * np.array([2.5e36, 2.5e36, 1e35, 1e35], dtype=np.float32)
    hands = np.stack([xx * 1e-26, 2 * cross, 3 * cross, yy * 1e-26], axis=-1)
    dims = ("time", "baseline", "frequency", "polarization")
    freq = 1e9 + np.arange(4) * 1e5
    node = xr.DataTree(
        xr.Dataset(
            data_vars={
                "DATA": (dims, np.ones((3, 1, 4, 4), dtype=np.complex64)),
                "W": (dims, hands[:, None]),
                "FLAG": (dims, np.zeros((3, 1, 4, 4), dtype=bool)),
                "UVW": (("time", "baseline", "uvw"), np.tile([5.0, 0.0, 0.0], (3, 1, 1))),
            },
            coords={
                "field_name": "field",
                "scan_name": "scan",
                "polarization": ["XX", "XY", "YX", "YY"],
                "time": ("time", np.arange(3) * 8.0, {"integration_time": {"data": 8.0}}),
                "frequency": ("frequency", freq, {"spectral_window_name": "spw", "channel_width": {"data": 1e5}}),
                "baseline_antenna1_name": ("baseline", ["A"]),
                "baseline_antenna2_name": ("baseline", ["B"]),
            },
            attrs={"data_groups": {"base": {"field_and_source": "field_info"}}},
        )
    )
    node["antenna_xds"] = xr.Dataset(
        {"ANTENNA_POSITION": (("antenna_name", "xyz"), np.zeros((2, 3)))}, coords={"antenna_name": ["A", "B"]}
    )
    node["field_info"] = xr.Dataset(
        {"FIELD_PHASE_CENTER_DIRECTION": (("field_name", "radec"), [[0.0, 0.0]])}, coords={"field_name": ["field"]}
    )
    radius = 5 * freq / lightspeed
    uv = UVSelection(radius[:2].mean(), radius[-2:].mean(), 10) if select_uv else UVSelection()
    store = tmp_path / "piece.zarr"
    _, _, name = stokes_vis(
        dc1="DATA",
        node_dt=node,
        scratch_store=store,
        bandid=0,
        timeid=0,
        msid=0,
        weight_column="W",
        precision="single",
        wgt_mode=mode,
        uv_selection=uv,
        product="VUIQ",
        freq_nominal=freq.mean(),
        chan_average=chan_average,
        bda_decorr=bda_decorr,
        max_blength=5,
        max_freq=freq.max(),
        counts_nx=16,
        counts_ny=16,
        counts_cell=1e-5,
    )
    # Sum the independent raw contributions directly over the final output bin.
    # This checks that BDA inherits both the channel sigma and the imaging weight.
    nt = 3 if bda_decorr < 1 else 1
    bins = (3 // nt, nt, 4 // chan_average, chan_average)
    with xr.open_zarr(store, group=f"band0000_time0000/{name}", consolidated=False) as ds:
        assert list(ds.corr.values) == list("IQUV")
        assert ds.NOISE_SIGMA.dims == ds.WEIGHT.dims
        assert ds.NOISE_SIGMA.dtype == ds.WEIGHT.dtype == np.float32
        # Three integrations with four raw channels, or two surviving the cut.
        assert ds.COUNTS_VALUE.values.sum() == 3 * (2 if select_uv else 4)
        for i, stokes in enumerate("IQUV"):
            first, second = (0, 3) if stokes in "IQ" else (1, 2)
            a, b = hands[..., first].astype(float), hands[..., second].astype(float)
            w = a + b if mode == "l2" else 4 * np.minimum(a, b)
            if select_uv:
                w *= -np.expm1(-0.5 * (radius / 10) ** 2)
                w[:, [0, 3]] = 0
            with np.errstate(divide="ignore", invalid="ignore"):
                numerator = np.where(w > 0, w**2 * (1 / a + 1 / b) / 8, 0)
            wsum = w.reshape(bins).sum(axis=(1, 3))
            varsum = numerator.reshape(bins).sum(axis=(1, 3))
            expected = np.sqrt(np.divide(varsum, wsum**2, out=np.full_like(wsum, np.inf), where=wsum > 0))
            if stokes == "U" and chan_average == 2 and nt == 3 and not select_uv:
                assert 1 / expected[0, 0] ** 2 > np.finfo(np.float32).max
            assert_allclose(ds.WEIGHT.values[i], wsum, rtol=2e-7)
            assert_allclose(ds.NOISE_SIGMA.values[i], expected, rtol=2e-7)


def test_explicit_model_column_subtracts_before_imager_stokes_conversion(ms_name, tmp_path):
    from pfb_imaging.utils.msv4 import get_engine, select_vis_nodes

    with xr.open_datatree(ms_name, **get_engine(ms_name)) as dt:
        tree = dt[select_vis_nodes(dt)[0].path].isel(time=slice(0, 1), frequency=slice(0, 2)).copy()
        vis = tree["VISIBILITY"]
        tree["OBS"] = xr.full_like(vis, 5 + 2j)
        tree["MODEL"] = xr.full_like(vis, 3 + 1j)
        tree["FLAG"] = xr.zeros_like(tree["FLAG"])
        store = tmp_path / "residual.scratch"
        _, _, piece = stokes_vis(
            dc1="OBS",
            model_column="MODEL",
            node_dt=tree,
            scratch_store=store,
            bandid=0,
            timeid=0,
            msid=0,
            product="I",
            counts_nx=64,
            counts_ny=64,
            counts_cell=1e-8,
            freq_nominal=1.4e9,
            max_blength=1000,
            max_freq=1.5e9,
        )
    with xr.open_zarr(store, group=f"band0000_time0000/{piece}", consolidated=False, chunks=None) as ds:
        assert ds.MASK.values.all()
        np.testing.assert_allclose(ds.VIS.values, 2 + 1j)


@pytest.mark.parametrize("poltype, corr", [("linear", ["I", "Q"]), ("circular", ["I", "V"])])
def test_two_hand_gain_variance_broadcasts_and_ignores_missing_hands_only_at_zero_weight(poltype, corr):
    from pfb_imaging.utils.stokes2vis import _calibrated_weighted_variance

    # One time/frequency solution, two unequal diagonal gains on each antenna.
    gains = np.array([[[[[1 + 1j, 2]], [[3, 4j]]]]])
    gains = np.broadcast_to(gains, (1, 1, 2, 1, 2))
    hands = np.full((2, 1, 3, 2), [0.25, 0.5])
    imw = np.ones((2, 3, 2))
    hands[1, 0, 1, 0] = 0
    imw[1, 1, 1] = 0
    actual = _calibrated_weighted_variance(hands, imw, gains, np.array([0]), np.array([1]), corr, poltype)
    variance = (1 / (0.25 * 2 * 9) + 1 / (0.5 * 4 * 16)) / 8
    expected = np.full_like(actual, variance)
    expected[1, 1] = [np.inf, 0]
    np.testing.assert_allclose(actual, expected)
