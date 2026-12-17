import numpy as np
import pytest

pmp = pytest.mark.parametrize


def test_beam_grid_cell_bounds_the_placement_error():
    """The cell is sqrt(tol) * lambda_min / D and the axis is centred on a node (#365)."""
    from scipy.constants import c as lightspeed

    from pfb_imaging.utils.beam import beam_grid

    lm = beam_grid(1.7e9, 15.0, 1.2, tol=1e-4)
    cell = np.rad2deg(1e-2 * lightspeed / 1.7e9 / 15.0)
    np.testing.assert_allclose(np.diff(lm), cell, rtol=1e-12)
    np.testing.assert_allclose(lm, -lm[::-1], atol=1e-15)
    assert lm.size % 2 == 1 and lm[lm.size // 2] == 0.0
    # reaches the radius, with at most one extra cell beyond the one it needs
    assert 1.2 + cell <= lm[-1] < 1.2 + 2 * cell


class _CubeOnly:
    """Stands in for a BeamWizard: field_beam_axis reads only the cube's axes."""

    def __init__(self, half_deg):
        import xarray as xr

        ax = np.arange(-half_deg, half_deg, 0.0625)
        self.bds = xr.Dataset(coords={"X": ax, "Y": ax})


def test_field_beam_axis_reaches_the_requested_distance_unless_the_cube_caps_it():
    """The axis depends on the reach, not on the image; the cube's inscribed disk caps it (#354)."""
    from pfb_imaging.core.imager import field_beam_axis

    wizards = {"MM": _CubeOnly(2.0), "MPM": _CubeOnly(2.0)}
    lm, axis, cover = field_beam_axis(wizards, 1.2, 1.7e9)
    assert axis == 1.2 and lm[-1] >= axis
    # the cube's inscribed radius less two cube pixels for its spline edge
    assert cover == pytest.approx(1.9375 - 2 * 0.0625)
    # the cross group's 15 m dish sets the cell, not MM's 13.5 m
    cell = np.rad2deg(1e-2 * 299792458.0 / 1.7e9 / 15.0)
    np.testing.assert_allclose(lm[1] - lm[0], cell)

    # asked for more than the cube covers: capped one diagonal cell inside the limit
    lm, axis, cover = field_beam_axis(wizards, 3.0, 1.7e9)
    np.testing.assert_allclose(axis, cover - np.sqrt(2) * cell)
    assert lm[-1] >= axis


def test_pointing_reach_adds_the_farthest_field_to_the_radius():
    """A mosaic field off the tangent point needs its beam out to R plus its own offset."""
    from pfb_imaging.core.imager import pointing_reach
    from pfb_imaging.utils.coordinates import radec_to_lm

    tangent = np.array([1.0, -0.5])
    near = tangent + np.array([0.0, np.deg2rad(0.2)])
    far = tangent + np.array([np.deg2rad(0.4), np.deg2rad(-0.3)])
    r = np.deg2rad(1.5)
    lf, mf = radec_to_lm(far, tangent)
    np.testing.assert_allclose(pointing_reach([near, far], tangent, r), np.rad2deg(np.hypot(lf, mf) + r), rtol=1e-12)
    np.testing.assert_allclose(pointing_reach([tangent], tangent, r), 1.5, rtol=1e-12)


def test_check_image_extent_refuses_an_image_past_the_max_field_of_view():
    """The image's farthest corner from the tangent point, --target offsets included, is bounded by R."""
    from pfb_imaging.core.imager import check_image_extent

    cell = np.deg2rad(1.0 / 3600)
    nx = ny = 2048  # 0.40 deg half-diagonal
    half_diag = np.rad2deg(0.5 * np.hypot(nx, ny) * cell)
    r = np.deg2rad(1.0)
    np.testing.assert_allclose(check_image_extent(nx, ny, cell, {(0.0, 0.0)}, r), half_diag)
    # an exactly-fitting image is accepted
    check_image_extent(nx, ny, cell, {(0.0, 0.0)}, np.deg2rad(half_diag))
    with pytest.raises(ValueError, match="beyond --max-field-of-view 1.000 deg"):
        check_image_extent(nx, ny, cell, {(0.0, 0.0), (np.deg2rad(0.7), 0.0)}, r)


def test_check_beam_reach_measures_from_each_pointing_and_refuses_past_the_axis():
    """The image corner farthest from any pointing, --target offsets included, must lie on the axis."""
    from pfb_imaging.core.imager import check_beam_reach, field_beam_axis
    from pfb_imaging.utils.coordinates import radec_to_lm

    cell = np.deg2rad(1.0 / 3600)
    nx = ny = 1024
    half_diag = np.rad2deg(0.5 * np.hypot(nx, ny) * cell)
    tangent = np.array([1.0, -0.5])
    far = tangent + np.array([np.deg2rad(0.4), np.deg2rad(-0.3)])
    lf, mf = radec_to_lm(far, tangent)
    dist = np.rad2deg(np.hypot(lf, mf))

    # an image offset towards the field needs only its half-diagonal, away from it twice the offset more
    toward, away = (float(lf), float(mf)), (-float(lf), -float(mf))
    check_beam_reach([far], tangent, {toward}, nx, ny, cell, half_diag * (1 + 1e-9), np.inf)
    check_beam_reach([far], tangent, {away}, nx, ny, cell, (2 * dist + half_diag) * (1 + 1e-9), np.inf)
    with pytest.raises(
        ValueError, match="beyond the .* deg the beam can be placed out to: the beam cube covers 9.00 deg"
    ):
        check_beam_reach([far], tangent, {away}, nx, ny, cell, 2 * dist + half_diag - 1e-6, 9.0)

    # inside the cube's inscribed disk but within two cube pixels of its edge: refused
    wizards = {"MM": _CubeOnly(2.0), "MPM": _CubeOnly(2.0)}
    _, axis, cover = field_beam_axis(wizards, 3.0, 1.7e9)
    n_edge = int(2 * 1.85 / np.rad2deg(cell) / np.sqrt(2))
    with pytest.raises(ValueError, match="two-pixel margin"):
        check_beam_reach([tangent], tangent, {(0.0, 0.0)}, n_edge, n_edge, cell, axis, cover)


@pytest.mark.parametrize(
    ("freqs", "spw", "want"),
    [
        ([1712, 856], "", "L"),
        ([544, 1050], "", "U"),
        ([1750, 2625], "", "S0"),
        ([2625, 3500], "", "S4"),
        ([950, 1000], "UHF", "U"),
        ([950, 1000], "L", "L"),
        ([950, 1000], "", "cannot identify"),
        ([1600, 2700], "", "cannot identify"),
        ([1400], "U", "names U, whose band"),
        ([2500], "", "cannot identify"),
        ([2900], "", "cannot identify"),
        ([2500], "S0", "S0"),
        ([2900], "S4", "S4"),
        # S1-S3 have beams since landmanbester/meerkat-beams#75
        ([2000, 2800], "", "S1"),
        ([2900], "S3-band", "S3"),
        ([2500], "spw0", "cannot identify"),
        ([np.nan], "L", "finite"),
    ],
)
def test_detect_beam_band_from_full_spw(freqs, spw, want):
    import xarray as xr

    from pfb_imaging.utils.beam import detect_beam_band

    node = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(
                coords={"frequency": ("frequency", np.asarray(freqs) * 1e6, {"spectral_window_name": spw})}
            ),
            "antenna_xds": xr.Dataset(attrs={"overall_telescope_name": "MeerKAT+"}),
        }
    )
    if want not in ("U", "L", "S0", "S1", "S3", "S4"):
        with pytest.raises(ValueError, match=want) as err:
            detect_beam_band(node)
        assert node.path in str(err.value)
    else:
        assert detect_beam_band(node) == want


def test_detect_beam_band_refuses_other_telescopes():
    import xarray as xr

    from pfb_imaging.utils.beam import detect_beam_band

    node = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(coords={"frequency": ("frequency", [1.4e9])}),
            "antenna_xds": xr.Dataset(attrs={"overall_telescope_name": "VLA"}),
        }
    )
    with pytest.raises(ValueError, match="needs a MeerKAT telescope"):
        detect_beam_band(node)


@pytest.mark.parametrize(
    ("offset", "spw", "want"),
    [
        (-50e3, "", "L"),  # a Doppler regrid moves the low edge below 856 MHz
        (-50e3, "L", "L"),
        (-104.5e3, "", "L"),  # channel 0 centred half a channel below the edge
        (-300e3, "", "cannot identify"),  # more than one channel width out
    ],
)
def test_detect_beam_band_allows_one_channel_width_past_the_edge(offset, spw, want):
    import xarray as xr

    from pfb_imaging.utils.beam import detect_beam_band

    width = 856e6 / 4096
    freqs = 856e6 + offset + width * np.arange(4096)
    attrs = {"spectral_window_name": spw, "channel_width": {"data": width, "attrs": {"units": "Hz"}}}
    node = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(coords={"frequency": ("frequency", freqs, attrs)}),
            "antenna_xds": xr.Dataset(attrs={"overall_telescope_name": "MeerKAT"}),
        }
    )
    if want == "L":
        assert detect_beam_band(node) == want
    else:
        with pytest.raises(ValueError, match=want):
            detect_beam_band(node)


@pytest.mark.parametrize(
    ("lo_width", "hi_width", "want"),
    [(60e3, 160e3, "L"), (40e3, 160e3, None), (60e3, 100e3, None)],
)
def test_detect_beam_band_uses_each_physical_edge_width(lo_width, hi_width, want):
    import xarray as xr

    from pfb_imaging.utils.beam import detect_beam_band

    # The lower edge is 50 kHz below L; the upper edge is 150 kHz above L.
    # A wide interior channel cannot supply tolerance to either edge.
    ds = xr.Dataset(
        {"CHANNEL_WIDTH": ("frequency", [-hi_width, -4e6, -lo_width])},
        coords={"frequency": [1712.15e6, 1300e6, 855.95e6]},
    )
    tree = xr.DataTree.from_dict({"/": ds, "antenna_xds": xr.Dataset(attrs={"overall_telescope_name": "MeerKAT"})})
    if want is None:
        with pytest.raises(ValueError, match="cannot identify"):
            detect_beam_band(tree)
    else:
        assert detect_beam_band(tree) == want


def test_conflicting_band_labels_are_refused():
    import xarray as xr

    from pfb_imaging.utils.beam import detect_beam_band

    attrs = {"spectral_window_name": "UHF", "frequency_group_name": "L"}
    tree = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(coords={"frequency": ("frequency", [1e9], attrs)}),
            "antenna_xds": xr.Dataset(attrs={"overall_telescope_name": "MeerKAT"}),
        }
    )
    with pytest.raises(ValueError, match="conflicting receiver labels"):
        detect_beam_band(tree)


@pytest.fixture
def mixed_beam_ms(multi_spw_ms, pctable):
    # Real MSv2 metadata feeds the xarray-ms adapter: an L and a descending S0 SPW.
    with pctable(f"{multi_spw_ms}::OBSERVATION", readonly=False, ack=False) as obs:
        obs.putcell("TELESCOPE_NAME", 0, "MeerKAT")
    with pctable(f"{multi_spw_ms}::SPECTRAL_WINDOW", readonly=False, ack=False) as spw:
        freq = np.arange(2500, 1799, -100) * 1e6
        spw.putcell("CHAN_FREQ", 1, freq)
        spw.putcell("REF_FREQUENCY", 1, freq[0])
    return multi_spw_ms


def test_hci_mixed_spw_plans_and_workers_route_the_selected_channels(mixed_beam_ms, monkeypatch):
    from types import SimpleNamespace

    from pfb_imaging.core.hci import plan_ms
    from pfb_imaging.hci import actors as hci_actors
    from pfb_imaging.hci.actors import HciWorkerImpl
    from tests.test_hci_worker import _cfg

    p = plan_ms(
        [mixed_beam_ms],
        auto_beam=True,
        uvw_probe=("katpoint", np.array([0.5, -0.4])),
        quack=1,
        freq_min=1.2e9,
        freq_max=2.2e9,
        integrations_per_image=-1,
        channels_per_image=2,
        images_per_chunk=2,
    )
    expected = {"L": np.arange(1200, 1701, 100) * 1e6, "S0": np.arange(2200, 1799, -100) * 1e6}
    for node in p.nodes.values():
        np.testing.assert_array_equal(node.freqs, expected[node.beam_band])

    def probe(inp, cfg, beam, nx_psf, ny_psf, clock, uvw_plan):
        assert uvw_plan is p.uvw_plans[0]
        return {"band": beam, "freqs": inp.freq}

    monkeypatch.setattr(hci_actors, "image_item", probe)
    w = HciWorkerImpl(
        [mixed_beam_ms],
        _cfg(),
        128,
        128,
        beam_model={band: SimpleNamespace(instance=band) for band in expected},
        uvw_plans=p.uvw_plans,
    )
    observed = {band: [] for band in expected}
    try:
        for item in p.items:
            out, _ = w.image(item)
            observed[out["band"]].extend(out["freqs"])
    finally:
        w.close()
    for band, freqs in expected.items():
        np.testing.assert_array_equal(np.sort(observed[band]), np.sort(freqs))


def test_auto_beam_uses_full_spw_for_chronological_quacked_views(mixed_beam_ms):
    import xarray as xr

    from pfb_imaging.core.hci import plan_images
    from pfb_imaging.utils.coordinates import to_mjd_time
    from pfb_imaging.utils.msv4 import get_engine

    with xr.open_datatree(mixed_beam_ms, **get_engine(mixed_beam_ms)) as root:
        # The two receiver windows share a scan with an unordered time axis.
        tree = root.isel(time=[4, 0, 7, 3, 2, 5, 1, 6])
        options = dict(auto_beam=True, quack=1, integrations_per_image=2, channels_per_image=-1, images_per_chunk=2)
        plan = plan_images([tree], **options)
        assert {item.beam_band for item in plan.items} == {"L", "S0"}
        for item in plan.items:
            node = tree[item.node_path]
            expected_times = np.sort(node.time.values)[1:-1].reshape(-1, 2)
            np.testing.assert_array_equal(node.time.values[item.time], expected_times[item.time_index])
            assert plan.out_times[item.time_index] == to_mjd_time(expected_times[item.time_index]).mean()
            assert item.beam_band == ("S0" if node.frequency.values[0] > 1.75e9 else "L")

        # This single channel lies in the UHF/L overlap. The original window extends to 1.7 GHz.
        overlap = plan_images([tree], freq_min=0.99e9, freq_max=1.01e9, **options)
        assert {item.beam_band for item in overlap.items} == {"L"}
        np.testing.assert_allclose(overlap.out_freqs, [1e9], rtol=1e-14)


def test_degrid_mixed_spw_preflight_and_replica_route_the_matching_beam(
    mixed_beam_ms, simple_mds, tmp_path, monkeypatch
):
    from unittest.mock import Mock

    from pfb_imaging.core import degrid as degrid_mod

    checked = {}

    class Wizard:
        def __init__(self, band, **kwargs):
            self.band = band

        def check_freqs(self, freq):
            checked[self.band] = np.unique(freq)

    class PredictionReachedError(Exception):
        pass

    routed = []

    def probe(node_ds, *, wizards, **kwargs):
        routed.append((node_ds.frequency.values.copy(), wizards["all"].band))
        raise PredictionReachedError

    def run_replica(**kwargs):
        replica = degrid_mod.Degridder.func_or_class(**kwargs)
        try:
            for ims, path in kwargs["beam_bands"]:
                item = degrid_mod.WorkItem(ims, path, {"frequency": slice(0, 1), "time": slice(0, 1)})
                with pytest.raises(PredictionReachedError):
                    replica._degrid(item)
        finally:
            replica._executor.shutdown()
        raise RuntimeError("replica dispatch checked")

    monkeypatch.setattr(degrid_mod, "BeamWizard", Wizard)
    monkeypatch.setattr(degrid_mod, "ensure_model_columns", Mock())
    monkeypatch.setattr(degrid_mod, "init_ray", Mock())
    monkeypatch.setattr(degrid_mod.Degridder, "options", Mock(return_value=Mock(bind=run_replica)))
    monkeypatch.setattr(degrid_mod, "degrid_region", probe)
    with pytest.raises(RuntimeError, match="replica dispatch checked"):
        degrid_mod.degrid(
            [mixed_beam_ms],
            str(tmp_path / "out"),
            mds=simple_mds[0],
            product="I",
            beam_model="auto",
            integrations_per_chunk=-1,
            channels_per_chunk=3,
            freq_range="1.2e9:2.2e9",
            spectral="linear",
        )
    assert sorted((freq.max(), band) for freq, band in routed) == [(1.7e9, "L"), (2.5e9, "S0")]
    # Three-channel chunks evaluate their beam at each endpoint.
    np.testing.assert_array_equal(checked["L"], np.array([1200, 1400, 1500, 1700]) * 1e6)
    np.testing.assert_array_equal(checked["S0"], np.array([1800, 1900, 2000, 2200]) * 1e6)


def test_imager_mixed_spw_preflight_and_pass_one_route_the_matching_beam(mixed_beam_ms, tmp_path, monkeypatch):
    from unittest.mock import Mock

    from pfb_imaging.core import imager as imager_mod

    checked = {}

    class Wizard(_CubeOnly):
        flip_y = imager_mod.BeamWizard.flip_y

        def __init__(self, band, group=None, **kwargs):
            super().__init__(6)
            self.band = (band, group)

        def check_freqs(self, freq):
            checked[self.band] = np.asarray(freq)

    routed = []

    def probe(*, node_dt, beam_model, baseline_group, **kwargs):
        routed.append((node_dt.frequency.values.copy(), beam_model.instance.band, baseline_group))

    monkeypatch.setattr(imager_mod, "BeamWizard", Wizard)
    monkeypatch.setattr(imager_mod.safe_stokes_vis, "options", Mock(return_value=Mock(remote=probe)))
    monkeypatch.setattr(imager_mod.ray, "wait", Mock(side_effect=RuntimeError("pass one submitted")))
    with pytest.raises(RuntimeError, match="pass one submitted"):
        imager_mod.imager(
            [mixed_beam_ms],
            str(tmp_path / "out"),
            beam_model="auto",
            quack=1,
            freq_range="1.2e9:2.2e9",
            field_of_view=1.0,
            keep_ray_alive=True,
        )
    assert {band for _, (band, _), _ in routed} == {"L", "S0"}
    for freq, (band, group), baseline_group in routed:
        assert band == ("L" if freq.max() < 1.75e9 else "S0")
        assert group is None and baseline_group == "all"
    np.testing.assert_array_equal(checked[("L", None)], np.array([1200, 1700]) * 1e6)
    np.testing.assert_array_equal(checked[("S0", None)], np.array([1800, 2200]) * 1e6)
    assert imager_mod.pass1_inputs(beam_model="AUTO") == imager_mod.pass1_inputs(beam_model="auto")
    assert imager_mod.pass1_inputs(beam_model="L") != imager_mod.pass1_inputs(beam_model="auto")

    # Group products exist only in L. The narrow selection reaches the wizard
    # through the chronologically trimmed node and preserves all three groups.
    checked.clear()
    routed.clear()
    monkeypatch.setattr(imager_mod, "resolve_group_beam_cache", lambda band, groups: None)
    with pytest.raises(RuntimeError, match="pass one submitted"):
        imager_mod.imager(
            [mixed_beam_ms],
            str(tmp_path / "grouped"),
            beam_model="auto",
            baseline_groups=True,
            antenna_groups="vla-0*,vla-[12]*",
            freq_range="0.99e9:1.01e9",
            quack=1,
            field_of_view=1.0,
            keep_ray_alive=True,
        )
    assert {baseline_group for _, _, baseline_group in routed} == {"MM", "MPM", "MPMP"}
    assert all(recipe == ("L", group) for _, recipe, group in routed)
    assert set(checked) == {("L", "MM"), ("L", "MPM"), ("L", "MPMP")}
    for frequencies in checked.values():
        np.testing.assert_allclose(frequencies, [1e9], rtol=1e-14)
