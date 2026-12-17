"""plan_images: one WorkItem per output image, hci's time/band semantics."""

import shutil

import numpy as np
import pytest
import xarray as xr

from pfb_imaging.core.hci import _assemble_plan, _scan_ms, plan_images, plan_ms
from pfb_imaging.utils.coordinates import to_mjd_time
from pfb_imaging.utils.msv4 import get_engine, select_vis_nodes


@pytest.fixture
def dts(ms_name):
    return [xr.open_datatree(ms_name, **get_engine(ms_name))]


def _node(dts):
    return next(n for n in dts[0].subtree if n.attrs.get("type") == "visibility")


def test_one_item_per_integration(dts):
    node = _node(dts)
    ntime, nchan = node.ds.sizes["time"], node.ds.sizes["frequency"]
    plan = plan_images(dts, integrations_per_image=1, channels_per_image=-1, images_per_chunk=4)
    assert len(plan.items) == ntime
    assert plan.out_times.size == ntime and plan.out_freqs.size == 1
    np.testing.assert_allclose(plan.out_times, to_mjd_time(node.ds.time.values))
    assert all(it.frequency == slice(0, nchan) for it in plan.items)
    assert [it.time_index for it in plan.items] == list(range(ntime))
    assert sum(plan.expected.values()) == ntime
    assert plan.expected[(0, 0)] == 4
    assert plan.expected[(0, (ntime - 1) // 4)] == ntime - 4 * ((ntime - 1) // 4)


def test_integrations_and_channels_per_image(dts):
    node = _node(dts)
    ntime, nchan = node.ds.sizes["time"], node.ds.sizes["frequency"]
    plan = plan_images(dts, integrations_per_image=7, channels_per_image=3, images_per_chunk=2)
    nimg_t = -(-ntime // 7)
    nband = -(-nchan // 3)
    assert len(plan.items) == nimg_t * nband
    assert plan.out_freqs.size == nband
    last = max(plan.items, key=lambda it: (it.time_index, it.band_index))
    assert last.time == slice(7 * (nimg_t - 1), ntime)
    assert last.frequency == slice(3 * (nband - 1), nchan)
    # sorted by (block, band, time)
    keys = [(it.block, it.band_index, it.time_index) for it in plan.items]
    assert keys == sorted(keys)


def test_quack_trims_once_before_chunking(dts):
    node = _node(dts)
    times = node.ds.time.values
    opts = dict(integrations_per_image=7, channels_per_image=-1, images_per_chunk=2)
    plan = plan_images(dts, quack=3, **opts)
    regions = [item.time for item in plan.items]
    assert regions == [slice(i, min(i + 7, times.size - 3)) for i in range(3, times.size - 3, 7)]
    np.testing.assert_array_equal(plan.all_times, to_mjd_time(times[3:-3]))
    np.testing.assert_array_equal(plan.out_times, [to_mjd_time(times[r]).mean() for r in regions])
    with pytest.raises(ValueError, match="matched no data"):
        plan_images(dts, quack=(times.size + 1) // 2, **opts)
    with pytest.raises(ValueError, match="--quack"):
        plan_images(dts, quack=-1, **opts)


def test_quack_shared_scan_partitions(dts):
    node = _node(dts)
    # A second SPW covers only the middle of the same scan.
    dts[0]["middle"] = node.isel(time=slice(2, -2))
    middle = dts[0]["middle"]
    middle.ds.frequency.attrs = {**middle.ds.frequency.attrs, "spectral_window_name": "middle-only"}
    q = {s.path: (s.time0, s.ntime) for s in select_vis_nodes(dts[0], quack=1)}
    assert q[node.path] == (1, node.ds.sizes["time"] - 2)
    assert q["/middle"] == (0, node.ds.sizes["time"] - 4)
    (middle_only,) = select_vis_nodes(dts[0], quack=1, spw_names=["middle-only"])
    assert (middle_only.time0, middle_only.ntime) == q["/middle"]


def test_whole_scan_is_one_image(dts, monkeypatch):
    monkeypatch.setattr("pfb_imaging.core.hci.choose_uvw_plan", lambda *args: pytest.fail("same-centre UVW probe"))
    direction = np.asarray(next(iter(select_vis_nodes(dts[0]))).field_radec) + [2 * np.pi, 0]
    plan = plan_images(
        dts, integrations_per_image=-1, channels_per_image=-1, images_per_chunk=128, uvw_probe=("auto", direction)
    )
    assert not plan.uvw_plans
    assert len(plan.items) == 1 and plan.out_times.size == 1


def test_plan_freq_range_offsets_regions_by_chan0(dts):
    node = _node(dts)
    freqs = node.ds.frequency.values
    plan = plan_images(
        dts, integrations_per_image=1, channels_per_image=-1, images_per_chunk=4, freq_min=freqs[2], freq_max=freqs[-2]
    )
    assert all(it.frequency == slice(2, freqs.size - 1) for it in plan.items)
    np.testing.assert_allclose(plan.out_freqs, [freqs[2:-1].mean()])
    np.testing.assert_allclose(plan.channel_width, [freqs[-2] - freqs[2]])


@pytest.mark.parametrize("layout", ["variable", "measure-array", "measure-scalar", "scalar"])
def test_selected_bandwidths_follow_descending_channels(dts, layout):
    node = _node(dts)
    freq = node.frequency.values[::-1]
    widths = -1e5 * np.arange(1, 1 + freq.size)
    attrs = dict(node.frequency.attrs)
    if layout == "variable":
        attrs.pop("channel_width", None)
        node["CHANNEL_WIDTH"] = xr.DataArray(widths, dims="frequency")
    elif layout == "measure-array":
        attrs["channel_width"] = {"data": widths}
    else:
        widths[:] = -2e5
        attrs["channel_width"] = {"data": widths[0]} if layout == "measure-scalar" else widths[0]
    node.ds = node.ds.assign_coords(frequency=("frequency", freq, attrs))
    selection = dict(freq_min=freq[5], freq_max=freq[2])
    (sel,) = select_vis_nodes(dts[0], **selection)
    np.testing.assert_array_equal(sel.chan_widths, widths[2:6])
    assert sel.chan_width == np.abs(widths[2:6]).min()
    plan = plan_images(dts, integrations_per_image=1, channels_per_image=2, images_per_chunk=4, **selection)
    for i, band in enumerate((slice(4, 6), slice(2, 4))):
        assert plan.out_freqs[i] == freq[band].mean()
        assert plan.bandwidth[i] == np.abs(widths[band]).sum()
        assert plan.channel_width[i] == np.ptp(freq[band])


def test_duplicate_output_images_are_refused(dts):
    with pytest.raises(ValueError, match="same output image"):
        plan_images(dts + dts, integrations_per_image=1, channels_per_image=-1, images_per_chunk=4)


def test_bandwidth_is_unknown_when_the_same_band_changes_width(dts):
    second = dts[0].copy()
    node = _node([second])
    node.ds = node.ds.assign_coords(time=node.time + 1e5)
    node.frequency.attrs["channel_width"] = {"data": 2 * node.frequency.attrs["channel_width"]["data"]}
    plan = plan_images([dts[0], second], integrations_per_image=-1, channels_per_image=-1, images_per_chunk=2)
    assert plan.out_times.size == 2 and plan.out_freqs.size == 1
    assert np.isnan(plan.bandwidth.item())


def test_empty_selection_is_refused(dts):
    with pytest.raises(ValueError, match="matched no data"):
        plan_images(dts, integrations_per_image=1, channels_per_image=-1, images_per_chunk=4, scan_names=["nope"])


def test_integrations_per_image_must_be_positive_or_sentinel(dts):
    with pytest.raises(ValueError, match="integrations_per_image"):
        plan_images(dts, integrations_per_image=-3, channels_per_image=-1, images_per_chunk=4)


def test_channels_per_image_must_be_positive_or_sentinel(dts):
    with pytest.raises(ValueError, match="channels_per_image"):
        plan_images(dts, integrations_per_image=1, channels_per_image=-3, images_per_chunk=4)


def test_images_per_chunk_must_be_positive(dts):
    with pytest.raises(ValueError, match="images_per_chunk"):
        plan_images(dts, integrations_per_image=1, channels_per_image=-1, images_per_chunk=0)


def test_plan_wraps_ra_and_keeps_full_spw_for_transients(dts):
    node = _node(dts)
    freqs = node.ds.frequency.values
    plan = plan_images(
        dts, integrations_per_image=1, channels_per_image=-1, images_per_chunk=4, freq_min=freqs[2], freq_max=freqs[-2]
    )
    assert ((plan.field_radecs[:, 0] >= 0) & (plan.field_radecs[:, 0] < 2 * np.pi)).all()
    np.testing.assert_array_equal(plan.all_freqs, np.unique(freqs))


def test_several_bands_regions_frequencies_and_expected(dts):
    node = _node(dts)
    ntime, nchan = node.ds.sizes["time"], node.ds.sizes["frequency"]
    freqs = node.ds.frequency.values
    cpi, ipc = 3, 16
    assert nchan > cpi  # several bands, the last one short
    plan = plan_images(dts, integrations_per_image=1, channels_per_image=cpi, images_per_chunk=ipc)
    bands = [slice(f0, min(f0 + cpi, nchan)) for f0 in range(0, nchan, cpi)]
    assert plan.out_freqs.size == len(bands)
    np.testing.assert_allclose(plan.out_freqs, [freqs[b].mean() for b in bands])
    np.testing.assert_allclose(plan.channel_width, [freqs[b].max() - freqs[b].min() for b in bands])
    # XRadio's channel_width is the band's summed CHAN_WIDTH, not its centre spread
    widths = np.abs(np.broadcast_to(node.ds.frequency.attrs["channel_width"]["data"], freqs.shape))
    np.testing.assert_allclose(plan.bandwidth, [widths[b].sum() for b in bands])
    assert np.all(plan.bandwidth > plan.channel_width)
    for it in plan.items:
        assert it.frequency == bands[it.band_index]
        assert it.time == slice(it.time_index, it.time_index + 1)
        assert it.block == it.time_index // ipc
    nblock = -(-ntime // ipc)
    assert plan.expected == {(b, blk): min(ipc, ntime - blk * ipc) for b in range(len(bands)) for blk in range(nblock)}
    (pn,) = plan.nodes.values()
    np.testing.assert_array_equal(pn.freqs, freqs)  # the union of the node's band regions
    np.testing.assert_array_equal(pn.times_unix, node.ds.time.values)


def _same_plan(a, b):
    assert a.items == b.items
    assert a.expected == b.expected and a.nodes.keys() == b.nodes.keys()
    for k in ("out_times", "out_freqs", "channel_width", "bandwidth", "field_radecs", "all_times", "all_freqs"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    assert (a.max_blength, a.max_freq) == (b.max_blength, b.max_freq)


_KW = dict(integrations_per_image=7, channels_per_image=3)


def test_per_ms_scans_assemble_to_the_tree_plan(ms_name, dts):
    """plan_ms's unit of work (_scan_ms per MS, then _assemble_plan) is plan_images exactly."""
    _same_plan(_assemble_plan([_scan_ms(0, ms_name, dict(_KW))], 2), plan_images(dts, images_per_chunk=2, **_KW))


@pytest.mark.slow  # spawning planning processes costs seconds of imports
def test_plan_ms_in_processes_matches_one_process(ms_name, tmp_path, pctable):
    second = str(tmp_path / "second.ms")
    shutil.copytree(ms_name, second)
    with pctable(second, readonly=False, ack=False) as t:
        t.putcol("TIME", t.getcol("TIME") + 1.0e5)
        t.putcol("TIME_CENTROID", t.getcol("TIME_CENTROID") + 1.0e5)
    ms = [ms_name, second]
    _same_plan(plan_ms(ms, nprocs=2, images_per_chunk=2, **_KW), plan_ms(ms, nprocs=1, images_per_chunk=2, **_KW))


def test_implicit_mosaic_opens_each_ms_once(ms_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two pointings need a barycentre but each planning tree must close before the next opens."""
    events = []
    original_open = xr.open_datatree
    original_close = xr.DataTree.close

    def open_field(name: str, **kwargs) -> xr.DataTree:
        assert not events or events[-1] == "close"
        events.append("open")
        tree = original_open(name, **kwargs)
        node = _node([tree])
        if len(events) > 1:
            node.ds = node.ds.assign_coords(time=node.time + 1e5)
            node["TIME_CENTROID"] = node.TIME_CENTROID + 1e5
            group = node.attrs["data_groups"]["base"]
            field = node[group["field_and_source"].rsplit("/", 1)[-1]]
            field["FIELD_PHASE_CENTER_DIRECTION"] = field.FIELD_PHASE_CENTER_DIRECTION + [0.01, 0.0]
        return tree

    def close(tree: xr.DataTree) -> None:
        events.append("close")
        original_close(tree)

    monkeypatch.setattr(xr, "open_datatree", open_field)
    monkeypatch.setattr(xr.DataTree, "close", close)
    plan = plan_ms([ms_name, ms_name], uvw_probe=("katpoint", None), images_per_chunk=2, **_KW)
    assert events == ["open", "close", "open", "close"]
    assert plan.implicit_centre is not None
    assert set(plan.uvw_plans) == {0, 1}
    assert all(p.sampled and p.engine == "katpoint" for p in plan.uvw_plans.values())


def test_native_single_ms_skips_uvw_samples(ms_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args, **kwargs) -> None:
        pytest.fail("native centre should skip UVW preflight")

    monkeypatch.setattr("pfb_imaging.core.hci.uvw_probe_sample", unexpected)
    monkeypatch.setattr("pfb_imaging.core.hci.choose_uvw_plan", unexpected)
    plan = plan_ms([ms_name], uvw_probe=("auto", None), images_per_chunk=2, **_KW)
    assert plan.implicit_centre is None and not plan.uvw_plans
