"""HciWorkerImpl: the prefetched read is the one that gets imaged."""

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_array_equal

from pfb_imaging.core.hci import plan_images
from pfb_imaging.hci import actors as hci_actors
from pfb_imaging.hci.actors import HciWorkerImpl
from pfb_imaging.hci.stokes2im import HciConfig, image_item, read_item
from pfb_imaging.utils.msv4 import get_engine


def _cfg():
    return HciConfig(
        dc1="VISIBILITY", dc2=None, operator=None, model_column=None, weight_column="WEIGHT",
        sigma_column=None, flag_column="FLAG", product="I", precision="double", nx=64, ny=64,
        cell_rad=np.deg2rad(5e-3), psf_relative_size=None, phase_dir=None, target=None, robustness=None,
        min_padding=2.0, filter_counts_level=10.0, npix_super=0, channels_per_bin=-1, epsilon=1e-7,
        do_wgridding=True, double_accum=True, natural_grad=False, eta=1e-5, cg_tol=1e-3, cg_maxit=150,
        psf_out=False, wgt_mode="l2", inject_transients=None, nthreads=1,
    )  # fmt: skip


@pytest.fixture
def items(ms_name):
    dt = xr.open_datatree(ms_name, **get_engine(ms_name))
    return plan_images([dt], integrations_per_image=1, channels_per_image=-1, images_per_chunk=4).items, dt


@pytest.mark.slow  # two worker inits and three images: ~5 s (D45)
def test_prefetched_item_matches_a_synchronous_read(ms_name, sky_truth, items, monkeypatch):
    its, dt = items
    calls = []
    real = hci_actors.read_item

    def counting(node, region, *args, **kwargs):
        calls.append(region["time"])
        return real(node, region, *args, **kwargs)

    monkeypatch.setattr(hci_actors, "read_item", counting)
    w = HciWorkerImpl([ms_name], _cfg(), 128, 128)
    r0, mem0 = w.image(its[0], its[1])
    r1, _ = w.image(its[1], None)
    assert calls == [its[0].time, its[1].time]  # item 1 read once, by the prefetch
    assert {"pid", "rss_gb", "peak_gb"} <= set(mem0)
    assert (r1["time_index"], r1["band_index"]) == (its[1].time_index, its[1].band_index)
    ref = image_item(read_item(dt[its[1].node_path], its[1].region, _cfg()), _cfg(), None, 128, 128)
    assert np.abs(ref["cube"]).max() > 0  # else a wrong-region prefetch would compare 0 == 0
    assert_array_equal(r1["cube"], ref["cube"])
    w.close()


def test_errors_keep_their_type_and_name_the_item(ms_name, items):
    its, _ = items
    w = HciWorkerImpl([ms_name], _cfg(), 128, 128, gain_specs=["/no/such/gains.qc::NET"])
    with pytest.raises(FileNotFoundError) as excinfo:
        w.image(its[0], None)
    assert any("while imaging" in n for n in getattr(excinfo.value, "__notes__", []))
    w.close()


def test_mismatched_prefetch_is_a_driver_bug(ms_name, items):
    its, _ = items
    w = HciWorkerImpl([ms_name], _cfg(), 128, 128)
    w.image(its[0], its[1])
    with pytest.raises(RuntimeError, match="prefetch"):
        w.image(its[2], its[3])
    # without a next item too: the stale prefetch must not be silently kept
    with pytest.raises(RuntimeError, match="prefetch"):
        w.image(its[2], None)
    w.close()


def test_driver_and_worker_reopen_a_rewritten_gain_term(ms_name, sky_truth, items, tmp_path, monkeypatch):
    from unittest.mock import Mock

    from pfb_imaging.core import hci
    from pfb_imaging.utils import gains
    from pfb_imaging.utils.coordinates import to_mjd_time
    from tests.test_hci import COMMON, _gain_term

    work, tree = items
    node = tree[work[0].node_path]
    term = tmp_path / "NET"
    times = to_mjd_time(node.time.values[:1])
    images = []
    revisions = []

    # Exercise the driver's actual actor arguments in the same process across both calls.
    def one_item(ms, cfg, *args, **kwargs):
        assert cfg.sigma_column == "SIGMA_SPECTRUM"
        worker = HciWorkerImpl(ms, cfg, *args, **kwargs)
        try:
            images.append(worker.image(work[0], None)[0]["cube"])
            revisions.append(kwargs["gain_revisions"][0])
        finally:
            worker.close()
        raise RuntimeError("worker finished")

    def actor_factory(**options):
        return lambda cls: Mock(remote=one_item) if cls is HciWorkerImpl else Mock()

    fingerprint = Mock(wraps=gains.gain_revision)
    monkeypatch.setattr(gains, "gain_revision", fingerprint)
    preflight = Mock(wraps=hci.node_gain_grid)
    monkeypatch.setattr(hci, "node_gain_grid", preflight)
    monkeypatch.setattr(hci, "init_ray", lambda *args, **kw: None)
    monkeypatch.setattr(hci.ray, "remote", actor_factory)
    monkeypatch.setattr(hci.ray, "kill", lambda *args: None)
    for version, amplitude in enumerate((1.0, 2.0)):
        if version:
            # An old cached group's lazy arrays still reference NET_0.
            (term / "NET_0").rename(tmp_path / "original")
        _gain_term(term / f"NET_{version}", node, times, amplitude)
        with pytest.raises(RuntimeError, match="worker finished"):
            # Row SIGMA is exposed as SIGMA_SPECTRUM and takes precedence over the named weight.
            hci.hci(
                [ms_name],
                str(tmp_path / "output.zarr"),
                gain_table=[term],
                sigma_column="SIGMA_SPECTRUM",
                weight_column="UNUSED_WEIGHT",
                **COMMON,
            )
        assert preflight.call_args.kwargs["revision"] == revisions[-1]
        assert fingerprint.call_count == version + 1
    assert revisions[0] != revisions[1]
    peak = np.abs(images[0]).max()
    assert peak > 0
    np.testing.assert_allclose(images[1], images[0] / 4, rtol=1e-6, atol=1e-9 * peak)
