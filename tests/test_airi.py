"""AIRI: a shelf of ONNX denoisers as the prox of the PFB backward step."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pfb_imaging.deconv import DeconvSolver, Regulariser, presets
from pfb_imaging.deconv.pfb import PFBSolver
from pfb_imaging.operators.psi import IdentityPsi
from pfb_imaging.opt.forward_backward import ForwardBackward
from pfb_imaging.opt.pcg import PCG
from pfb_imaging.opt.power_method import band_power_method
from pfb_imaging.opt.primal_dual import PrimalDual
from pfb_imaging.prox.airi import AIRI, NOISE_SCALE, read_shelf, select_denoiser

onnx = pytest.importorskip("onnx")
helper = onnx.helper


def _save_net(path, kernel=None, factor=1.0, threshold=None, dims=("h", "w"), dtype=onnx.TensorProto.FLOAT):
    """A (1, 1, h, w) -> (1, 1, h, w) network: a 3x3 zero-padded convolution,
    ``relu(x - threshold)`` or a scaling."""
    x = helper.make_tensor_value_info("x", dtype, [1, 1, *dims])
    y = helper.make_tensor_value_info("y", dtype, [1, 1, *dims])
    if threshold is not None:
        weight = helper.make_tensor("c", dtype, [], [threshold])
        nodes = [helper.make_node("Sub", ["x", "c"], ["z"]), helper.make_node("Relu", ["z"], ["y"])]
        graph = helper.make_graph(nodes, "net", [x], [y], initializer=[weight])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 9
        onnx.save(model, str(path))
        return
    if kernel is None:
        weight = helper.make_tensor("c", dtype, [], [factor])
        node = helper.make_node("Mul", ["x", "c"], ["y"])
    else:
        weight = helper.make_tensor("c", onnx.TensorProto.FLOAT, [1, 1, 3, 3], np.asarray(kernel).ravel().tolist())
        node = helper.make_node("Conv", ["x", "c"], ["y"], pads=[1, 1, 1, 1])
    graph = helper.make_graph([node], "net", [x], [y], initializer=[weight])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(path))


def _shelf(tmp_path, sigmas=(0.001, 0.01, 0.1), **net):
    """A shelf CSV with relative network paths, every network the same."""
    rows = []
    for i, s in enumerate(sigmas):
        _save_net(tmp_path / f"net{i}.onnx", **net)
        rows.append(f"{s},net{i}.onnx")
    shelf = tmp_path / "shelf.csv"
    shelf.write_text("\n".join(rows) + "\n")
    return shelf


def _airi(tmp_path, nband=1, nx=16, ny=12, **kwargs):
    net = {k: kwargs.pop(k) for k in ("kernel", "factor", "threshold", "dims", "dtype") if k in kwargs}
    return AIRI(IdentityPsi(nband, nx, ny), _shelf(tmp_path, **net), **kwargs)


def test_read_shelf_sorts_and_resolves_relative_paths(tmp_path):
    _save_net(tmp_path / "a.onnx")
    _save_net(tmp_path / "b.onnx")
    shelf = tmp_path / "shelf.csv"
    shelf.write_text(f"0.1,a.onnx\n\n0.01,{tmp_path / 'b.onnx'}\n")
    assert read_shelf(shelf) == [(0.01, tmp_path / "b.onnx"), (0.1, tmp_path / "a.onnx")]


@pytest.mark.parametrize(
    "rows, error",
    [
        ("", ValueError),
        ("0.1,missing.onnx\n", FileNotFoundError),
        ("0.0,a.onnx\n", ValueError),
        ("0.1,a.onnx\n0.1,a.onnx\n", ValueError),
        ("0.1\n", ValueError),  # no network
        ("0.1,a.onnx\nbad,a.onnx\n", ValueError),  # a non-number after the first row
    ],
)
def test_read_shelf_refuses_bad_shelves(tmp_path, rows, error):
    _save_net(tmp_path / "a.onnx")
    shelf = tmp_path / "shelf.csv"
    shelf.write_text(rows)
    with pytest.raises(error):
        read_shelf(shelf)


def test_read_shelf_skips_a_header_and_comments(tmp_path):
    _save_net(tmp_path / "a.onnx")
    shelf = tmp_path / "shelf.csv"
    shelf.write_text("# trained on 512^2 images\nsigma,network\n0.1,a.onnx\n")
    assert read_shelf(shelf) == [(0.1, tmp_path / "a.onnx")]


@pytest.mark.parametrize(
    "net, match",
    [
        (dict(dims=(8, 8)), "fixed input size"),
        (dict(dtype=onnx.TensorProto.DOUBLE), "float32"),
    ],
)
def test_airi_refuses_networks_it_cannot_run_at_construction(tmp_path, net, match):
    with pytest.raises(ValueError, match=match):
        _airi(tmp_path, **net)


def test_a_fixed_size_network_runs_on_matching_tiles(tmp_path):
    reg = _airi(tmp_path, dims=(10, 10), factor=0.5, tile_size=6, tile_margin=2)
    update = np.random.default_rng(0).standard_normal((1, 12, 16))
    reg.calibrate(np.ones_like(update), 1.0, step=1.0)
    image = np.random.default_rng(1).standard_normal((12, 16))
    assert_allclose(reg.denoise(image, 0), 0.5 * image, rtol=1e-6)


def test_read_shelf_refuses_a_missing_csv(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_shelf(tmp_path / "nope.csv")


@pytest.mark.parametrize(
    "sigma, peak, expected",
    [
        (1.0, 1.0, 0.1),  # inverse dynamic range 1 is above every entry: the largest
        (0.05, 1.0, 0.01),  # the largest entry at or below 0.05
        (0.01, 1.0, 0.01),  # equality counts
        (1e-5, 1.0, 0.001),  # beyond the shelf: the smallest
        (0.5, 10.0, 0.01),
        (0.5, 0.0, 0.1),  # no peak: the weakest-scaling entry
    ],
)
def test_select_denoiser(sigma, peak, expected):
    assert select_denoiser([0.001, 0.01, 0.1], sigma, peak) == expected


def test_airi_satisfies_the_regulariser_protocol(tmp_path):
    reg = _airi(tmp_path)
    assert isinstance(reg, Regulariser)
    assert reg.nu == 1.0


def test_prox_before_calibrate_raises(tmp_path):
    reg = _airi(tmp_path)
    v = np.ones((1, 1, 12, 16))
    with pytest.raises(RuntimeError, match="calibrate"):
        reg.prox(v, np.empty_like(v), 1.0)


def test_calibrate_sets_each_bands_noise_level_from_its_hessian_norm(tmp_path):
    """sigma_b = rmsfactor * NOISE_SCALE * sqrt(step / (2 * hessnorm_b * wsum)), per band."""
    nband, ny, nx = 2, 64, 64
    xtilde = np.zeros((nband, ny, nx))
    xtilde[:, 10, 10] = 1.0
    hessnorm = np.array([3.0e3, 30.0])
    reg = _airi(tmp_path, nband=nband, nx=nx, ny=ny, rmsfactor=1.5, wsum=2.0)
    reg.calibrate(xtilde, hessnorm, step=2.0)
    sigma = 1.5 * NOISE_SCALE * np.sqrt(2.0 / (2.0 * hessnorm * 2.0))
    assert_allclose(reg.scale * reg.shelf_sigma, sigma)
    # inverse dynamic ranges ~4.8e-3 and ~4.8e-2 against a unit peak
    assert_allclose(reg.shelf_sigma, [0.001, 0.01])


def test_calibrate_is_independent_of_the_update_noise(tmp_path):
    """The noise level comes from the operator, not the data: only the peak of xtilde enters."""
    reg = _airi(tmp_path, nband=1)
    rng = np.random.default_rng(7)
    scales = []
    for rms in (1e-3, 1e-1):
        xtilde = rng.standard_normal((1, 12, 16)) * rms
        xtilde[0, 3, 3] = 1.0
        reg.calibrate(xtilde, 50.0, step=1.0)
        scales.append(reg.scale * reg.shelf_sigma)
    assert_allclose(scales[0], scales[1])


@pytest.mark.parametrize("hessnorm, step", [(0.0, 1.0), (np.inf, 1.0), (1.0, 0.0), (1.0, -1.0)])
def test_calibrate_refuses_bad_norms_and_steps(tmp_path, hessnorm, step):
    reg = _airi(tmp_path)
    with pytest.raises(ValueError, match="positive"):
        reg.calibrate(np.ones((1, 12, 16)), hessnorm, step=step)


@pytest.mark.parametrize("sigma", [1.0, 2.0])
def test_prox_scales_around_the_network(tmp_path, sigma):
    """A linear network is unchanged by the scale; prox ignores lam and divides by sigma."""
    reg = _airi(tmp_path, nband=2, factor=0.5)
    rng = np.random.default_rng(1)
    reg.calibrate(np.ones((2, 12, 16)), np.array([1e2, 1e6]), step=2.0)
    assert reg.scale[0] != reg.scale[1]
    v = rng.standard_normal((2, 1, 12, 16))
    out = np.empty_like(v)
    reg.prox(v, out, lam=123.0, sigma=sigma)
    assert_allclose(out, 0.5 * v / sigma, rtol=1e-6)


def test_prox_scales_the_image_down_before_the_network(tmp_path):
    """relu(x - t) is not scale-invariant: s * D(v / s) = relu(v - s * t) pins the direction of the scaling."""
    t = 0.3
    reg = _airi(tmp_path, nband=2, threshold=t)
    rng = np.random.default_rng(8)
    reg.calibrate(np.ones((2, 12, 16)), np.array([1e2, 1e6]), step=1.0)
    assert reg.scale[0] != reg.scale[1]
    v = rng.standard_normal((2, 1, 12, 16))
    out = np.empty_like(v)
    reg.prox(v, out, lam=1.0)
    expected = np.maximum(v - reg.scale[:, None, None, None] * t, 0.0)
    assert_allclose(out, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("tile_size, margin", [(5, 1), (7, 2), (64, 1)])
def test_tiled_denoising_matches_whole_image_denoising(tmp_path, tile_size, margin):
    """A 3x3 network needs a one-pixel margin to make tiling exact."""
    kernel = np.random.default_rng(2).standard_normal((3, 3))
    shelf = _shelf(tmp_path, kernel=kernel)
    whole = AIRI(IdentityPsi(1, 17, 13), shelf)
    tiled = AIRI(IdentityPsi(1, 17, 13), shelf, tile_size=tile_size, tile_margin=margin)
    update = np.random.default_rng(3).standard_normal((1, 13, 17))
    image = np.random.default_rng(4).standard_normal((13, 17))
    for reg in (whole, tiled):
        reg.calibrate(np.ones_like(update), 1.0, step=2.0)
    assert_allclose(tiled.denoise(image, 0), whole.denoise(image, 0), rtol=1e-5, atol=1e-6)


def test_airi_rejects_bad_options(tmp_path):
    with pytest.raises(ValueError, match="tile_size"):
        _airi(tmp_path, tile_size=0)
    with pytest.raises(ValueError, match="device"):
        _airi(tmp_path, device="tpu")
    with pytest.raises(ValueError, match="wsum"):
        _airi(tmp_path, wsum=0.0)


@pytest.mark.parametrize("refuse_options", [False, True])
def test_cuda_sessions_ask_for_nhwc_and_fall_back_to_the_defaults(tmp_path, monkeypatch, refuse_options):
    """CUDA sessions get CUDA_OPTIONS; a build that refuses them is retried once with the defaults."""
    from pfb_imaging.prox import airi

    real_session = airi.ort.InferenceSession
    calls = []

    def session(path, sess_options=None, providers=None):
        calls.append(providers)
        if refuse_options and isinstance(providers[0], tuple):
            raise RuntimeError("unknown provider option")
        return real_session(path, sess_options=sess_options, providers=["CPUExecutionProvider"])

    monkeypatch.setattr(airi.ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(airi.ort, "preload_dlls", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(airi.ort, "InferenceSession", session)
    reg = _airi(tmp_path, device="cuda")
    assert calls[0][0] == ("CUDAExecutionProvider", airi.CUDA_OPTIONS)
    if refuse_options:
        # one refusal, then every network loads with the defaults
        assert calls[1:] == [["CUDAExecutionProvider", "CPUExecutionProvider"]] * 3
    else:
        assert len(calls) == 3
    assert len(reg._sessions) == 3


class _ScaledIdentity:
    """Hessian d_b * I in band b, so band b's norm is exactly d_b."""

    def __init__(self, d, couples_bands=False):
        self.d = np.asarray(d, dtype=float)
        self.couples_bands = couples_bands

    def dot(self, x):
        return (self.d * x.T).T if self.d.ndim else self.d * x

    def hdot(self, x):
        return self.dot(x)


def test_backward_step_uses_the_denoiser_as_its_prox(tmp_path, monkeypatch):
    """With H = d*I, gamma = 1 and step 2/d, FB with D(z) = z/2 iterates
    x <- (2*xtilde - x)/2, whose fixed point is 2*xtilde/3. calibrate sees
    each band's step in units of 1/L_b, which is 2 for the default ForwardBackward
    whatever d is, and the per-band power method replaces the given hessnorm."""
    d = 3.0
    rng = np.random.default_rng(5)
    b = rng.standard_normal((2, 12, 16))
    reg = _airi(tmp_path, nband=2, factor=0.5)
    steps = []
    calibrate = reg.calibrate
    monkeypatch.setattr(reg, "calibrate", lambda xt, h, step: (steps.append(step), calibrate(xt, h, step)))
    solver = PFBSolver(
        _ScaledIdentity(d),
        PCG(tol=1e-12, maxit=50, minit=1, verbosity=0),
        ForwardBackward(tol=1e-12, maxit=200, verbosity=0, acceleration=False),
        reg,
        model=np.zeros_like(b),
        update=np.zeros_like(b),
        gamma=1.0,
        hessnorm=100.0,
        l1_reweight_from=-1,
    )
    assert isinstance(solver, DeconvSolver)
    assert solver.hess_norm == pytest.approx(1.05 * d)  # inflated for the driver's cache
    solver.first(b)
    update = solver.forward(b)
    model = solver.backward(lam=1.0)
    assert len(steps) == 1
    assert_allclose(steps[0], [2.0, 2.0])
    assert_allclose(model, 2.0 * update / 3.0, rtol=1e-6)  # float32 network


def test_each_band_steps_by_its_own_hessian_norm(tmp_path, monkeypatch):
    """Bands with Hessians 4*I and 1*I and steps 1/L_b: one FB iteration lands
    every band on xtilde, so the solve is D(xtilde) = xtilde/2 in both bands,
    and each band is calibrated at step one. A shared step 1/4 would leave
    band 1 at a different fixed point."""
    rng = np.random.default_rng(9)
    b = rng.standard_normal((2, 12, 16))
    reg = _airi(tmp_path, nband=2, factor=0.5)
    steps = []
    calibrate = reg.calibrate
    norms = []
    monkeypatch.setattr(
        reg, "calibrate", lambda xt, h, step: (norms.append(h), steps.append(step), calibrate(xt, h, step))
    )
    solver = PFBSolver(
        _ScaledIdentity([4.0, 1.0]),
        PCG(tol=1e-12, maxit=50, minit=1, verbosity=0),
        ForwardBackward(tol=1e-12, maxit=200, verbosity=0, step_factor=1.0, acceleration=False),
        reg,
        model=np.zeros_like(b),
        update=np.zeros_like(b),
        gamma=1.0,
        l1_reweight_from=-1,
    )
    assert_allclose(solver._band_norms, [4.0, 1.0], rtol=1e-6)
    solver.first(b)
    update = solver.forward(b)
    model = solver.backward(lam=1.0)
    assert_allclose(steps[0], [1.0, 1.0], rtol=1e-6)
    assert_allclose(norms[0], [4.0, 1.0], rtol=1e-6)  # each band calibrated from its own norm
    assert_allclose(model, update / 2.0, rtol=1e-5)


def test_coupled_bands_share_one_hessian_norm(tmp_path):
    """A Hessian whose bands are coupled has no per-band norm: every band gets the global one."""
    b = np.zeros((2, 12, 16))
    solver = PFBSolver(
        _ScaledIdentity([4.0, 1.0], couples_bands=True),
        PCG(verbosity=0),
        ForwardBackward(verbosity=0, step_factor=1.0, acceleration=False),
        _airi(tmp_path, nband=2),
        model=b.copy(),
        update=b.copy(),
        hessnorm=4.0,
    )
    assert_allclose(solver._band_norms, [4.0, 4.0])
    assert np.isscalar(solver.backward_alg.step)


def test_band_power_method_finds_each_bands_norm():
    rng = np.random.default_rng(10)
    eigs = [rng.uniform(0.1, 1.0, 50) for _ in range(3)]
    eigs[1][7] = 5.0
    eigs[2][:] = 0.0  # a zero band keeps a zero norm
    eigs = np.array(eigs).reshape(3, 5, 10)
    beta = band_power_method(lambda x: eigs * x, eigs.shape, tol=1e-10, maxit=2000, verbosity=0)
    assert_allclose(beta, eigs.reshape(3, -1).max(axis=1), rtol=1e-6)


def test_pfb_solver_refuses_airi_without_a_step(tmp_path):
    b = np.zeros((1, 12, 16))
    with pytest.raises(TypeError, match="step"):
        PFBSolver(
            _ScaledIdentity(1.0),
            PCG(verbosity=0),
            PrimalDual(verbosity=0),
            _airi(tmp_path),
            model=b.copy(),
            update=b.copy(),
            hessnorm=1.0,
        )


def _opts(**overrides):
    opts = dict(
        rmsfactor=1.0,
        gamma=1.0,
        positivity=1,
        eta=0.5,
        l1_reweight_from=5,
        hess_norm=1.0,
        opt_backend="primal-dual",
        nthreads=1,
        verbosity=0,
        fb_tol=1e-6,
        fb_maxit=20,
        fb_verbose=0,
        fb_report_freq=100,
        cg_tol=1e-6,
        cg_maxit=20,
        cg_verbose=0,
        cg_report_freq=100,
        pm_tol=1e-3,
        pm_maxit=10,
        pm_verbose=0,
        pm_report_freq=100,
    )
    opts.update(overrides)
    return opts


def _delta_partitions(nband, nx, ny):
    """Delta-function psfhat partitions: the Hessian acts as a multiple of the identity."""
    psfhat = np.ones((1, 2 * ny, nx + 1))
    beam = np.ones((1, ny, nx))
    return [[{"psfhat": psfhat.copy(), "beam": beam.copy(), "wsum": np.array([1.0])}] for _ in range(nband)]


_GEOMETRY = {"nx": 16, "ny": 12, "nx_psf": 32, "ny_psf": 24}


def test_make_airi_runs_a_major_cycle(tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(presets.log, "warning", lambda msg, *a, **k: warnings.append(msg))
    opts = _opts(airi_shelf=str(_shelf(tmp_path, factor=0.5)), robust_rms=True)
    model = np.zeros((1, 12, 16))
    solver = presets.PRESETS["airi"](_delta_partitions(1, 16, 12), _GEOMETRY, model.copy(), model.copy(), opts)
    assert isinstance(solver.reg, AIRI)
    assert isinstance(solver.backward_alg, ForwardBackward)
    assert solver.backward_alg.acceleration is False
    assert solver.backward_alg.step_factor == 1.0
    assert solver.reg.wsum == 1.0  # the delta partitions carry unit weight
    assert any("robust_rms" in w for w in warnings)
    residual = np.random.default_rng(6).standard_normal((1, 12, 16))
    solver.first(residual)
    solver.forward(residual)
    out = solver.backward(1e-3)
    assert np.isfinite(out).all()
    assert (out >= 0).all()  # positivity=1
    solver.last()
    assert solver.reweight_active is True  # nothing to reweight


def test_make_airi_needs_a_shelf():
    model = np.zeros((1, 12, 16))
    with pytest.raises(ValueError, match="airi-shelf"):
        presets.make_airi(_delta_partitions(1, 16, 12), _GEOMETRY, model.copy(), model.copy(), _opts())


@pytest.mark.timeout(120)
def test_deconv_refuses_airi_without_a_shelf(tmp_path):
    """--minor-cycle airi without --airi-shelf fails before the band workers start."""
    from pfb_imaging.core.deconv import deconv as deconv_core
    from tests.test_deconv import _write_synthetic_dt

    output_filename = str(tmp_path / "noshelf")
    _write_synthetic_dt(f"{output_filename}_I.dt", 16, 16, 32, 1, np.random.default_rng(5))
    with pytest.raises(ValueError, match="airi-shelf"):
        deconv_core(
            output_filename,
            product="I",
            minor_cycle="airi",
            nthreads=1,
            fits_mfs=False,
            fits_cubes=False,
            log_directory=str(tmp_path),
        )


@pytest.mark.timeout(120)
@pytest.mark.slow
def test_deconv_driver_runs_airi(tmp_path):
    """Two-band driver run with --minor-cycle airi writes a finite, positive model.

    One major cycle, as in test_deconv_two_band_smoke: the synthetic tree is not a
    consistent forward model, so unregularised cycles diverge on it for any preset.
    """
    import xarray as xr

    from pfb_imaging.core.deconv import deconv as deconv_core
    from tests.test_deconv import _write_synthetic_dt

    output_filename = str(tmp_path / "synth")
    dt_name = f"{output_filename}_I.dt"
    _write_synthetic_dt(dt_name, 32, 32, 64, 1, np.random.default_rng(42))
    shelf = _shelf(tmp_path, kernel=np.full((3, 3), 1.0 / 9.0))

    deconv_core(
        output_filename,
        product="I",
        minor_cycle="airi",
        airi_shelf=str(shelf),
        airi_tile_size=16,
        airi_tile_margin=2,
        niter=1,
        fb_maxit=20,
        cg_maxit=20,
        nthreads=2,
        nworkers=1,
        fits_mfs=False,
        fits_cubes=False,
        verbosity=0,
    )

    dt = xr.open_datatree(dt_name, engine="zarr", chunks=None)
    nodes = sorted(n for n in dt.children if n.startswith("band"))
    assert len(nodes) == 2
    for n in nodes:
        ds = dt[n].ds
        assert ds.attrs["niters"] == 1
        assert np.isfinite(ds.MODEL.values).all()
        assert (ds.MODEL.values >= 0).all()
        assert ds.MODEL.values.any()
