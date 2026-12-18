"""AIRI: a shelf of ONNX denoisers as the prox of the PFB backward step."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pfb_imaging.deconv import DeconvSolver, Regulariser, presets
from pfb_imaging.deconv.pfb import PFBSolver
from pfb_imaging.operators.psi import IdentityPsi
from pfb_imaging.opt.forward_backward import ForwardBackward
from pfb_imaging.opt.pcg import PCG
from pfb_imaging.opt.primal_dual import PrimalDual
from pfb_imaging.prox.airi import AIRI, read_shelf, select_denoiser

onnx = pytest.importorskip("onnx")
helper = onnx.helper


def _save_net(path, kernel=None, factor=1.0):
    """A float32 (1, 1, h, w) -> (1, 1, h, w) network: a 3x3 zero-padded convolution or a scaling."""
    x = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 1, "h", "w"])
    y = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 1, "h", "w"])
    if kernel is None:
        weight = helper.make_tensor("c", onnx.TensorProto.FLOAT, [], [factor])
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
    net = {k: kwargs.pop(k) for k in ("kernel", "factor") if k in kwargs}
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
    ],
)
def test_read_shelf_refuses_bad_shelves(tmp_path, rows, error):
    _save_net(tmp_path / "a.onnx")
    shelf = tmp_path / "shelf.csv"
    shelf.write_text(rows)
    with pytest.raises(error):
        read_shelf(shelf)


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


def test_calibrate_sets_each_bands_noise_level_from_the_update(tmp_path):
    """sigma_b = rmsfactor * gamma * rms(update_b) * sqrt(step), per band."""
    rng = np.random.default_rng(7)
    nband, ny, nx = 2, 64, 64
    rms = np.array([1e-3, 1e-2])
    update = rng.standard_normal((nband, ny, nx)) * rms[:, None, None]
    update[0, :4] = 0.0  # zeros (outside the beam) are not noise samples
    xtilde = np.zeros_like(update)
    xtilde[:, 10, 10] = 1.0
    reg = _airi(tmp_path, nband=nband, nx=nx, ny=ny, rmsfactor=1.5, gamma=0.9)
    reg.calibrate(xtilde, update, step=2.0)
    sigma = reg.scale * reg.shelf_sigma
    assert_allclose(sigma, 1.5 * 0.9 * rms * np.sqrt(2.0), rtol=0.05)
    # inverse dynamic ranges ~1.9e-3 and ~1.9e-2 against a unit peak
    assert_allclose(reg.shelf_sigma, [0.001, 0.01])


def test_calibrate_skips_a_band_with_no_noise(tmp_path):
    reg = _airi(tmp_path, nband=2, factor=0.5)
    update = np.zeros((2, 12, 16))
    update[1] = np.random.default_rng(0).standard_normal((12, 16))
    reg.calibrate(np.ones_like(update), update, step=2.0)
    v = np.ones((2, 1, 12, 16))
    out = np.empty_like(v)
    reg.prox(v, out, lam=123.0)
    assert_allclose(out[0], 1.0)  # skipped band: identity
    assert_allclose(out[1], 0.5)


@pytest.mark.parametrize("sigma", [1.0, 2.0])
def test_prox_scales_around_the_network(tmp_path, sigma):
    """A linear network is unchanged by the scale; prox ignores lam and divides by sigma."""
    reg = _airi(tmp_path, nband=2, factor=0.5)
    rng = np.random.default_rng(1)
    update = rng.standard_normal((2, 12, 16)) * np.array([1e-3, 1e-1])[:, None, None]
    reg.calibrate(np.ones_like(update), update, step=2.0)
    assert reg.scale[0] != reg.scale[1]
    v = rng.standard_normal((2, 1, 12, 16))
    out = np.empty_like(v)
    reg.prox(v, out, lam=123.0, sigma=sigma)
    assert_allclose(out, 0.5 * v / sigma, rtol=1e-6)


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
        reg.calibrate(np.ones_like(update), update, step=2.0)
    assert_allclose(tiled.denoise(image, 0), whole.denoise(image, 0), rtol=1e-5, atol=1e-6)


def test_airi_rejects_bad_options(tmp_path):
    with pytest.raises(ValueError, match="tile_size"):
        _airi(tmp_path, tile_size=0)
    with pytest.raises(ValueError, match="device"):
        _airi(tmp_path, device="tpu")


class _ScaledIdentity:
    """Hessian d * I, so hessnorm is exactly d."""

    def __init__(self, d):
        self.d = d

    def dot(self, x):
        return self.d * x

    def hdot(self, x):
        return self.dot(x)


def test_backward_step_uses_the_denoiser_as_its_prox(tmp_path, monkeypatch):
    """With H = d*I, gamma = 1 and step 2/d, FB with D(z) = z/2 iterates
    x <- (2*xtilde - x)/2, whose fixed point is 2*xtilde/3. calibrate sees the
    step in units of 1/L, which is 2 for ForwardBackward whatever d is."""
    d = 3.0
    rng = np.random.default_rng(5)
    b = rng.standard_normal((2, 12, 16))
    reg = _airi(tmp_path, nband=2, factor=0.5)
    steps = []
    calibrate = reg.calibrate
    monkeypatch.setattr(reg, "calibrate", lambda xt, u, step: (steps.append(step), calibrate(xt, u, step)))
    solver = PFBSolver(
        _ScaledIdentity(d),
        PCG(tol=1e-12, maxit=50, minit=1, verbosity=0),
        ForwardBackward(tol=1e-12, maxit=200, verbosity=0, acceleration=False),
        reg,
        model=np.zeros_like(b),
        update=np.zeros_like(b),
        gamma=1.0,
        hessnorm=d,
        l1_reweight_from=-1,
    )
    assert isinstance(solver, DeconvSolver)
    solver.first(b)
    update = solver.forward(b)
    model = solver.backward(lam=1.0)
    assert steps == [pytest.approx(2.0)]
    assert_allclose(model, 2.0 * update / 3.0, rtol=1e-6)  # float32 network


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
    assert any("primal-dual" in w for w in warnings)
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
