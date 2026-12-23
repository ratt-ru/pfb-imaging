"""PFBSolver: composition of (hess, forward, backward, prox) behind DeconvSolver."""

from itertools import product
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pfb_imaging.deconv import DeconvSolver, presets
from pfb_imaging.deconv.pfb import PFBSolver
from pfb_imaging.deconv.presets import make_sara
from pfb_imaging.operators import LinearOperator
from pfb_imaging.operators.psi import IdentityPsi
from pfb_imaging.opt.forward_backward import ForwardBackward
from pfb_imaging.opt.pcg import PCG
from pfb_imaging.opt.power_method import power_method, power_method_numba
from pfb_imaging.opt.primal_dual import PrimalDual
from pfb_imaging.prox import l21
from pfb_imaging.prox.l1 import L1
from tests.test_regularisers import SlicePsi


class IdOp:
    """Identity Hessian."""

    def dot(self, x):
        return x.copy()

    def hdot(self, x):
        return x.copy()


class DiagOp:
    """Diagonal Hessian with distinct entries (avoids exact 1-step CG convergence)."""

    def __init__(self, d):
        self.d = d

    def dot(self, x):
        return self.d * x

    def hdot(self, x):
        return self.dot(x)


def _solver(
    b: np.ndarray,
    hess: LinearOperator | None = None,
    hessnorm: float | None = 1.0,
    gamma: float = 1.0,
    acceleration: bool = True,
    **kwargs: Any,
) -> PFBSolver:
    nband, ny, nx = b.shape
    reg = L1(IdentityPsi(nband, nx, ny))
    fb = ForwardBackward(tol=1e-10, maxit=5000, verbosity=0, gamma=gamma, acceleration=acceleration)
    return PFBSolver(
        hess if hess is not None else IdOp(),
        PCG(tol=1e-12, maxit=200, minit=1, verbosity=0),
        fb,
        reg,
        model=np.zeros_like(b),
        update=np.zeros_like(b),
        gamma=gamma,
        hessnorm=hessnorm,
        l1_reweight_from=-1,  # reweighting disabled
        **kwargs,
    )


def test_satisfies_deconv_solver_protocol():
    b = np.zeros((1, 4, 4))
    assert isinstance(_solver(b), DeconvSolver)


def test_one_major_cycle_diagonal_hess() -> None:
    """ISTA and FISTA minimise the same PFB objective with the installed gradient.

    For H = diag(d) the backward objective is the sum of
    d_i/(2 gamma) (x_i - xtilde_i)^2 + lam |x_i|, with xtilde = gamma b/d
    from a zero initial model.
    """
    rng = np.random.default_rng(0)
    b = rng.standard_normal((1, 30, 4))
    d = rng.uniform(1.0, 2.0, size=b.shape)
    lam = 0.3

    for gamma, acceleration in product((0.45, 0.95, 1.0), (False, True)):
        solver = _solver(b, hess=DiagOp(d), hessnorm=d.max(), gamma=gamma, acceleration=acceleration)
        solver.first(b)
        update = solver.forward(b)
        assert_allclose(update, b / d, rtol=1e-6, atol=1e-10)

        xtilde = gamma * b / d
        model = solver.backward(lam)
        expected = np.sign(xtilde) * np.maximum(np.abs(xtilde) - gamma * lam / d, 0.0)
        assert_allclose(model, expected, atol=1e-9, err_msg=f"{gamma=}, {acceleration=}")

        solver.last()  # reweighting disabled: must be a no-op
        # nothing to trigger for a plain L1 regulariser: driver must stop at convergence
        assert solver.reweight_active is True


@pytest.mark.parametrize("backend", ["forward-backward", "primal-dual"])
def test_backends_minimise_the_same_two_basis_penalty(backend: str) -> None:
    """FB and PD minimise f + lam * sum_b |Psi_b^T x|_1 for nu = 2 bases.

    With two identical identity bases the penalty is 2 lam |x|_1 and the
    tight-frame average of two soft thresholds is exact, so both backends
    must return soft(xtilde, 2 gamma lam / d). A threshold of step * lam in
    FB would give soft(xtilde, gamma lam / d) instead.
    """
    rng = np.random.default_rng(7)
    b = rng.standard_normal((1, 12, 4))
    d = rng.uniform(1.0, 2.0, size=b.shape)
    lam, gamma = 0.3, 0.45
    nband, ny, nx = b.shape
    reg = L1(SlicePsi(nband, nx, ny, 2, ny, nx), nu=2.0)
    if backend == "forward-backward":
        bwd = ForwardBackward(tol=1e-12, maxit=5000, verbosity=0, gamma=gamma)
    else:
        bwd = PrimalDual(tol=1e-12, maxit=20000, verbosity=0, gamma=gamma)
    solver = PFBSolver(
        DiagOp(d),
        PCG(tol=1e-12, maxit=200, minit=1, verbosity=0),
        bwd,
        reg,
        model=np.zeros_like(b),
        update=np.zeros_like(b),
        gamma=gamma,
        hessnorm=d.max(),
        l1_reweight_from=-1,
    )
    solver.first(b)
    solver.forward(b)
    model = solver.backward(lam)

    xtilde = gamma * b / d
    expected = np.sign(xtilde) * np.maximum(np.abs(xtilde) - 2.0 * gamma * lam / d, 0.0)
    assert np.any(expected != 0) and np.any(expected == 0)  # both regimes are exercised
    assert_allclose(model, expected, atol=1e-8)


@pytest.mark.parametrize("part", ["backward_alg", "prox"])
def test_a_second_gamma_must_match_the_solver(part: str) -> None:
    """The backward step's Lipschitz constant is hessnorm / gamma: one gamma for every part."""
    b = np.zeros((1, 4, 4))
    reg = L1(IdentityPsi(1, 4, 4))
    bwd = ForwardBackward(verbosity=0, gamma=1.0)
    if part == "backward_alg":
        bwd.gamma = 0.45
    else:
        reg.gamma = 0.45  # a regulariser that scales its own threshold by gamma, as AIRI does
    with pytest.raises(ValueError, match=f"{part}.gamma = 0.45 differs from the PFBSolver gamma = 1.0"):
        PFBSolver(IdOp(), PCG(), bwd, reg, model=b.copy(), update=b.copy(), hessnorm=1.0, l1_reweight_from=-1)


def test_power_method_starting_vectors() -> None:
    """Fresh starts are reproducible and explicit starts belong to the caller."""
    b = np.zeros((1, 8, 8))
    solver = _solver(b, hessnorm=None, pm_verbose=0)
    # The identity has norm one, so only the safety factor remains.
    assert solver.hess_norm == pytest.approx(1.05)

    # One iteration on a nonconstant diagonal exposes the choice of starting vector.
    hess = DiagOp(np.linspace(1.0, 2.0, b.size).reshape(b.shape))
    state = np.random.get_state()
    first, second = [_solver(b, hess=hess, hessnorm=None, pm_maxit=1, pm_verbose=0).hess_norm for _ in range(2)]
    assert first == pytest.approx(second, rel=1e-13)
    np.testing.assert_equal(np.random.get_state(), state)

    # The last coordinate is the eigenvector for eigenvalue 2.
    b0 = np.zeros_like(b)
    b0.flat[-1] = -3.0
    original = b0.copy()
    for estimate in (power_method, power_method_numba):
        value, vector = estimate(hess.dot, b.shape, b0=b0, maxit=1, verbosity=0)
        np.testing.assert_array_equal(b0, original)
        assert value == pytest.approx(2.0)
        assert_allclose(vector, original / 3.0)


def test_reweight_on_converge_counter():
    from pfb_imaging.deconv.pfb import ReweightOnConverge

    class StubReg:
        reweight_active = True

        def __init__(self):
            self.calls = 0

        def update_weights(self, x):
            self.calls += 1

    reg = StubReg()
    cb = ReweightOnConverge(reg, maxreweight=2, verbosity=0)
    x = np.zeros(3)
    assert cb(x, 10, 1e-6) is False and reg.calls == 1  # first reweight, continue
    assert cb(x, 11, 1e-6) is False and reg.calls == 2  # consecutive -> count 1
    assert cb(x, 12, 1e-6) is False and reg.calls == 3  # consecutive -> count 2 == max
    assert cb(x, 13, 1e-6) is True  # cap reached -> stop
    cb.reset()
    assert cb(x, 20, 1e-6) is False  # counter cleared

    reg.reweight_active = False
    cb2 = ReweightOnConverge(reg, maxreweight=2, verbosity=0)
    assert cb2(x, 0, 1e-6) is True  # not armed -> stop at convergence


def _l21_solver(l1_reweight_from, seed=1):
    """A reweightable PFBSolver (L21 over two bases) on a diagonal Hessian."""
    from pfb_imaging.prox.l21 import L21

    rng = np.random.default_rng(seed)
    b = rng.standard_normal((1, 16, 16))
    reg = L21(SlicePsi(1, 16, 16, 2, 20, 20), bases=("self", "db1"))
    solver = PFBSolver(
        DiagOp(rng.uniform(1.0, 2.0, size=b.shape)),
        PCG(tol=1e-10, maxit=100, minit=1, verbosity=0),
        ForwardBackward(tol=1e-8, maxit=500, verbosity=0, gamma=0.45),
        reg,
        model=np.zeros_like(b),
        update=np.zeros_like(b),
        gamma=0.45,
        hessnorm=2.0,
        l1_reweight_from=l1_reweight_from,
        verbosity=0,
    )
    return solver, reg, b


def _major_cycle(solver, b, lam=0.1):
    """One driver major cycle up to the convergence test; True if the solve was weighted."""
    weighted = bool(solver.reg.reweight_active)
    solver.first(b)
    solver.forward(b)
    solver.backward(lam)
    solver.last()
    return weighted


def test_weights_armed_by_last_do_not_stop_the_run_until_a_solve_uses_them():
    """#427: last() arms after the solve, so arming alone must not read as 'stop'."""
    solver, reg, b = _l21_solver(l1_reweight_from=1)
    assert _major_cycle(solver, b) is False  # first solve: nothing armed yet
    assert reg.reweight_active  # armed by last() at the threshold
    assert not solver.reweight_active  # ... but no solve has used the weights
    assert solver.reweight_pending

    assert _major_cycle(solver, b) is True  # the next solve is weighted
    assert solver.reweight_active
    assert not solver.reweight_pending


def test_trigger_reweight_arms_without_waiting_for_last():
    """Convergence before the threshold arms the weights for the very next solve."""
    solver, reg, b = _l21_solver(l1_reweight_from=100)  # far in the future
    _major_cycle(solver, b)
    assert not reg.reweight_active  # threshold not reached
    assert not solver.reweight_active

    solver.trigger_reweight()  # no last() in between: that is the point
    assert reg.reweight_active
    assert not solver.reweight_active  # armed, not yet applied
    assert solver.reweight_pending

    solver.first(b)
    solver.forward(b)
    solver.backward(0.1)
    assert solver.reweight_active


def test_trigger_reweight_leaves_armed_weights_alone(monkeypatch):
    """Once last() has armed this iteration, a trigger must not recompute them."""
    solver, reg, b = _l21_solver(l1_reweight_from=1)
    _major_cycle(solver, b)
    calls = []
    monkeypatch.setattr(reg, "init_reweighting", lambda u: calls.append(u))
    solver.trigger_reweight()
    assert calls == []


def test_trigger_reweight_is_a_no_op_when_disabled():
    solver, reg, b = _l21_solver(l1_reweight_from=-1)
    _major_cycle(solver, b)
    solver.trigger_reweight()
    assert not reg.reweight_active
    assert solver.reweight_active  # disabled: always stop at convergence


def test_a_half_reweighting_regulariser_never_blocks_convergence():
    """``init_reweighting`` without ``reweight_active`` is not reweightable.

    Treating it as reweightable would leave every solve unweighted, so the run
    would ignore convergence until --niter, and with no warning.
    """

    class HalfL1(L1):
        def init_reweighting(self, update):
            raise AssertionError("must not be armed")

    rng = np.random.default_rng(3)
    b = rng.standard_normal((1, 4, 4))
    solver = PFBSolver(
        DiagOp(rng.uniform(1.0, 2.0, size=b.shape)),
        PCG(tol=1e-12, maxit=20, minit=1, verbosity=0),
        ForwardBackward(tol=1e-10, maxit=50, verbosity=0, gamma=0.45),
        HalfL1(IdentityPsi(1, 4, 4)),
        model=np.zeros_like(b),
        update=np.zeros_like(b),
        gamma=0.45,
        hessnorm=2.0,
        l1_reweight_from=0,
    )
    solver.first(b)
    solver.forward(b)
    solver.backward(0.1)
    solver.last()
    solver.trigger_reweight()
    assert solver.reweight_active
    assert not solver.reweight_pending


@pytest.mark.parametrize(
    "l1_reweight_from, converge_from, nsolves",
    [
        (3, 3, 4),  # convergence on the arming iteration (#427's log)
        (3, 1, 2),  # convergence before the threshold (#104)
        (0, 1, 2),  # armed after the very first solve
        (1, 4, 4),  # convergence well after arming: weighted solves already ran
    ],
)
def test_the_driver_contract_never_stops_before_a_weighted_solve(l1_reweight_from, converge_from, nsolves):
    """Follow core/deconv.py's convergence test with eps < tol from `converge_from` on.

    The run must stop at the first converged iteration whose solve used the
    weights -- never at one that only armed them.
    """
    solver, reg, b = _l21_solver(l1_reweight_from=l1_reweight_from)
    weighted = []
    for k in range(10):
        weighted.append(_major_cycle(solver, b))
        if k + 1 >= converge_from:  # eps < tol
            if not solver.reweight_active:
                solver.trigger_reweight()
            else:
                break
    else:
        pytest.fail(f"never stopped; weighted solves: {weighted}")

    assert weighted[-1], f"stopped after an unweighted solve: {weighted}"
    assert len(weighted) == nsolves, weighted


def _delta_partitions(nband, nx, ny, wsum=1.0):
    """Delta-function psfhat partitions: the Hessian acts as (wsum_b/wsum_tot)*I + eta."""
    psfhat = np.ones((1, 2 * ny, nx + 1))
    beam = np.ones((1, ny, nx))
    return [[{"psfhat": psfhat.copy(), "beam": beam.copy(), "wsum": np.array([wsum])}] for _ in range(nband)]


def test_presets_registry_builds_deconv_solvers():
    from pfb_imaging.deconv.presets import PRESETS

    nband, nx, ny = 1, 16, 12
    geometry = {"nx": nx, "ny": ny, "nx_psf": 2 * nx, "ny_psf": 2 * ny}
    model = np.zeros((nband, ny, nx))
    opts = dict(
        bases=["self", "db1"],
        nlevels=2,
        rmsfactor=1.0,
        alpha=2.0,
        gamma=1.0,
        positivity=1,
        eta=0.5,
        l1_reweight_from=-1,
        hess_norm=1.0,
        opt_backend="primal-dual",
        acceleration=True,
        nthreads=1,
        verbosity=0,
        pd_tol=1e-6,
        pd_maxit=50,
        pd_verbose=0,
        pd_report_freq=100,
        fb_tol=1e-6,
        fb_maxit=50,
        fb_verbose=0,
        fb_report_freq=100,
        cg_tol=1e-6,
        cg_maxit=50,
        cg_verbose=0,
        cg_report_freq=100,
        pm_tol=1e-3,
        pm_maxit=50,
        pm_verbose=0,
        pm_report_freq=100,
    )

    for name in ("sara", "ista"):
        solver = PRESETS[name](_delta_partitions(nband, nx, ny), geometry, model.copy(), model.copy(), dict(opts))
        assert isinstance(solver, DeconvSolver), name
        rng = np.random.default_rng(0)
        residual = rng.standard_normal((nband, ny, nx))
        solver.first(residual)
        update = solver.forward(residual)
        assert np.isfinite(update).all()
        out = solver.backward(1e-3)
        assert np.isfinite(out).all()
        solver.last()


def test_make_sara_opt_backend_selects_solver():
    from pfb_imaging.opt.forward_backward import ForwardBackward as FB  # noqa: N817
    from pfb_imaging.opt.primal_dual import PrimalDual as PD  # noqa: N817

    geometry = {"nx": 16, "ny": 16, "nx_psf": 32, "ny_psf": 32}
    model = np.zeros((1, 16, 16))
    base_opts = dict(
        bases=["self"],
        nlevels=1,
        rmsfactor=1.0,
        alpha=2.0,
        gamma=1.0,
        positivity=0,
        eta=0.5,
        l1_reweight_from=-1,
        hess_norm=1.0,
        acceleration=True,
        nthreads=1,
        verbosity=0,
        pd_tol=1e-6,
        pd_maxit=10,
        pd_verbose=0,
        pd_report_freq=100,
        fb_tol=1e-6,
        fb_maxit=10,
        fb_verbose=0,
        fb_report_freq=100,
        cg_tol=1e-6,
        cg_maxit=10,
        cg_verbose=0,
        cg_report_freq=100,
        pm_tol=1e-3,
        pm_maxit=10,
        pm_verbose=0,
        pm_report_freq=100,
    )
    s_pd = make_sara(
        _delta_partitions(1, 16, 16), geometry, model.copy(), model.copy(), dict(base_opts, opt_backend="primal-dual")
    )
    s_fb = make_sara(
        _delta_partitions(1, 16, 16),
        geometry,
        model.copy(),
        model.copy(),
        dict(base_opts, opt_backend="forward-backward"),
    )
    assert isinstance(s_pd.backward_alg, PD)
    assert isinstance(s_fb.backward_alg, FB)


def test_make_sara_sets_dictionary_nu():
    """make_sara must pass nu=nbasis to L21, matching legacy sara's nu=nbasis.

    A concatenation of nbasis orthonormal bases has ||Psi Psi^T|| = nbasis;
    leaving L21's tight-frame default of nu=1.0 makes the PD dual step
    ~nbasis x too large and the backward solve can diverge (observed on
    multi-band runs at the first reweighted solve).
    """

    bases = ["self", "db1", "db2", "db3"]
    geometry = {"nx": 16, "ny": 16, "nx_psf": 32, "ny_psf": 32}
    model = np.zeros((1, 16, 16))
    opts = dict(
        bases=bases,
        nlevels=1,
        rmsfactor=1.0,
        alpha=2.0,
        gamma=1.0,
        positivity=0,
        eta=0.5,
        l1_reweight_from=-1,
        hess_norm=1.0,
        opt_backend="primal-dual",
        acceleration=True,
        nthreads=1,
        verbosity=0,
        pd_tol=1e-6,
        pd_maxit=10,
        pd_verbose=0,
        pd_report_freq=100,
        fb_tol=1e-6,
        fb_maxit=10,
        fb_verbose=0,
        fb_report_freq=100,
        cg_tol=1e-6,
        cg_maxit=10,
        cg_verbose=0,
        cg_report_freq=100,
        pm_tol=1e-3,
        pm_maxit=10,
        pm_verbose=0,
        pm_report_freq=100,
    )
    solver = make_sara(_delta_partitions(1, 16, 16), geometry, model.copy(), model.copy(), opts)
    assert solver.reg.nu == len(bases)


def _small_opts(**overrides):
    """Single-band, single-basis preset options for the robust_rms tests."""
    opts = dict(
        bases=["self"],
        nlevels=1,
        rmsfactor=1.0,
        alpha=2.0,
        gamma=1.0,
        positivity=0,
        eta=0.5,
        l1_reweight_from=5,
        hess_norm=1.0,
        opt_backend="primal-dual",
        acceleration=True,
        nthreads=1,
        verbosity=0,
        pd_tol=1e-6,
        pd_maxit=10,
        pd_verbose=0,
        pd_report_freq=100,
        fb_tol=1e-6,
        fb_maxit=10,
        fb_verbose=0,
        fb_report_freq=100,
        cg_tol=1e-6,
        cg_maxit=10,
        cg_verbose=0,
        cg_report_freq=100,
        pm_tol=1e-3,
        pm_maxit=10,
        pm_verbose=0,
        pm_report_freq=100,
    )
    opts.update(overrides)
    return opts


_SMALL_GEOMETRY = {"nx": 16, "ny": 16, "nx_psf": 32, "ny_psf": 32}


@pytest.mark.parametrize("robust_rms", [None, False, True])
def test_make_sara_passes_robust_rms(robust_rms):
    """--robust-rms reaches L21; an opts dict without it keeps the std (#434)."""

    opts = _small_opts() if robust_rms is None else _small_opts(robust_rms=robust_rms)
    model = np.zeros((1, 16, 16))
    solver = make_sara(_delta_partitions(1, 16, 16), _SMALL_GEOMETRY, model.copy(), model.copy(), opts)
    assert solver.reg.robust_rms is bool(robust_rms)
    assert solver.reg.coefficient_rms_per == "basis"


def test_sara_level_scales_use_the_driver_dictionary(monkeypatch):
    opts = _small_opts(bases=["self", "db2"], nlevels=2, coefficient_rms_per="level", debug=True)
    model = np.random.default_rng(440).normal(size=(1, 16, 16))
    solver = make_sara(_delta_partitions(1, 16, 16), _SMALL_GEOMETRY, model.copy(), model.copy(), opts)
    messages = []
    monkeypatch.setattr(l21.log, "info", messages.append)
    solver.reg.init_reweighting(model)
    solver.reg.update_weights(model * 0.25)
    assert sum(message.startswith("rms_comps ") for message in messages) == 8
    assert np.isfinite(solver.reg.l1weight).all()


@pytest.mark.parametrize(
    "preset, overrides, warns",
    [
        ("sara", dict(robust_rms=True, l1_reweight_from=-1), True),
        ("sara", dict(robust_rms=True), False),
        ("sara", dict(robust_rms=False, l1_reweight_from=-1), False),
        ("ista", dict(robust_rms=True, opt_backend="forward-backward"), True),
        ("ista", dict(robust_rms=False, opt_backend="forward-backward"), False),
    ],
)
def test_presets_warn_when_robust_rms_is_ignored(preset, overrides, warns, monkeypatch):
    warnings = []
    monkeypatch.setattr(presets.log, "warning", lambda msg, *a, **k: warnings.append(msg))
    model = np.zeros((1, 16, 16))
    presets.PRESETS[preset](
        _delta_partitions(1, 16, 16), _SMALL_GEOMETRY, model.copy(), model.copy(), _small_opts(**overrides)
    )
    assert any("robust_rms is ignored" in w for w in warnings) is warns


@pytest.mark.slow
def test_make_sara_colocates_band_state(band_pool):
    """Hess and Psi share one BandWorkerPool: one worker process per band.

    Co-location is the whole point of the pool (one JIT warm-up, one thread
    pool and one process per band); a second pool sneaking in would silently
    double the worker count.
    """

    nband = 2
    geometry = {"nx": 16, "ny": 16, "nx_psf": 32, "ny_psf": 32}
    model = np.zeros((nband, 16, 16))
    opts = dict(
        bases=["self", "db1"],
        nlevels=1,
        rmsfactor=1.0,
        alpha=2.0,
        gamma=1.0,
        positivity=0,
        eta=0.5,
        l1_reweight_from=-1,
        hess_norm=1.0,
        opt_backend="primal-dual",
        acceleration=True,
        nthreads=1,
        verbosity=0,
        pd_tol=1e-6,
        pd_maxit=10,
        pd_verbose=0,
        pd_report_freq=100,
        fb_tol=1e-6,
        fb_maxit=10,
        fb_verbose=0,
        fb_report_freq=100,
        cg_tol=1e-6,
        cg_maxit=10,
        cg_verbose=0,
        cg_report_freq=100,
        pm_tol=1e-3,
        pm_maxit=10,
        pm_verbose=0,
        pm_report_freq=100,
    )
    solver = make_sara(
        _delta_partitions(nband, 16, 16), geometry, model.copy(), model.copy(), opts, workers=band_pool(nband)
    )
    pool = solver.hess._pool
    assert pool is solver.reg.psi._pool
    assert pool.actors is not None and len(pool.actors) == nband
    pids = {m["pid"] for m in solver.hess.get_mem()}
    assert len(pids) == nband


def test_forward_requires_first():
    """forward() consumes the residual stored by first(); skipping first() fails loudly."""
    b = np.ones((1, 4, 4))
    solver = _solver(b)
    with pytest.raises(RuntimeError, match="first"):
        solver.forward(b)


def test_build_hess_eta_is_fraction_of_total_wsum(monkeypatch):
    """--eta means a fraction of the TOTAL wsum: on the total-wsum-normalised
    band operators the Tikhonov term is a uniform eta*x, independent of how
    the data is split into bands (band-count / data-volume invariance)."""

    captured = {}

    class FakeHess:
        def __init__(self, partitions_per_band, nx, ny, nx_psf, ny_psf, etas=None, wsums=None, **kw):
            captured["etas"] = np.broadcast_to(np.asarray(etas, dtype=float), (len(partitions_per_band),))
            captured["wsums"] = wsums

    monkeypatch.setattr(presets, "HessTreeRay", FakeHess)
    parts = [[{"wsum": np.array([1.0])}], [{"wsum": np.array([3.0])}]]
    opts = {"eta": 0.01, "nthreads": 1, "cg_tol": 1e-3, "cg_maxit": 10, "cg_verbose": 0}
    presets._build_hess(parts, {"nx": 8, "ny": 8, "nx_psf": 16, "ny_psf": 16}, opts)
    assert_allclose(captured["etas"], 0.01)  # uniform, NOT scaled by wsum_b/wsum_tot
    assert np.isclose(captured["wsums"], 4.0)


def _gp_opts(**overrides):
    """Minimal make_sara opts; see test_make_sara_opt_backend_selects_solver."""
    opts = dict(
        bases=["self"],
        nlevels=1,
        rmsfactor=1.0,
        alpha=2.0,
        gamma=1.0,
        positivity=0,
        eta=0.5,
        l1_reweight_from=-1,
        hess_norm=1.0,
        opt_backend="primal-dual",
        acceleration=True,
        nthreads=1,
        verbosity=0,
        pd_tol=1e-6,
        pd_maxit=10,
        pd_verbose=0,
        pd_report_freq=100,
        fb_tol=1e-6,
        fb_maxit=10,
        fb_verbose=0,
        fb_report_freq=100,
        cg_tol=1e-6,
        cg_maxit=10,
        cg_verbose=0,
        cg_report_freq=100,
        pm_tol=1e-3,
        pm_maxit=10,
        pm_verbose=0,
        pm_report_freq=100,
    )
    opts.update(overrides)
    return opts


@pytest.mark.slow
def test_build_hess_omits_the_frequency_prior_by_default(band_pool):
    """Callers that never ask for the prior must not have to supply freq_out."""

    geometry = {"nx": 16, "ny": 16, "nx_psf": 32, "ny_psf": 32}  # no freq_out
    solver = make_sara(
        _delta_partitions(2, 16, 16),
        geometry,
        np.zeros((2, 16, 16)),
        np.zeros((2, 16, 16)),
        _gp_opts(),
        workers=band_pool(2),
    )
    assert solver.hess._dC is None


@pytest.mark.slow
def test_build_hess_wires_the_frequency_prior_when_requested(band_pool):
    """gp_length_scale must reach HessTreeRay, not be silently dropped."""

    nband = 3
    geometry = {
        "nx": 16,
        "ny": 16,
        "nx_psf": 32,
        "ny_psf": 32,
        "freq_out": np.linspace(1.0e9, 1.4e9, nband),
    }
    opts = _gp_opts(gp_length_scale=0.5, gp_cap=10.0)
    solver = make_sara(
        _delta_partitions(nband, 16, 16),
        geometry,
        np.zeros((nband, 16, 16)),
        np.zeros((nband, 16, 16)),
        opts,
        workers=band_pool(nband),
    )
    assert solver.hess._dC is not None
    assert solver.hess._dC.shape == (nband, nband)
    # the remainder is not trivial: a zero dC would mean the kernel collapsed to I
    assert np.abs(solver.hess._dC).max() > 1e-6


@pytest.mark.slow
def test_build_hess_warns_when_the_prior_is_requested_but_undefinable(monkeypatch):
    """A single band has nothing to correlate; do not accept the flag in silence.

    freq_precision returns None there, so the run proceeds with an uncorrelated
    eta -- correct, but indistinguishable from the option being unset unless it
    is said out loud. Captured off the module logger rather than caplog: the
    pfb root logger sets propagate = False, so caplog sees nothing.
    """

    warnings = []
    monkeypatch.setattr(presets.log, "warning", lambda msg, *a, **k: warnings.append(str(msg)))

    geometry = {"nx": 16, "ny": 16, "nx_psf": 32, "ny_psf": 32, "freq_out": np.array([1.0e9])}
    opts = _gp_opts(gp_length_scale=0.5)
    solver = presets.make_sara(
        _delta_partitions(1, 16, 16), geometry, np.zeros((1, 16, 16)), np.zeros((1, 16, 16)), opts
    )

    assert solver.hess._dC is None  # genuinely off, as freq_precision decided
    assert any("nothing to correlate" in w for w in warnings), warnings


class DiagOutOp(DiagOp):
    """DiagOp that writes into a caller buffer, as HessTreeRay does."""

    def dot(self, x, out=None):
        if out is None:
            out = np.empty_like(x)
        np.multiply(self.d, x, out=out)
        return out


@pytest.mark.parametrize("op_cls", [DiagOp, DiagOutOp])
def test_grad_is_minus_hess_of_the_gap_over_gamma(op_cls):
    """grad(x) = -hess(xtilde - x)/gamma, into one reused cube when hess takes out."""
    rng = np.random.default_rng(5)
    b = rng.standard_normal((2, 4, 4))
    d = rng.uniform(0.5, 2.0, size=b.shape)
    solver = _solver(b, hess=op_cls(d))
    solver.first(b)
    update = solver.forward(b)
    solver._install_grad()  # what backward() does for the length of its solve
    grad = solver.backward_alg._grad
    x1, x2 = rng.standard_normal(b.shape), rng.standard_normal(b.shape)
    xtilde = solver._model + solver._gamma * update
    g1 = grad(x1)
    assert_allclose(g1, -d * (xtilde - x1) / solver._gamma, rtol=1e-13)
    g1_copy = g1.copy()
    g2 = grad(x2)
    assert_allclose(g2, -d * (xtilde - x2) / solver._gamma, rtol=1e-13)
    if op_cls is DiagOutOp:
        assert g2 is g1  # the documented reuse: consume before the next call
    else:
        assert_allclose(g1, g1_copy, rtol=0, atol=0)


def test_backward_reports_the_relative_model_change():
    """model_change == ||m_new - m_old|| / ||m_new||, with no model copy; the gradient lives for one solve."""
    rng = np.random.default_rng(12)
    b = np.abs(rng.standard_normal((2, 4, 4)))
    solver = _solver(b, hess=DiagOutOp(rng.uniform(0.5, 2.0, size=b.shape)), hessnorm=2.0)
    for _ in range(2):
        m_old = solver.model.copy()
        solver.first(b)
        solver.forward(b)
        assert solver._xtilde is None  # formed by the backward step, not the forward one
        m_new = solver.backward(0.01)
        want = np.linalg.norm(m_new - m_old) / np.linalg.norm(m_new)
        assert want > 0
        assert_allclose(solver.model_change, want, rtol=1e-10)
    assert solver.backward_alg._grad is None and solver._xtilde is None  # released by backward
    solver.first(b)
    solver.forward(b)
    assert solver._residual is None  # consumed, so the caller can free it
