"""Concrete ForwardBackward solver (composition, no subclassing)."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pfb_imaging.operators.psi import IdentityPsi
from pfb_imaging.opt import BackwardSolver
from pfb_imaging.opt.forward_backward import ForwardBackward
from pfb_imaging.prox.l1 import L1

pmp = pytest.mark.parametrize


@pmp("acceleration", [True, False])
def test_unit_quadratic(acceleration: bool) -> None:
    """Both the exact norm and the power-method safety factor must give convergence (#460)."""
    for hessnorm in (1.0, 1.05):
        fb = ForwardBackward(maxit=20, tol=0.0, verbosity=0, acceleration=acceleration)
        fb.setup(L1(IdentityPsi(1, 2, 2)), hessnorm=hessnorm)
        fb.set_grad(lambda x: x - 1.0)
        assert_allclose(fb.solve(np.zeros((1, 2, 2)), lam=0.0), 1.0, atol=1e-12)


@pmp("acceleration", [True, False])
def test_lasso_analytic(acceleration: bool) -> None:
    """PFB divides the gradient by gamma, so the identity Lasso threshold is gamma * lam."""
    nband, nx, ny = 1, 50, 4
    rng = np.random.default_rng(0)
    b = rng.standard_normal((nband, ny, nx))
    gamma = 0.45

    reg = L1(IdentityPsi(nband, nx, ny))
    fb = ForwardBackward(maxit=20, tol=1e-12, verbosity=0, gamma=gamma, acceleration=acceleration)
    assert isinstance(fb, BackwardSolver)
    fb.setup(reg, hessnorm=1.05)  # Exercise momentum beyond the first step.
    assert fb.step == pytest.approx(gamma / 1.05)
    fb.set_grad(lambda x: (x - b) / gamma)

    for lam in (0.1, 1.0):
        x = fb.solve(np.zeros_like(b), lam)
        x_star = np.sign(b) * np.maximum(np.abs(b) - gamma * lam, 0.0)
        assert_allclose(x, x_star, atol=1e-12)


def test_generic_tight_frame_matches_handcoded_l21():
    """The generic tight-frame prox reproduces the old L21ForwardBackward.prox.

    The coefficient threshold is now nu * step * lam, nu times the legacy one,
    so FB and PrimalDual minimise the same penalty for nu bases.
    """
    from pfb_imaging.prox.l21 import L21
    from pfb_imaging.prox.prox_21m import prox_21m_numba
    from tests.test_regularisers import SlicePsi

    nband, nx, ny, nbasis = 2, 8, 6, 2
    psi = SlicePsi(nband, nx, ny, nbasis, ny + 4, nx + 4)
    reg = L21(psi, bases=("self", "db1"))
    nu = 2.0
    reg.nu = nu

    fb = ForwardBackward(verbosity=0)
    fb.setup(reg, hessnorm=1.0)

    rng = np.random.default_rng(5)
    x = rng.standard_normal((nband, ny, nx))
    lam = 0.3

    # reference: the deleted L21ForwardBackward.prox, hand-coded
    alpha = np.zeros((nband, nbasis, psi.nymax, psi.nxmax))
    buf = np.zeros_like(alpha)
    xout = np.zeros_like(x)
    psi.dot(x, alpha)
    prox_21m_numba(alpha, buf, nu * fb.step * lam, sigma=1.0, weight=reg.l1weight)
    buf -= alpha
    psi.hdot(buf, xout)
    want = x + xout / nu

    got = fb._apply_prox(x.copy(), lam)
    assert_allclose(got, want, rtol=1e-13)


def test_on_converge_continues_iteration():
    calls = []

    def cb(x, k, eps):
        calls.append(k)
        return len(calls) >= 3  # keep going twice, stop on the third event

    nband, nx, ny = 1, 10, 1
    b = np.ones((nband, ny, nx))
    reg = L1(IdentityPsi(nband, nx, ny))
    fb = ForwardBackward(tol=1e-6, maxit=1000, verbosity=0, gamma=0.45, on_converge=cb)
    fb.setup(reg, hessnorm=1.0)
    fb.set_grad(lambda x: x - b)
    fb.solve(np.zeros_like(b), 0.1)
    assert len(calls) == 3


def test_primal_prox_applied():
    from pfb_imaging.prox.positivity import positivity

    nband, nx, ny = 1, 20, 1
    b = np.linspace(-1, 1, nx).reshape(nband, ny, nx)
    reg = L1(IdentityPsi(nband, nx, ny))
    fb = ForwardBackward(tol=1e-10, maxit=2000, verbosity=0, gamma=0.45, primal_prox=positivity)
    fb.setup(reg, hessnorm=1.0)
    fb.set_grad(lambda x: x - b)
    x = fb.solve(np.zeros_like(b), 0.05)
    assert (x >= 0).all()


@pmp("maxit", [0, -1])
def test_maxit_below_one_is_refused(maxit):
    """A zero-iteration solve used to raise UnboundLocalError (#377)."""
    with pytest.raises(ValueError, match="maxit >= 1"):
        ForwardBackward(maxit=maxit, verbosity=0)


def test_solve_raises_without_setup_or_grad():
    fb = ForwardBackward(verbosity=0)
    with pytest.raises(RuntimeError, match="setup"):
        fb.solve(np.zeros((1, 2, 2)), 1.0)
    fb.setup(L1(IdentityPsi(1, 2, 2)), hessnorm=1.0)
    with pytest.raises(RuntimeError, match="set_grad"):
        fb.solve(np.zeros((1, 2, 2)), 1.0)


def test_section_clock_covers_every_iteration_section():
    """Every section of the loop is charged, and the total is the loop's time."""
    nband, nx, ny = 1, 16, 4
    b = np.random.default_rng(1).standard_normal((nband, ny, nx))
    fb = ForwardBackward(tol=0.0, maxit=5, verbosity=0, gamma=0.45)
    fb.setup(L1(IdentityPsi(nband, nx, ny)), hessnorm=1.0)
    fb.set_grad(lambda x: x - b)
    fb.solve(np.zeros_like(b), 0.1)
    assert set(fb.clock.totals) >= {"grad", "psi_dot", "prox", "psi_hdot", "primal", "momentum"}
    assert all(dt >= 0.0 for dt in fb.clock.totals.values())
    assert fb.clock.totals["psi_dot"] > 0.0
