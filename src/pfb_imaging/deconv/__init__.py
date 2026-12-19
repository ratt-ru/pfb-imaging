# pfb-imaging
#
# author - Landman Bester
# email  - lbester@ska.ac.za
# date   - 31/03/2020
#
# MIT License
#
# Copyright (c) 2020 Rhodes University Centre for Radio Astronomy Techniques & Technologies (RATT)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Interfaces for a deconvolution major cycle and its coefficient penalty.

Use :func:`~pfb_imaging.deconv.presets.make_sara`,
:func:`~pfb_imaging.deconv.presets.make_ista` or
:func:`~pfb_imaging.deconv.presets.make_airi` for a configured solver.
To combine a custom regulariser with the existing optimisation algorithms,
construct :class:`~pfb_imaging.deconv.pfb.PFBSolver` directly.
"""

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class DeconvSolver(Protocol):
    """Protocol for deconvolution solvers used within the outer PFB loop.

    The driver calls ``first(residual)``, ``forward(residual)`` and
    ``backward(lam)`` in order, then recomputes the exact residual from
    the updated model before calling ``last()``. It sets the regularisation
    strength from the apparent residual and supplies the beam-attenuated
    gradient to the solver. Image cubes have shape ``(nband, ny, nx)``.

    Solvers can expose three optional hooks for iterative reweighting.

    - ``reweight_active`` allows the run to stop at convergence (default True).
    - ``trigger_reweight()`` prepares the next solve when the run converges
      with ``reweight_active`` false.
    - ``reweight_pending`` requests a warning if the run ends before a solve
      uses the weights (default False).
    """

    def first(self, residual: np.ndarray) -> None:
        """Prepare the forward solve for this major cycle.

        Args:
            residual: Beam-attenuated gradient normalised by the total weight sum.
        """
        ...

    def forward(self, residual: np.ndarray) -> np.ndarray:
        """Solve the forward (preconditioned gradient) step.

        Args:
            residual: The same gradient cube passed to ``first``.

        Returns:
            Preconditioned gradient cube with the shape of the residual.
        """
        ...

    def backward(self, lam: float) -> np.ndarray:
        """Solve the backward (proximal) step.

        Args:
            lam: Regularisation strength for this outer iteration.

        Returns:
            Updated model cube with the shape of the residual.
        """
        ...

    def last(self) -> None:
        """Per-iteration post-processing (e.g. L1 weight updates)."""
        ...


@runtime_checkable
class Regulariser(Protocol):
    """A separable regulariser ``R(x) = g(Psi^T x)``.  Owns its own state.

    Attributes:
        psi: Analysis and synthesis operator, or the identity for image penalties.
        nu: Squared frame bound ``||Psi Psi^T||``, equal to the number of
            bases for a concatenation of orthonormal bases.

    Solvers also recognise these optional extensions:

    - ``dual_update(vp, v, lam, sigma)``: fused primal-dual fast path
    - ``holds_dual`` / ``reset_dual()`` / ``dual_step(xp, xout, lam, sigma)``:
      the regulariser keeps the dual itself (per band, in the band workers)
      and runs the whole dual half of a primal-dual iteration
    - ``init_reweighting(update)`` / ``update_weights(x)`` /
      ``reweight_active``: iterative reweighting state
    - ``calibrate(xtilde, hessnorm, step)``: sets the regulariser's own strength
      before each backward solve, from the step's target, each band's Hessian
      norm and each band's backward step in units of ``gamma / hessnorm_b``,
      both of shape ``(nband,)``. ``PFBSolver`` calls it, gives each band its own step from
      a per-band power method, and requires a backward solver that takes a
      gradient step (``step_factor`` and ``step``). A calibrating regulariser
      such as AIRI ignores ``lam``.
    """

    psi: Any  # PsiOperator; identity implementation for image-domain regularisers
    nu: float  # squared frame bound ||Psi Psi^T|| of psi

    def prox(self, v, vout, lam, sigma=1.0):
        """Write ``prox_{(lam/sigma) g}(v/sigma)`` into a coefficient buffer.

        Args:
            v: Input coefficients of shape ``(nband, nbasis, nymax, nxmax)``.
            vout: Writable output array with the same shape as ``v``.
            lam: Regularisation strength.
            sigma: Positive scale applied to both the input and the threshold.
        """
        ...
