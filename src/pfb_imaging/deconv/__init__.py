"""
pfb-imaging

author - Landman Bester
email  - lbester@ska.ac.za
date   - 31/03/2020

MIT License

Copyright (c) 2020 Rhodes University Centre for Radio Astronomy Techniques & Technologies (RATT)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

"""

# defines deconvolution solver protocol for use within the PFB loop

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class DeconvSolver(Protocol):
    """Protocol for deconvolution solvers used within the outer PFB loop.

    Each solver is responsible for all regulariser-specific setup in
    ``__init__`` and implements the forward/backward split of the
    preconditioned forward-backward (PFB) algorithm.

    The outer loop calls these methods in order at each major iteration::

        solver.first(residual)
        update = solver.forward(residual)
        lam = rmsfactor * rms           # computed externally
        model = solver.backward(lam)
        residual = compute_residual(model)  # gridder, always external
        solver.last()                   # after the solve: arms weights for the NEXT one

    Optional extras sniffed by the driver (``getattr`` with defaults, not
    required):

    - ``reweight_active``: True when convergence may stop the run (default
      True). ``PFBSolver`` returns False while reweighting is possible and the
      latest backward solve did not use the weights.
    - ``trigger_reweight()``: called at convergence when ``reweight_active`` is
      False; must make the next backward solve a weighted one.
    - ``reweight_pending``: weights armed but never used; the driver warns
      when a run ends this way (default False).
    """

    def first(self, residual: np.ndarray) -> None:
        """Per-iteration preprocessing (e.g. beam application)."""
        ...

    def forward(self, residual: np.ndarray) -> np.ndarray:
        """Solve the forward (preconditioned gradient) step.

        Returns:
            update: preconditioned gradient image, shape ``(nband, nx, ny)``.
        """
        ...

    def backward(self, lam: float) -> np.ndarray:
        """Solve the backward (proximal) step.

        Args:
            lam: Regularisation strength for this outer iteration.

        Returns:
            model: updated model image, shape ``(nband, nx, ny)``.
        """
        ...

    def last(self) -> None:
        """Per-iteration post-processing (e.g. L1 weight updates)."""
        ...


@runtime_checkable
class Regulariser(Protocol):
    """A separable regulariser ``R(x) = g(Psi^T x)``.  Owns its own state.

    ``prox(v, vout, lam, sigma)`` computes ``vout = prox_{(lam/sigma) g}(v/sigma)``
    in the coefficient domain, in-place (matches ``prox_21m_numba``).

    Optional extensions sniffed by consumers (not required):

    - ``dual_update(vp, v, lam, sigma)``: fused primal-dual fast path
    - ``holds_dual`` / ``reset_dual()`` / ``dual_step(xp, xout, lam, sigma)``:
      the regulariser keeps the dual itself (per band, in the band workers)
      and runs the whole dual half of a primal-dual iteration
    - ``init_reweighting(update)`` / ``update_weights(x)`` /
      ``reweight_active``: iterative reweighting state
    """

    psi: Any  # PsiOperator; identity implementation for image-domain regularisers
    nu: float  # squared frame bound ||Psi Psi^T|| of psi

    def prox(self, v, vout, lam, sigma=1.0): ...
