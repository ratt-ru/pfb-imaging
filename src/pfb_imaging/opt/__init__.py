"""Solver protocols for the forward and backward steps of deconvolution.

The forward step estimates an image update from the gradient residual.
The backward step uses that update to solve the regularised image problem.
"""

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

# defines optimiser protocols

from typing import Protocol, runtime_checkable


@runtime_checkable
class ForwardSolver(Protocol):
    """Estimate the preconditioned gradient step for one major cycle."""

    def solve(self, hess, residual, x0=None):
        """Solve the Hessian system for the image update.

        Args:
            hess: Hessian operator for this call.
            residual: Beam-attenuated gradient residual in the Hessian's normalisation.
            x0: Optional starting update. Implementations may overwrite it.

        Returns:
            Approximate solution of ``hess.dot(update) = residual``.
        """
        ...


@runtime_checkable
class BackwardSolver(Protocol):
    """Solve the regularised backward step of a major cycle.

    Call ``setup`` once and supply a new gradient with ``set_grad`` before
    each major cycle. Auxiliary state can persist between solves.
    """

    def setup(self, prox, hessnorm):
        """Bind the regulariser and initialise iteration state.

        Args:
            prox: Regulariser with a dictionary and coefficient proximal operator.
            hessnorm: Positive estimate of the Hessian's spectral norm.
        """
        ...

    def set_grad(self, grad):
        """Set the gradient for this major cycle.

        Args:
            grad: Callable mapping an image cube to its smooth-term gradient.
                The result may be a buffer reused on the next call.
        """
        ...

    def solve(self, x, lam):
        """Run the backward iteration.

        Args:
            x: Initial image cube in band, Y, X order. The solver may overwrite it.
            lam: Regularisation strength.

        Returns:
            The final image cube, which may share the input buffer.
        """
        ...

    def reset(self):
        """Clear auxiliary state retained from previous solves."""
        ...
