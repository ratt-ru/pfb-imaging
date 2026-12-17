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

"""Operators for imaging, deconvolution and wavelet analysis.

The runtime protocols describe the methods and array attributes that
solvers require. Image operators return results. Wavelet operators fill
the supplied coefficient or image buffer.
"""

from collections.abc import Iterator
from typing import Protocol, runtime_checkable


@runtime_checkable
class Preconditioner(Protocol):
    """Hermitian, invertible operator used to condition a linear solve."""

    def dot(self, x):
        """Apply the preconditioner.

        Args:
            x: Input vector.

        Returns:
            The transformed vector.
        """
        ...

    def hdot(self, x):
        """Apply the adjoint preconditioner.

        Args:
            x: Input vector.

        Returns:
            The same result as :meth:`dot` for a Hermitian preconditioner.
        """
        ...

    def idot(self, x):
        """Apply the inverse preconditioner.

        Args:
            x: Right-hand side.

        Returns:
            The solution of the preconditioner system.
        """
        ...


@runtime_checkable
class LinearOperator(Protocol):
    """Hermitian image-space operator that returns its result."""

    def dot(self, x):
        """Apply the operator.

        Args:
            x: Image or cube on the operator's grid.

        Returns:
            The transformed image or cube.
        """
        ...

    def hdot(self, x):
        """Apply the adjoint.

        Args:
            x: Image or cube on the operator's grid.

        Returns:
            The same result as :meth:`dot` for a Hermitian operator.
        """
        ...


@runtime_checkable
class PsiOperator(Protocol):
    """Analysis and synthesis transforms with caller-owned outputs.

    Coefficient buffers have shape ``(nband, nbasis, nymax, nxmax)``.
    Image buffers have a leading band axis followed by the two spatial
    axes in the order expected by the implementation.
    """

    nband: int
    nbasis: int
    nymax: int
    nxmax: int
    nx: int
    ny: int

    def dot(self, x, alphao):
        """Analyse each image in the dictionary.

        Args:
            x: Input image cube.
            alphao: Coefficient buffer to fill for all bands and bases.
        """
        ...

    def hdot(self, alpha, xo):
        """Synthesize images from the dictionary coefficients.

        Args:
            alpha: Coefficient buffer for all bands and bases.
            xo: Output image cube to fill.
        """
        ...


CoefficientIndex = tuple[int, slice, slice]
CoefficientGroups = Iterator[tuple[CoefficientIndex, str]]


@runtime_checkable
class GroupedCoefficients(Protocol):
    """Optional dictionary capability for level- and orientation-specific scales."""

    def coefficient_groups(self) -> CoefficientGroups:
        """Yield the index and label of each unpadded group in a coefficient buffer."""
        ...


def _protocol_members(protocol) -> set:
    """Public members a runtime_checkable Protocol requires (methods + annotated attrs)."""
    members = {name for name in getattr(protocol, "__annotations__", {}) if not name.startswith("_")}
    for name, value in vars(protocol).items():
        if not name.startswith("_") and callable(value):
            members.add(name)
    return members


def require_protocol(obj, protocol, arg_name: str) -> None:
    """Raise a clear TypeError when ``obj`` does not satisfy a runtime_checkable Protocol.

    Args:
        obj: Object to validate.
        protocol: The ``@runtime_checkable`` Protocol class to validate against.
        arg_name: Argument name to use in the error message.

    Raises:
        TypeError: Naming the Protocol and the members ``obj`` is missing.
    """
    if isinstance(obj, protocol):
        return
    missing = sorted(m for m in _protocol_members(protocol) if not hasattr(obj, m))
    detail = f"is missing: {', '.join(missing)}" if missing else "does not conform"
    raise TypeError(f"{arg_name} must satisfy the {protocol.__name__} Protocol; {type(obj).__name__} {detail}")
