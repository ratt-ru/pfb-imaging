"""Two-dimensional wavelet analysis and synthesis for image planes.

For a dictionary of bases acting across image bands, see
:mod:`pfb_imaging.operators.psi`.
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

from pfb_imaging.wavelets.wavelets import (
    coeff_size,
    copyt,
    dwt2d,
    dwt2d_nocopyt,
    idwt2d,
    idwt2d_nocopyt,
    idwt2d_nocopyt_inplace,
    signal_size,
)

__all__ = [
    "dwt2d",
    "dwt2d_nocopyt",
    "idwt2d",
    "idwt2d_nocopyt",
    "idwt2d_nocopyt_inplace",
    "signal_size",
    "coeff_size",
    "copyt",
]
