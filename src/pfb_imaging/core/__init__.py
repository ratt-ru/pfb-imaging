"""Python entry points for the five imaging commands.

Start with :func:`~pfb_imaging.core.imager.imager` to grid measurement sets
into an image tree. Use :func:`~pfb_imaging.core.deconv.deconv` to solve for
a sky model and :func:`~pfb_imaging.core.restore.restore` to write restored
FITS images. :func:`~pfb_imaging.core.degrid.degrid` predicts visibilities
from a component model. For high-cadence image cubes, use
:func:`~pfb_imaging.core.hci.hci` directly on the measurement sets.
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
