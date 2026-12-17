"""Compare both production wavelet layouts to independently packed PyWavelets coefficients."""

import numpy as np
import pytest
import pywt
from numpy.testing import assert_array_almost_equal

from pfb_imaging.operators.psi import Psi, PsiNocopyt


def _packed_reference(image, wavelet, nlevel):
    """Pack from coarse to fine using only the sizes returned by PyWavelets."""
    approx, *details = pywt.wavedec2(image, wavelet, mode="zero", level=nlevel)
    shape = np.sum([approx.shape, *(diagonal.shape for _, _, diagonal in details)], axis=0)
    packed = np.zeros(shape)
    x, y = approx.shape
    packed[:x, :y] = approx
    for horizontal, vertical, diagonal in details:
        # Align each detail with its diagonal block. Longer filters leave gaps.
        dx, dy = diagonal.shape
        packed[x : x + dx, y - dy : y] = horizontal
        packed[x - dx : x, y : y + dy] = vertical
        packed[x : x + dx, y : y + dy] = diagonal
        x += dx
        y += dy
    return packed


@pytest.mark.parametrize("wavelet", ["db1", "db4", "db5"])
@pytest.mark.parametrize("shape", [(128, 256), (512, 128)])
@pytest.mark.parametrize("nlevel", [1, 2, 3])
def test_wavelet_layout_and_reconstruction(wavelet, shape, nlevel):
    rng = np.random.default_rng(42)
    image = rng.standard_normal((1, *shape))
    reference = _packed_reference(image[0], wavelet, nlevel)

    for operator, expected in ((Psi, reference.T), (PsiNocopyt, reference)):
        psi = operator(1, *shape, (wavelet,), nlevel, nthreads=1)
        coeffs = rng.standard_normal((1, 1, psi.nymax, psi.nxmax))
        psi.dot(image, coeffs)
        assert_array_almost_equal(coeffs[0, 0], expected, err_msg=operator.__name__)
        recovered = np.empty_like(image)
        psi.hdot(coeffs, recovered)
        assert_array_almost_equal(recovered, image, err_msg=operator.__name__)
