"""Compare the reference and production wavelet layouts to independently packed PyWavelets coefficients."""

import numpy as np
import pytest
import pywt
from numpy.testing import assert_array_almost_equal

from pfb_imaging.operators.psi import Psi, PsiNocopyt
from pfb_imaging.wavelets.convolutions import upsampling_convolution_valid_sf, upsampling_convolution_valid_sf_set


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


def test_odd_dimensions_require_an_identity_only_dictionary() -> None:
    image = np.arange(31 * 47, dtype=float).reshape(1, 31, 47)
    for operator, shape in ((Psi, (31, 48)), (PsiNocopyt, (32, 47))):
        with pytest.raises(ValueError, match="even image dimensions"):
            operator(1, *shape, ("self", "db1"), 1, nthreads=1)

        psi = operator(1, 31, 47, ("self",), 1, nthreads=1)
        coeffs = np.empty((1, 1, psi.nymax, psi.nxmax))
        recovered = np.empty_like(image)
        psi.dot(image, coeffs)
        psi.hdot(coeffs, recovered)
        np.testing.assert_array_equal(recovered, image)


def test_synthesis_rejects_an_unpaired_output_sample() -> None:
    # Keep a spare element in the allocation even if the guard regresses.
    buffer = np.zeros(4)
    for kernel in (upsampling_convolution_valid_sf_set, upsampling_convolution_valid_sf):
        with pytest.raises(ValueError, match="even output length"):
            kernel(np.ones(2), np.ones(2), buffer[:3])


# Exercise every unrolled filter length and the generic path. Vary the
# orientation without repeating every case. coif1 has six taps despite its name.
@pytest.mark.parametrize(
    "wavelet,nlevel,shape",
    [
        ("db1", 3, (128, 256)),
        ("db2", 2, (512, 128)),
        ("db3", 2, (128, 256)),
        ("coif1", 2, (512, 128)),
        ("db4", 1, (128, 256)),
        ("db4", 3, (512, 128)),
        ("db5", 3, (128, 256)),
        ("db10", 2, (512, 128)),
    ],
)
def test_wavelet_layout_and_reconstruction(wavelet: str, nlevel: int, shape: tuple[int, int]) -> None:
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
