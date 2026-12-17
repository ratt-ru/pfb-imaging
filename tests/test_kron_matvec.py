import numpy as np

from pfb_imaging.utils.misc import kron_matvec


def test_kron_matvec_preserves_shape_and_factor_order() -> None:
    rng = np.random.default_rng(42)
    shape = (2, 3, 4)
    a, b, c = (rng.normal(size=(n, n)) for n in shape)
    x = rng.normal(size=shape)
    expected = np.kron(np.kron(a, b), c) @ x.ravel()
    np.testing.assert_allclose(kron_matvec((a, b, c), x), expected.reshape(shape))
