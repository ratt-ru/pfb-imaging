"""Legacy Kronecker product multiplication for array-shaped inputs."""

import numpy as np


def kron_matvec(op, b):
    """Multiply by a Kronecker product without assembling the full matrix.

    Args:
        op: Square factors in left-to-right Kronecker product order.
        b: Array whose size equals the product of the factor dimensions.

    Returns:
        Product with the C-order flattened input, reshaped to its original shape.
    """
    npix = b.size
    x = b

    for factor in op:
        gd = factor.shape[0]
        ngd = npix // gd
        xmat = np.reshape(x, (gd, ngd))
        zmat = factor.dot(xmat).T
        x = zmat.ravel()
    return x.reshape(b.shape)
