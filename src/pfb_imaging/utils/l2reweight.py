"""Robust (L2) reweighting of the imaging weights from residual visibilities (#432, D72).

Each visibility's imaging weight is multiplied by a Student-t factor

``tau = (dof + 2) / (dof + |r|^2 w_fit) / g(dof)``

where ``r`` is the residual against a transferred model. Its precision
``w_fit = noise_weight * D_min / D`` uses the propagated inverse variance of
one real component of the averaged Stokes visibility. The fit's relative
Briggs taper protects emission on scales down-weighted during deconvolution.
For a natural or unknown fit the taper is one.

For independent circular Gaussian hand noise, the untapered statistic
``|r|^2 * noise_weight`` follows a chi-square distribution with two degrees of
freedom. Dividing by ``g(dof)`` makes tau average one in that case.
"""

from typing import Any, NamedTuple

import numpy as np
from numba import njit
from scipy.special import exp1

# a sample is reported as down-weighted below this tau. tau averages 1 over clean
# data, so the weight it keeps says little; how many samples it suppresses does
L2_DOWN = 0.5
FIT_WEIGHTINGS = ("natural", "briggs")


class L2Config(NamedTuple):
    """The run's L2 options and the weighting the transferred model was fitted with.

    Attributes:
        dof: Student-t degrees of freedom of the complex residuals.
        fit_weighting: ``"natural"``, ``"briggs"`` or ``"unknown"``.
        fit_robustness: Briggs robustness the model was fitted with; ``None``
            unless ``fit_weighting`` is ``"briggs"`` (no taper correction).
        fit_density: What that fit's Briggs density summed (``"counts"`` or ``"weights"``).
    """

    dof: float
    fit_weighting: str = "unknown"
    fit_robustness: float | None = None
    fit_density: str = "counts"


def l2_config(dof: float, mds_attrs: dict[str, Any] | None = None) -> L2Config:
    """A validated ``L2Config``, with the fit weighting read from a ``.mds``'s attrs.

    A ``.mds`` records the weighting its model was fitted with as ``weighting``
    (``"natural"`` or ``"briggs"``), ``robustness`` and ``weight_density``
    (landmanbester/pfb-model-spec#57). A robustness above 2 is natural weighting,
    as for the imager's own option. The legacy rules fill the gaps: a robustness
    with no ``weighting`` is Briggs, and Briggs with no ``weight_density`` summed
    the weights, as every imager before #436 did.

    Args:
        dof: Student-t degrees of freedom (``> 0`` and finite).
        mds_attrs: The transferred ``.mds``'s attrs; ``None`` or no ``weighting``
            means the fit weighting is unknown.

    Returns:
        The configuration.

    Raises:
        ValueError: on a non-positive or non-finite ``dof``, or a recorded
            weighting this module does not know.
    """
    if not (dof > 0 and np.isfinite(dof)):
        raise ValueError(f"l2_reweight_dof must be positive and finite, got {dof}")
    attrs = mds_attrs or {}
    weighting = attrs.get("weighting")
    if weighting is None and attrs.get("robustness") is not None:
        weighting = "briggs"
    if weighting is not None and weighting not in FIT_WEIGHTINGS:
        raise ValueError(f"The model's weighting must be one of {FIT_WEIGHTINGS}, got {weighting!r}")
    if weighting is None:
        return L2Config(float(dof))
    if weighting == "natural" or float(attrs["robustness"]) > 2:
        return L2Config(float(dof), "natural")
    return L2Config(float(dof), "briggs", float(attrs["robustness"]), str(attrs.get("weight_density", "weights")))


def gauss_mean_tau(dof: float) -> float:
    """``E[(dof + 2) / (dof + y)]`` for ``y`` chi-square with two degrees of freedom.

    Equals ``(dof + 2) / 2 * exp(z) E1(z)`` with ``z = dof / 2``; dividing tau by it
    makes tau average 1 over Gaussian noise.

    Args:
        dof: Positive Student-t degrees of freedom.

    Returns:
        Mean unnormalised L2 factor for a complex Gaussian residual.
    """
    z = dof / 2
    if z < 600:  # neither factor over- or underflows
        ez = float(np.exp(z) * exp1(z))
    else:  # asymptotic series, relative error ~ 24 / z**4 < 2e-10
        iz = 1 / z
        ez = iz * (1 - iz * (1 - iz * (2 - 6 * iz)))
    return (dof + 2) / 2 * ez


@njit(nogil=True, cache=True)
def _apply_tau(
    mask: np.ndarray,
    noise_sigma: np.ndarray,
    rvis: np.ndarray,
    dof: float,
    norm: float,
    wimg: np.ndarray,
    fit_taper: np.ndarray | None,
) -> float:
    """Apply the normalized Student-t factor to eligible imaging weights in place.

    Args:
        mask: Non-zero for unflagged samples.
        noise_sigma: Per-component thermal standard deviation of each visibility.
        rvis: Complex residuals with the same shape as the mask.
        dof: Student-t degrees of freedom.
        norm: Reciprocal of the Gaussian mean of the unnormalized factor.
        wimg: Imaging weights to update.
        fit_taper: Relative Briggs taper per sample, or None for unit taper.

    Returns:
        Fraction of reweighted samples whose factor is below L2_DOWN, or zero
        when no sample was reweighted.
    """
    nsamp = 0
    ndown = 0
    for r in range(mask.shape[0]):
        for f in range(mask.shape[1]):
            sigma = np.float64(noise_sigma[r, f])
            if not mask[r, f] or not sigma > 0 or not wimg[r, f] > 0:
                continue
            v = rvis[r, f]
            x = (np.float64(v.real) / sigma) ** 2 + (np.float64(v.imag) / sigma) ** 2
            if fit_taper is not None:
                x *= fit_taper[r, f]
            if not (np.isfinite(x) and x > 0):
                continue
            tau = norm * (dof + 2) / (dof + x)
            wimg[r, f] *= tau
            nsamp += 1
            if tau < L2_DOWN:
                ndown += 1
    return ndown / nsamp if nsamp else 0.0


def apply_l2(
    mask: np.ndarray,
    noise_sigma: np.ndarray,
    rvis: np.ndarray,
    dof: float,
    wimg: np.ndarray,
    *,
    fit_taper: np.ndarray | None = None,
) -> float:
    """Multiply one Stokes' imaging weights by tau and return the fraction below L2_DOWN.

    Args:
        mask: Non-zero for unflagged samples.
        noise_sigma: Per-component thermal standard deviation after Stokes conversion and averaging.
        rvis: Complex residual visibility per sample.
        dof: Student-t degrees of freedom.
        wimg: Imaging weights updated in place.
        fit_taper: Relative Briggs taper of the fitted model. Omit for a natural fit.

    Returns:
        Fraction of reweighted samples whose factor is below L2_DOWN, or zero
        when no sample was reweighted.
    """
    return _apply_tau(mask, noise_sigma, rvis, float(dof), 1.0 / gauss_mean_tau(dof), wimg, fit_taper)
