"""Robust (L2) reweighting of the imaging weights from residual visibilities (#432, D72).

Each visibility's imaging weight is multiplied by a Student-t factor

    tau = (dof + 2) / (dof + |r|^2 w_fit) / g(dof)

where ``r`` is its residual against a transferred model and ``w_fit`` the weight
the model was fitted with: ``w_nat * D_min / D``, with ``D`` the Briggs divisor of
its uv cell rebuilt with the robustness the model was fitted at, and ``D_min``
the smallest divisor over the occupied cells. A deconvolution under robust
weighting under-fits the over-sampled scales it tapered, so the residual there
holds unmodelled sky; measuring it against the fit's own weights keeps that sky.
The cost is that true outliers on those scales are cut more slowly. A model fitted
with natural weights, or whose weighting is unknown, uses ``w_fit = w_nat``.

The noise calibration applies to the averaged Stokes visibility. For independent,
equal-noise parallel hands with unit gains, inverse complex noise power in the MS
and minvar Stokes I weighting give ``1 / w_nat`` equal to the variance of each
component of Stokes I. Other imaging weights need their own calibration for
``|r|^2 w_nat`` to follow a chi-square distribution with two degrees of freedom under noise.
``g(dof)`` is tau's mean over that noise, so clean data average 1 and the weights
keep their absolute scale. The density of robust weighting never sees ``tau``.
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
    """
    z = dof / 2
    if z < 600:  # neither factor over- or underflows
        ez = float(np.exp(z) * exp1(z))
    else:  # asymptotic series, relative error ~ 24 / z**4 < 2e-10
        iz = 1 / z
        ez = iz * (1 - iz * (1 - iz * (2 - 6 * iz)))
    return (dof + 2) / 2 * ez


@njit(nogil=True, cache=True)
def _apply_tau(mask, wfit, rvis, wfit_scale, dof, norm, wimg):
    """Multiply ``wimg`` by tau in place; return the samples reweighted and those with tau below ``L2_DOWN``.

    ``wfit`` may be ``wimg`` itself: each sample's ``wfit`` is read before its
    ``wimg`` is written.
    """
    nsamp = 0
    ndown = 0
    nrow, nchan = mask.shape
    for r in range(nrow):
        for f in range(nchan):
            w = wfit[r, f]
            if not mask[r, f] or not w > 0:
                continue
            v = rvis[r, f]
            x = (v.real * v.real + v.imag * v.imag) * w * wfit_scale
            # an exact zero is not noise (nothing was subtracted from nothing)
            if not (np.isfinite(x) and x > 0):
                continue
            tau = norm * (dof + 2) / (dof + x)
            wimg[r, f] *= tau
            nsamp += 1
            if tau < L2_DOWN:
                ndown += 1
    return nsamp, ndown


def apply_l2(
    mask: np.ndarray, wfit: np.ndarray, rvis: np.ndarray, wfit_scale: float, dof: float, wimg: np.ndarray
) -> float:
    """Multiply one Stokes' imaging weights ``wimg`` by tau in place.

    Masked samples, non-positive ``wfit`` and zero or non-finite residuals keep
    their weights.

    Args:
        mask: ``(row, chan)``, non-zero where unflagged.
        wfit: ``(row, chan)`` weights the model was fitted with, up to ``wfit_scale``;
            may be ``wimg`` itself.
        rvis: ``(row, chan)`` residual visibilities.
        wfit_scale: Multiplies ``wfit``: the fit's smallest Briggs divisor ``D_min``
            when ``wfit = w_nat / D``, else 1.
        dof: Student-t degrees of freedom.
        wimg: ``(row, chan)`` imaging weights, updated in place.

    Returns:
        The fraction of the reweighted samples down-weighted below ``L2_DOWN``.
    """
    nsamp, ndown = _apply_tau(mask, wfit, rvis, float(wfit_scale), float(dof), 1.0 / gauss_mean_tau(dof), wimg)
    return ndown / nsamp if nsamp else 0.0
