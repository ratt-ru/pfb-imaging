"""Convert between linear correlations and Stokes products and select weighting kernels."""

import numba
import numpy as np
from numba import literally, njit, prange
from numba.extending import overload, register_jitable
from rarg_numba_patterns import load_data

try:
    from radiomesh.generated._stokes_expr import CONVERT_FNS
except ImportError as e:  # pragma: no cover
    # This should fail early if the module is not available
    raise ImportError(
        "The radiomesh-generated _stokes_expr module is not available. "
        "Ensure that the full extra is installed and use python 3.11+."
    ) from e


def stokes_to_corr(x, axis=0, poltype="linear"):
    """Convert all four Stokes products to linear-feed correlations.

    Args:
        x: Array ordered I, Q, U, V along the polarisation axis.
        axis: Index of the polarisation axis.
        poltype: Feed basis. Only linear feeds are supported.

    Returns:
        Complex array of the same shape, ordered XX, XY, YX, YY.
        The cross hands are U + iV and U - iV respectively.

    Raises:
        NotImplementedError: The feed basis is not linear.
        ValueError: The polarisation axis does not have length four.
    """
    if poltype.lower() != "linear":
        raise NotImplementedError("Only linear polarisation is implemented")
    if x.shape[axis] != 4:
        raise ValueError(f"Expected 4 polarisation products, got {x.shape[axis]}")
    dirty0 = np.take(x, 0, axis=axis) + np.take(x, 1, axis=axis)
    dirty1 = np.take(x, 2, axis=axis) + 1j * np.take(x, 3, axis=axis)
    dirty2 = np.take(x, 2, axis=axis) - 1j * np.take(x, 3, axis=axis)
    dirty3 = np.take(x, 0, axis=axis) - np.take(x, 1, axis=axis)
    return np.stack((dirty0, dirty1, dirty2, dirty3), axis=axis)


# Make every generated expression function callable from nopython code.
# register_jitable returns the original plain function, so CONVERT_FNS
# values stay plain module-level functions: capturing them in an @overload
# impl closure keeps numba's cache key stable across processes (issue #273
# in pfb-imaging) — never replace these with njit dispatchers.
for _fn in set(CONVERT_FNS.values()):
    register_jitable(inline="always")(_fn)


def stokes_expr_funcs(product, pol, nc, wgt_mode, jones_ndim):
    """Select radiomesh per-Stokes expression functions for weight_data.

    Args:
        product: Stokes product string, subset of "IQUV" (any order).
        pol: Polarisation type, "linear" or "circular".
        nc: Number of correlations as a string, "2" or "4".
        wgt_mode: Weighting mode, "l2" or "minvar".
        jones_ndim: 5 for scalar or diagonal jones, 6 for full 2x2 jones (weight_data's layout).

    Returns:
        The pair ``(vis_fns, wgt_fns)`` of equal-length function tuples
        ordered I, Q, U, V. Diagonal functions take
        (x00, x01, x10, x11, jp00, jp11, jq00, jq11); full-jones functions
        take (x00, x01, x10, x11, jp00, jp01, jp10, jp11, jq00, jq01, jq10, jq11).

    Raises:
        ValueError: For invalid product/pol/nc/mode/ndim combinations.
        NotImplementedError: For minvar with full 2x2 jones.
    """
    if pol not in ("linear", "circular"):
        raise ValueError(f"Unknown polarisation type {pol}")
    if nc not in ("1", "2", "4"):
        raise ValueError(f"Unsupported number of correlations {nc}")
    if wgt_mode not in ("l2", "minvar"):
        raise ValueError(f"Unknown weighting mode {wgt_mode}")

    # this ensures that outputs are always ordered as [I, Q, U, V]
    stokes = []
    if "I" in product:
        stokes.append("I")
    if "Q" in product:
        if pol == "circular" and nc == "2":
            raise ValueError("Q is not available in circular polarisation with 2 correlations")
        stokes.append("Q")
    if "U" in product:
        if nc == "2":
            raise ValueError(f"U is not available in {pol} polarisation with 2 correlations")
        stokes.append("U")
    if "V" in product:
        if pol == "linear" and nc == "2":
            raise ValueError("V is not available in linear polarisation with 2 correlations")
        stokes.append("V")
    remprod = product.strip("IQUV")
    if len(remprod):
        raise ValueError(f"Unknown polarisation product {remprod}")

    polu = pol.upper()
    if jones_ndim == 6:
        if wgt_mode == "minvar":
            raise NotImplementedError("Minvar weighting not yet implemented for full-Stokes")
        if nc != "4":
            raise ValueError("Full 2x2 jones mode requires 4 correlation data")
        wkey, jmode = "WEIGHT", "JONES"
    elif jones_ndim == 5:
        if nc not in ("2", "4"):
            raise ValueError(
                f"Selected product is only available from 2 or 4 correlation data while you have ncorr={nc}."
            )
        wkey = "WEIGHT_MINVAR" if wgt_mode == "minvar" else "WEIGHT"
        jmode = "DIAGJONES"
    else:
        raise ValueError("Jones term has incorrect number of dimensions")

    vis_fns = tuple(CONVERT_FNS[("VIS", polu, jmode, s)] for s in stokes)
    wgt_fns = tuple(CONVERT_FNS[(wkey, polu, jmode, s)] for s in stokes)
    return vis_fns, wgt_fns


def as_contiguous_readonly_view(a):
    """Return a C-contiguous read-only view, copying only non-contiguous inputs.

    weight_data never mutates its inputs, and numba specialises on each
    array's layout and writeable flag: normalising here means one compiled
    signature per dtype configuration instead of one per readonly/layout
    permutation of the array arguments.

    Args:
        a: Input array. Its own writeable flag is unchanged.
    """
    a = np.ascontiguousarray(a)
    v = a.view()
    v.flags.writeable = False
    return v


@register_jitable(inline="always")
def _corr2_to_full_vis(v):
    # unsampled cross-hand visibilities are zero (legacy stokes_funcs convention)
    return v[0], 0j, 0j, v[1]


@register_jitable(inline="always")
def _corr2_to_full_wgt(w):
    # unsampled cross-hand weights are unity (legacy stokes_funcs convention)
    return w[0], 1.0, 1.0, w[1]


@register_jitable(inline="always")
def _corr4_passthrough(x):
    return x[0], x[1], x[2], x[3]


def weight_data(
    data: np.ndarray,
    weight: np.ndarray,
    flag: np.ndarray,
    jones: np.ndarray,
    ant1: np.ndarray,
    ant2: np.ndarray,
    pol: str,
    product: str,
    nc: str,
    wgt_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Stokes visibilities and weights from correlations, on the MSv4 (time, baseline) grid.

    Everything is indexed the way xarray-ms opens a measurement set, so there is
    no row axis and no row -> time mapping: gain time ``t`` and channel ``c`` are
    the data's own.

    Args:
        data: ``(time, baseline, chan, corr)`` complex visibilities.
        weight: ``(time, baseline, chan, corr)`` weights.
        flag: ``(time, baseline, chan, corr)`` bool; a sample flagged in any
            correlation is skipped.
        jones: gains in QuartiCal's native order,
            ``(time, chan, ant, dir, corr)`` with ``corr`` 1 (scalar) or 2
            (diagonal), or ``(time, chan, ant, dir, 2, 2)`` full Jones. The time
            and channel axes are the data's, or length one (broadcast). There
            is exactly one direction.
        ant1: ``(baseline,)`` antenna indices into the jones antenna axis.
        ant2: as ``ant1``.
        pol: ``"linear"`` or ``"circular"``.
        product: Stokes product, a subset of ``"IQUV"``.
        nc: number of correlations as a string, ``"2"`` or ``"4"``.
        wgt_mode: ``"l2"`` or ``"minvar"``.

    Returns:
        ``(vis, wgt)``, each ``(stokes, time, baseline, chan)`` so that
        ``(stokes, row, chan)`` is a free reshape for ducc. Flagged samples are zero.

    Raises:
        ValueError: if a gain time/channel axis is neither length one nor the
            data's length, the jones has other than one direction, or its
            correlation axes are not 1, 2 or 2x2.
    """
    # the kernel indexes gain time/channel as 0 or the data's own index: guard its bounds
    if jones.shape[0] not in (1, data.shape[0]) or jones.shape[1] not in (1, data.shape[2]):
        raise ValueError("jones (time, chan) axes must each be length 1 or match the data's (time, chan)")
    # also catches a (time, chan, ant, 2, 2) full Jones with no direction axis,
    # which would otherwise be read as a two-direction diagonal one
    if jones.shape[3] != 1:
        raise ValueError("jones must have exactly one direction: (time, chan, ant, 1, corr) or (..., 1, 2, 2)")
    if jones.ndim == 5 and jones.shape[4] not in (1, 2):
        raise ValueError("a diagonal jones must have 1 or 2 correlations")
    if jones.ndim == 6 and (jones.shape[4] != 2 or jones.shape[5] != 2):
        raise ValueError("a full jones must be 2x2 in its last two axes")
    # Normalise once at the Python entry point so read-only Ray inputs and
    # writable local arrays use the same compiled signature (D17).
    return _weight_data(
        as_contiguous_readonly_view(data),
        as_contiguous_readonly_view(weight),
        as_contiguous_readonly_view(flag),
        as_contiguous_readonly_view(jones),
        as_contiguous_readonly_view(ant1),
        as_contiguous_readonly_view(ant2),
        pol,
        product,
        nc,
        wgt_mode,
    )


@njit(nogil=True, cache=True)
def _weight_data(data, weight, flag, jones, ant1, ant2, pol, product, nc, wgt_mode):
    return _weight_data_impl(
        data, weight, flag, jones, ant1, ant2, literally(pol), literally(product), literally(nc), literally(wgt_mode)
    )


def _weight_data_impl(data, weight, flag, jones, ant1, ant2, pol, product, nc, wgt_mode):
    raise NotImplementedError


@overload(
    _weight_data_impl,
    prefer_literal=True,
    jit_options={"nogil": True, "cache": True, "error_model": "numpy", "parallel": True},
)
def _nb_weight_data_impl(data, weight, flag, jones, ant1, ant2, pol, product, nc, wgt_mode):
    try:
        vis_fns, wgt_fns = stokes_expr_funcs(
            product.literal_value, pol.literal_value, nc.literal_value, wgt_mode.literal_value, jones.ndim
        )
    except Exception as e:
        raise numba.core.errors.TypingError(f"Failed in overload resolution: {e}") from e

    ns = len(vis_fns)
    ncorr = int(nc.literal_value)
    if ncorr == 2:
        vext, wext = _corr2_to_full_vis, _corr2_to_full_wgt
    else:
        vext = _corr4_passthrough
        wext = _corr4_passthrough
    vf0, wf0 = vis_fns[0], wgt_fns[0]
    vf1, wf1 = (vis_fns[1], wgt_fns[1]) if ns > 1 else (vis_fns[0], wgt_fns[0])
    vf2, wf2 = (vis_fns[2], wgt_fns[2]) if ns > 2 else (vis_fns[0], wgt_fns[0])
    vf3, wf3 = (vis_fns[3], wgt_fns[3]) if ns > 3 else (vis_fns[0], wgt_fns[0])

    if jones.ndim == 5:  # scalar or diagonal

        def _impl(data, weight, flag, jones, ant1, ant2, pol, product, nc, wgt_mode):
            nt, nbl, nchan, _ = data.shape
            ngt = jones.shape[0]
            ngc = jones.shape[1]
            # a scalar gain is the same in both hands
            c1 = jones.shape[4] - 1
            vis = np.zeros((ns, nt, nbl, nchan), dtype=data.dtype)
            wgt = np.zeros((ns, nt, nbl, nchan), dtype=data.real.dtype)
            for t in prange(nt):
                tg = np.intp(t) if ngt > 1 else np.intp(0)
                for b in range(nbl):
                    p = int(ant1[b])
                    q = int(ant2[b])
                    for c in range(nchan):
                        if flag[t, b, c].any():
                            continue
                        cg = c if ngc > 1 else 0
                        jp00 = jones[tg, cg, p, 0, 0]
                        jp11 = jones[tg, cg, p, 0, c1]
                        jq00 = jones[tg, cg, q, 0, 0]
                        jq11 = jones[tg, cg, q, 0, c1]
                        v00, v01, v10, v11 = vext(load_data(data, (t, b, c), ncorr, 3))
                        w00, w01, w10, w11 = wext(load_data(weight, (t, b, c), ncorr, 3))
                        vis[0, t, b, c] = vf0(v00, v01, v10, v11, jp00, jp11, jq00, jq11)
                        wgt[0, t, b, c] = wf0(w00, w01, w10, w11, jp00, jp11, jq00, jq11)
                        if ns > 1:
                            vis[1, t, b, c] = vf1(v00, v01, v10, v11, jp00, jp11, jq00, jq11)
                            wgt[1, t, b, c] = wf1(w00, w01, w10, w11, jp00, jp11, jq00, jq11)
                        if ns > 2:
                            vis[2, t, b, c] = vf2(v00, v01, v10, v11, jp00, jp11, jq00, jq11)
                            wgt[2, t, b, c] = wf2(w00, w01, w10, w11, jp00, jp11, jq00, jq11)
                        if ns > 3:
                            vis[3, t, b, c] = vf3(v00, v01, v10, v11, jp00, jp11, jq00, jq11)
                            wgt[3, t, b, c] = wf3(w00, w01, w10, w11, jp00, jp11, jq00, jq11)
            return vis, wgt

    else:  # full 2x2

        def _impl(data, weight, flag, jones, ant1, ant2, pol, product, nc, wgt_mode):
            nt, nbl, nchan, _ = data.shape
            ngt = jones.shape[0]
            ngc = jones.shape[1]
            vis = np.zeros((ns, nt, nbl, nchan), dtype=data.dtype)
            wgt = np.zeros((ns, nt, nbl, nchan), dtype=data.real.dtype)
            for t in prange(nt):
                tg = np.intp(t) if ngt > 1 else np.intp(0)
                for b in range(nbl):
                    p = int(ant1[b])
                    q = int(ant2[b])
                    for c in range(nchan):
                        if flag[t, b, c].any():
                            continue
                        cg = c if ngc > 1 else 0
                        jp00 = jones[tg, cg, p, 0, 0, 0]
                        jp01 = jones[tg, cg, p, 0, 0, 1]
                        jp10 = jones[tg, cg, p, 0, 1, 0]
                        jp11 = jones[tg, cg, p, 0, 1, 1]
                        jq00 = jones[tg, cg, q, 0, 0, 0]
                        jq01 = jones[tg, cg, q, 0, 0, 1]
                        jq10 = jones[tg, cg, q, 0, 1, 0]
                        jq11 = jones[tg, cg, q, 0, 1, 1]
                        v00, v01, v10, v11 = vext(load_data(data, (t, b, c), ncorr, 3))
                        w00, w01, w10, w11 = wext(load_data(weight, (t, b, c), ncorr, 3))
                        vis[0, t, b, c] = vf0(v00, v01, v10, v11, jp00, jp01, jp10, jp11, jq00, jq01, jq10, jq11)
                        wgt[0, t, b, c] = wf0(w00, w01, w10, w11, jp00, jp01, jp10, jp11, jq00, jq01, jq10, jq11)
                        if ns > 1:
                            vis[1, t, b, c] = vf1(v00, v01, v10, v11, jp00, jp01, jp10, jp11, jq00, jq01, jq10, jq11)
                            wgt[1, t, b, c] = wf1(w00, w01, w10, w11, jp00, jp01, jp10, jp11, jq00, jq01, jq10, jq11)
                        if ns > 2:
                            vis[2, t, b, c] = vf2(v00, v01, v10, v11, jp00, jp01, jp10, jp11, jq00, jq01, jq10, jq11)
                            wgt[2, t, b, c] = wf2(w00, w01, w10, w11, jp00, jp01, jp10, jp11, jq00, jq01, jq10, jq11)
                        if ns > 3:
                            vis[3, t, b, c] = vf3(v00, v01, v10, v11, jp00, jp01, jp10, jp11, jq00, jq01, jq10, jq11)
                            wgt[3, t, b, c] = wf3(w00, w01, w10, w11, jp00, jp01, jp10, jp11, jq00, jq01, jq10, jq11)
            return vis, wgt

    return _impl
