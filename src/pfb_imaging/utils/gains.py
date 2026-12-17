"""Match direction-independent QuartiCal gains to MSv4 visibility samples.

Use :func:`resolve_gain_terms` to pair local gain terms with Measurement Sets
in input order. Check each node with :func:`node_gain_grid` before reading
the required region with :func:`read_jones`.

A term such as ``gains.qc/NET`` contains numbered Zarr groups such as
``NET_0``. Channel coverage, field and scan metadata and time overlap
identify one group. Solutions must match the requested grid within one
millisecond in time and a relative tolerance of one part per million in
frequency. Single solutions broadcast along their axis.
"""

import hashlib
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr
from rarg_python_patterns.multiton import Multiton

from pfb_imaging.utils.coordinates import to_mjd_time
from pfb_imaging.utils.naming import glob_uris

# seconds; QuartiCal times are MJD seconds read from TIME
TIME_TOLERANCE = 1e-3
FREQ_RTOL = 1e-6


@dataclass(frozen=True)
class NodeGains:
    """Gain solutions and flags in the requested antenna order.

    Attributes:
        jones: Complex gains with shape ``(time, frequency, antenna, 1, n)``
            for scalar or diagonal gains (n = 1 or 2), or
            ``(time, frequency, antenna, 1, 2, 2)`` for full Jones matrices.
            A singleton time or frequency axis broadcasts.
        flags: Boolean array with shape ``(time, frequency, antenna)``.
            True marks a flagged, non-finite or missing solution.
    """

    jones: np.ndarray
    flags: np.ndarray


def gain_terms(specs: Sequence[str | Path], nms: int) -> list[str]:
    """Expand local QuartiCal gain specifications in input order.

    Args:
        specs: Term paths or glob patterns, using either spelling accepted by :func:`term_path`.
        nms: Number of Measurement Sets to match.

    Returns:
        One absolute path per Measurement Set. Unmatched patterns pass
        through as paths so the caller can report missing terms.

    Raises:
        ValueError: If the expanded count differs from ``nms``.
    """
    terms = []
    for spec in specs:
        name = term_path(str(spec))
        terms.extend(glob_uris(name) or [name])
    if len(terms) != nms:
        raise ValueError(f"Need one gain table per MS: got {len(terms)} for {nms} MSs")
    return [os.path.abspath(name.removeprefix("file://")) for name in terms]


def gain_revision(term: str) -> str:
    """Fingerprint a local gain term for cache invalidation.

    Args:
        term: Path to the gain term directory.

    Returns:
        Hexadecimal SHA-256 digest of relative file names, sizes, modification
        times and status change times. File contents are never read.

    Raises:
        FileNotFoundError: If the directory is missing.
    """
    if not os.path.isdir(term):
        raise FileNotFoundError(f"No gain term at {term}")
    digest = hashlib.sha256()
    for root, dirs, files in os.walk(term):
        dirs.sort()
        for name in sorted(files):
            path = os.path.join(root, name)
            st = os.stat(path)
            digest.update(os.fsencode(os.path.relpath(path, term)) + b"\0")
            digest.update(f"{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}\n".encode())
    return digest.hexdigest()


def resolve_gain_terms(specs: Sequence[str | Path], nms: int) -> tuple[list[str], list[str]]:
    """Pair gain terms with Measurement Sets and fingerprint each distinct directory once.

    Args:
        specs: Local term paths or patterns in Measurement Set order.
        nms: Number of Measurement Sets.

    Returns:
        Two parallel lists of absolute paths and revisions. Paths resolving
        to the same directory share a revision.

    Raises:
        ValueError: If the expanded term count differs from ``nms``.
        FileNotFoundError: If a term directory is missing.
    """
    terms = gain_terms(specs, nms)
    paths = [os.path.realpath(term) for term in terms]
    revisions = {path: gain_revision(path) for path in dict.fromkeys(paths)}
    return terms, [revisions[path] for path in paths]


def gain_arithmetic_warning(left: str, right: str, operator: str) -> str:
    """Explain the order of visibility arithmetic and gain correction.

    Args:
        left: Primary visibility column.
        right: Second observed-frame column.
        operator: Addition (``+``) or subtraction (``-``).

    Returns:
        Warning text explaining that arithmetic precedes gain correction.
    """
    if operator == "+":
        return f"--data-column {left}+{right} adds {right} in the observed frame before gain correction."
    return (
        f"--data-column {left}-{right} subtracts {right} in the observed frame before gain correction. "
        f"To subtract an uncorrupted model prediction, use --data-column {left} --model-column {right}."
    )


def read_jones(
    flags: np.ndarray,
    gain_spec: str | None,
    scan_name: str,
    times: np.ndarray,
    freq: np.ndarray,
    antenna_names: np.ndarray,
    ant1: np.ndarray,
    ant2: np.ndarray,
    field_name: str,
    complex_type: type,
    revision: str | None = None,
) -> np.ndarray:
    """Read antenna gains and mark affected visibility samples in place.

    If either antenna has a missing, flagged or invalid solution, all
    correlations on that baseline are flagged. Invalid solutions are
    replaced with the identity before downstream inversion at imaging precision.

    Args:
        flags: Writable flags in time, baseline, channel, correlation order.
            Existing flags are preserved.
        gain_spec: Local gain term or ``None`` for unit gains.
        scan_name: Scan name of the visibility node.
        times: Selected timestamps in Unix seconds.
        freq: Selected channel frequencies in Hz.
        antenna_names: Antenna names in the order used by the baseline indices.
        ant1: First antenna index per baseline.
        ant2: Second antenna index per baseline.
        field_name: Field name of the visibility node.
        complex_type: Complex dtype for the returned gains and singularity check.
        revision: Optional :func:`gain_revision` for the process-local metadata cache.

    Returns:
        Jones array in :class:`NodeGains` order. Without a term the result
        has two unit diagonal entries and singleton time and frequency axes.

    Raises:
        FileNotFoundError: If the term directory is missing.
        ValueError: If the gain term is incompatible with the node.
    """
    if gain_spec is None:
        return np.ones((1, 1, len(antenna_names), 1, 2), dtype=complex_type)

    gains = load_node_gains(gain_spec, scan_name, times, freq, antenna_names, field_name=field_name, revision=revision)
    jones = gains.jones.astype(complex_type, copy=False)
    # Evaluate singularity at imaging precision. Replace invalid matrices before inversion.
    if jones.ndim == 6:
        matrix = jones[..., 0, :, :]
        scale = np.max(np.abs(matrix), axis=(-2, -1))
        with np.errstate(invalid="ignore", divide="ignore"):
            norm = matrix / scale[..., None, None]
        det = norm[..., 0, 0] * norm[..., 1, 1] - norm[..., 0, 1] * norm[..., 1, 0]
        invalid = ~np.isfinite(det) | (np.abs(det) <= np.finfo(complex_type).eps)
        identity = np.eye(2, dtype=complex_type)
    else:
        diagonal = jones[..., 0, :]
        invalid = (diagonal == 0).any(axis=-1) | ~np.isfinite(diagonal).all(axis=-1)
        identity = 1
    invalid |= gains.flags
    jones[invalid] = identity
    flags |= (invalid[:, :, ant1] | invalid[:, :, ant2]).transpose(0, 2, 1)[..., None]
    return jones


def subtract_gained_model(
    data: np.ndarray, model: np.ndarray, flags: np.ndarray, jones: np.ndarray, ant1: np.ndarray, ant2: np.ndarray
) -> np.ndarray:
    """Apply antenna gains to a sky model and subtract it from observed correlations.

    For antennas p and q the prediction is ``J_p M J_q^H``. Discard flagged
    samples in the result. The unit-gain shortcut subtracts every sample,
    while the calibration kernel returns zeros for all correlations at a
    given row and channel if any correlation there is flagged.

    Args:
        data: Observed visibilities in time, baseline, channel, correlation order.
        model: Sky model in the same shape and correlation order as the data.
        flags: Sample flags with the data shape.
        jones: Gains from :func:`read_jones`, broadcastable over time and frequency.
        ant1: First antenna index per baseline.
        ant2: Second antenna index per baseline.

    Returns:
        Residual visibilities with the shape and dtype of the data.

    Raises:
        ValueError: If model and data shapes differ or full Jones matrices
            are supplied for only two correlations.
    """
    if model.shape != data.shape:
        raise ValueError(f"Model column has shape {model.shape}; expected data shape {data.shape}")
    if jones.ndim == 5 and jones.shape[:2] == (1, 1) and (jones == 1).all():
        return np.subtract(data, model, dtype=data.dtype)

    # Deferred: only gain-corrected model subtraction needs the Africanus calibration kernels.
    from africanus.calibration.utils import residual_vis

    nt, nb, nf, nc = data.shape
    if nc == 2 and jones.ndim == 6:
        raise ValueError("Full Jones model subtraction requires all four correlations")
    corr_shape = (2, 2) if nc == 4 else (2,)
    row_shape = (nt * nb, nf, *corr_shape)
    gain_shape = (2,) if jones.ndim == 5 else (2, 2)
    gains = np.broadcast_to(jones, (nt, nf, jones.shape[2], 1, *gain_shape)).swapaxes(1, 2)
    residual = residual_vis(
        np.arange(nt) * nb,
        np.full(nt, nb),
        np.tile(ant1, nt),
        np.tile(ant2, nt),
        gains,
        data.reshape(row_shape),
        flags.reshape(row_shape),
        model.reshape(nt * nb, nf, 1, *corr_shape),
    )
    return residual.reshape(data.shape)


def term_path(spec: str) -> str:
    """Normalize a QuartiCal term specification.

    Args:
        spec: A term path such as ``gains.qc/NET`` or ``gains.qc::NET``.

    Returns:
        The slash-separated path with trailing slashes removed.
    """
    spec = str(spec).rstrip("/")
    if "::" in spec:
        root, term = spec.rsplit("::", 1)
        return f"{root.rstrip('/')}/{term}"
    return spec


def open_term(path: str, revision: str | None = None) -> tuple[xr.Dataset, ...]:
    """Open the numbered Zarr groups of a local QuartiCal gain term.

    Args:
        path: Local term directory such as ``gains.qc/NET``.
        revision: Optional cache key used when this function is called
            through a Multiton. Direct calls always open the groups.

    Returns:
        Lazily opened datasets ordered by numeric group suffix.

    Raises:
        FileNotFoundError: If the term directory is missing.
        ValueError: If the directory contains no numbered term groups or
            their Zarr metadata is incompatible with xarray.
    """
    if not os.path.isdir(path):
        raise FileNotFoundError(f"No gain term at {path}")
    term = os.path.basename(path)
    names = sorted(
        (n for n in os.listdir(path) if n.startswith(f"{term}_") and n.removeprefix(f"{term}_").isdigit()),
        key=lambda n: int(n.removeprefix(f"{term}_")),
    )
    if not names:
        raise ValueError(f"{path} holds no {term}_<n> groups -- is this a QuartiCal gain term?")
    try:
        return tuple(xr.open_zarr(os.path.join(path, n), chunks=None, consolidated=False) for n in names)
    except KeyError as e:
        # older dask-ms wrote no _ARRAY_DIMENSIONS, which xarray needs to name the axes
        raise ValueError(
            f"{path} is not readable as plain zarr ({e}); it was probably written by an older "
            "dask-ms. Rewrite it with a current QuartiCal."
        ) from e
    except ValueError as e:
        # zarr 3 cannot read dask-ms object-dtype (|O, json2 codec) columns; QuartiCal
        # casts its string columns to fixed-width unicode, so only a foreign table hits this
        raise ValueError(
            f"{path} is not readable as plain zarr ({e}); it holds object-dtype columns, which "
            "zarr 3 cannot read. Rewrite it with a current QuartiCal."
        ) from e


def load_node_gains(
    spec: str,
    scan_name: str,
    times_unix: np.ndarray,
    freqs: np.ndarray,
    antenna_names: Sequence[str],
    field_name: str | None = None,
    revision: str | None = None,
) -> NodeGains:
    """Read gain solutions for the selected times, frequencies and antennas.

    Args:
        spec: Local gain term, ``gains.qc/NET`` or ``gains.qc::NET``.
        scan_name: Scan name, the scan number as a string on MSv2-backed trees.
        times_unix: Requested times in Unix seconds.
        freqs: Requested channel frequencies in Hz.
        antenna_names: Antenna names in the order used by the baseline indices.
        field_name: Optional field name to match against stored field metadata.
        revision: Optional :func:`gain_revision` for the process-local metadata cache.

    Returns:
        Gains and flags in the requested order. Missing antennas receive
        flagged identity gains. Use :func:`read_jones` to check singularity
        and propagate flags to baselines.

    Raises:
        FileNotFoundError: If the term directory is missing.
        ValueError: If the term is incompatible, a unique partition cannot
            be selected, the grids disagree or no antenna name matches.
    """
    ds, tsel, fsel = _resolve(spec, scan_name, field_name, times_unix, freqs, revision)
    position = _antenna_positions(spec, ds, antenna_names)

    jones = _read_region(ds.gains, tsel, fsel, ("gain_time", "gain_freq", "antenna", "correlation"))
    jones = jones.astype(np.complex128)
    gflags = _read_region(ds.gain_flags, tsel, fsel, ("gain_time", "gain_freq", "antenna"))
    # int8 from QuartiCal, float from some writers; NaN is not a solution, nor is a non-finite gain
    flags = (gflags != 0) | ~np.isfinite(gflags) | ~np.isfinite(jones).all(axis=-1)

    ncorr = jones.shape[-1]
    if ncorr not in (1, 2, 4):
        raise ValueError(f"{spec} has {ncorr} gain correlations; expected 1, 2 or 4")
    full = ncorr == 4

    identity = np.array([1, 0, 0, 1] if full else [1] * ncorr, dtype=np.complex128)
    nt, nf = jones.shape[:2]
    out_j = np.broadcast_to(identity, (nt, nf, len(antenna_names), identity.size)).copy()
    out_f = np.ones((nt, nf, len(antenna_names)), dtype=bool)
    for a, name in enumerate(antenna_names):
        k = position.get(str(name))
        if k is not None:
            out_j[:, :, a] = jones[:, :, k]
            out_f[:, :, a] = flags[:, :, k]
    # the single direction axis weight_data expects, and 2x2 for a full Jones
    out_j = out_j.reshape((nt, nf, len(antenna_names), 1) + ((2, 2) if full else (ncorr,)))
    return NodeGains(jones=out_j, flags=out_f)


@dataclass(frozen=True)
class GainGrid:
    """Dimensions of a gain partition for memory planning.

    Attributes:
        ntime: Number of solution times in the entire partition.
        nfreq: Number of solution frequencies in the entire partition.
        nant: Larger of the partition and requested antenna counts.
        missing: Requested antenna names absent from the partition, in input order.
    """

    ntime: int
    nfreq: int
    nant: int
    missing: tuple[str, ...]


def node_gain_grid(
    spec: str,
    scan_name: str,
    times_unix: np.ndarray,
    freqs: np.ndarray,
    field_name: str | None = None,
    antenna_names: Sequence[str] | None = None,
    *,
    wgt_mode: str | None = None,
    ncorr: int | None = None,
    revision: str | None = None,
) -> GainGrid:
    """Check a gain term against a visibility node without reading solution values.

    This uses the same selection and alignment as :func:`load_node_gains`.
    Full Jones gains require four data correlations and the ``l2`` Stokes weight mode.

    Args:
        spec: Local gain term, ``gains.qc/NET`` or ``gains.qc::NET``.
        scan_name: Scan name of the visibility node.
        times_unix: Selected times in Unix seconds.
        freqs: Selected channel frequencies in Hz.
        field_name: Optional field name for partition selection.
        antenna_names: Requested antenna names. Omit to skip antenna matching.
        wgt_mode: Imaging weight mode to check against full Jones gains.
        ncorr: Number of data correlations to check against full Jones gains.
        revision: Optional :func:`gain_revision` for the process-local metadata cache.

    Returns:
        Dimensions for sizing gain arrays and the names of absent antennas.

    Raises:
        FileNotFoundError: If the term directory is missing.
        ValueError: If partition selection, grid alignment, antenna matching
            or compatibility checks fail.
    """
    ds, _, _ = _resolve(spec, scan_name, field_name, times_unix, freqs, revision)
    ngcorr = ds.sizes["correlation"]
    if ngcorr not in (1, 2, 4):
        raise ValueError(f"{spec} has {ngcorr} gain correlations; expected 1, 2 or 4")
    if ngcorr == 4 and (ncorr == 2 or wgt_mode == "minvar"):
        raise ValueError("Full Jones gains require four data correlations and --wgt-mode l2")
    missing = ()
    nant = ds.sizes["antenna"]
    if antenna_names is not None:
        position = _antenna_positions(spec, ds, antenna_names)
        missing = tuple(str(n) for n in antenna_names if str(n) not in position)
        nant = max(nant, len(antenna_names))
    return GainGrid(ds.sizes["gain_time"], ds.sizes["gain_freq"], nant, missing)


def check_node_grid(
    spec: str,
    scan_name: str,
    times_unix: np.ndarray,
    freqs: np.ndarray,
    field_name: str | None = None,
    antenna_names: Sequence[str] | None = None,
) -> list[str]:
    """Check gain coverage and identify antennas whose data will be flagged.

    Args:
        spec: Local gain term as accepted by :func:`term_path`.
        scan_name: Scan name of the visibility node.
        times_unix: Selected times in Unix seconds.
        freqs: Selected channel frequencies in Hz.
        field_name: Optional field name for partition selection.
        antenna_names: Requested antenna names. Omit to skip antenna matching.

    Returns:
        Missing antenna names in input order, or an empty list if none are
        missing or antenna matching was skipped.

    Raises:
        FileNotFoundError: If the term directory is missing.
        ValueError: If :func:`node_gain_grid` cannot match the node and term.
    """
    return list(node_gain_grid(spec, scan_name, times_unix, freqs, field_name, antenna_names).missing)


def _antenna_positions(spec: str, ds: xr.Dataset, antenna_names: Sequence[str]) -> dict[str, int]:
    """Term antenna name -> index, refusing a term that shares no name with the data."""
    position = {str(n): k for k, n in enumerate(ds.antenna.values)}
    if not any(str(n) in position for n in antenna_names):
        raise ValueError(
            f"No antenna of the data is in {spec} (data: {list(antenna_names)[:3]}..., "
            f"term: {list(position)[:3]}...); gains are matched to antennas by name"
        )
    return position


def _read_region(da: xr.DataArray, tsel, fsel, dims: tuple[str, ...]) -> np.ndarray:
    """Read only the wanted (time, frequency) points of ``da``, axes by name, direction 0."""
    da = da.isel(direction=0)
    picks = []
    for dim, sel in (("gain_time", tsel), ("gain_freq", fsel)):
        if isinstance(sel, slice):
            picks.append(slice(None))
            continue
        # sorted unique indices make an orthogonal store read; the inverse restores order
        uniq, inv = np.unique(sel, return_inverse=True)
        da = da.isel({dim: uniq})
        picks.append(inv)
    out = np.asarray(da.transpose(*dims).values)
    return out[picks[0]][:, picks[1]]


def _resolve(
    spec: str,
    scan_name: str,
    field_name: str | None,
    times_unix: np.ndarray,
    freqs: np.ndarray,
    revision: str | None = None,
):
    """The matching partition and the time/frequency indices of the wanted grid in it."""
    path = os.path.abspath(term_path(spec))  # one cache entry per term, however it is spelt
    dss = Multiton(open_term, path, revision).instance if revision is not None else Multiton(open_term, path).instance
    times_mjd = to_mjd_time(np.asarray(times_unix, dtype=float))
    freqs = np.asarray(freqs, dtype=float)
    ds = _select(path, dss, scan_name, field_name, times_mjd, freqs)
    if ds.sizes.get("direction", 1) > 1:
        raise ValueError(f"{spec} has {ds.sizes['direction']} directions; only direction-independent gains apply")
    tsel = _align(ds.gain_time.values, times_mjd, "time", atol=TIME_TOLERANCE)
    fsel = _align(ds.gain_freq.values, freqs, "frequency", rtol=FREQ_RTOL)
    return ds, tsel, fsel


def _select(
    path: str, dss, scan_name: str, field_name: str | None, times_mjd: np.ndarray, freqs: np.ndarray
) -> xr.Dataset:
    lo, hi = float(times_mjd.min()), float(times_mjd.max())

    def overlaps(d):
        gt = d.gain_time.values
        # a single solution interval broadcasts over the node
        return gt.size == 1 or (gt.min() - TIME_TOLERANCE <= hi and gt.max() + TIME_TOLERANCE >= lo)

    def freq_matches(d):
        # every wanted channel is a gain channel: a channel subset of the term's grid matches
        gf = d.gain_freq.values
        return gf.size == 1 or _on_grid(gf, freqs, rtol=FREQ_RTOL)

    where = f"scan {scan_name}" if field_name is None else f"field {field_name} scan {scan_name}"
    cands = [d for d in dss if freq_matches(d)]
    if not cands:
        raise ValueError(f"No gain partition in {path} has the channels of {where}")
    if field_name is not None and any("FIELD_NAME" in d.attrs for d in cands):
        cands = [d for d in cands if str(d.attrs.get("FIELD_NAME")) == str(field_name)]
    if any("SCAN_NUMBER" in d.attrs for d in cands):
        cands = [d for d in cands if str(int(d.attrs.get("SCAN_NUMBER", -1))) == str(scan_name)]
    # solved across scans, or several partitions share a field and scan: time overlap decides
    if len(cands) != 1:
        cands = [d for d in cands if overlaps(d)]
    if len(cands) != 1:
        raise ValueError(f"{'No' if not cands else len(cands)} gain partitions in {path} for {where}")
    return cands[0]


def _nearest(have: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Index into ``have`` (any order) of the element nearest each of ``want``."""
    order = np.argsort(have, kind="stable")
    srt = have[order]
    idx = np.clip(np.searchsorted(srt, want), 0, srt.size - 1)
    lower = np.clip(idx - 1, 0, srt.size - 1)
    idx = np.where(np.abs(srt[lower] - want) < np.abs(srt[idx] - want), lower, idx)
    return order[idx]


def _on_grid(have: np.ndarray, want: np.ndarray, atol: float = 0.0, rtol: float = 0.0) -> bool:
    return bool(np.allclose(have[_nearest(have, want)], want, atol=atol, rtol=rtol))


def _align(have: np.ndarray, want: np.ndarray, name: str, atol: float = 0.0, rtol: float = 0.0):
    """Indices into ``have`` matching each of ``want``, or a broadcast slice."""
    if have.size == 1:
        return slice(None)
    idx = _nearest(have, want)
    if not np.allclose(have[idx], want, atol=atol, rtol=rtol):
        raise ValueError(
            f"Gain {name} axis does not match the data ({have.size} solutions for {want.size} data points). "
            f"Gains apply on-grid only; write net gains at the data's {name} resolution."
        )
    return idx
