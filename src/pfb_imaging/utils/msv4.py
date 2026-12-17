"""Open MSv4 data and select visibility nodes for imaging and degridding.

Use :func:`get_engine` with ``xarray.open_datatree``, then :func:`select_vis_nodes`
to plan reads against the original time and frequency axes. The imager and
high-cadence imager share the same column checks and sample broadcasting.
"""

import warnings
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

import numexpr as ne
import numpy as np
import xarray as xr
from msv4_utils import MSv4Backend, infer_backend
from msv4_utils.msv4_types import VISIBILITY_XDS_TYPES
from xarray_ms.errors import (
    ColumnShapeImputationWarning,
    FrameConversionWarning,
    IrregularGridWarning,
    MissingMetadataWarning,
)


def ignore_xarray_ms_warnings() -> None:
    """Silence the xarray-ms warnings every MSv4 open repeats.

    They fire per partition, per open and per Ray worker, so a real run buries
    its log under them. Call at module scope in every front-end that opens
    MSv4 data, so that Ray workers, which import the module to unpickle its
    tasks or deployments, install the same filters.
    """
    for category in (
        IrregularGridWarning,
        MissingMetadataWarning,
        FrameConversionWarning,
        ColumnShapeImputationWarning,
    ):
        warnings.filterwarnings("ignore", category=category)


def get_engine(
    ms_path: str,
    partition_columns: list[str] | None = None,
    auto_corrs: bool = False,
    main_ninstances: int | None = None,
) -> dict[str, Any]:
    """Choose how xarray opens a Measurement Set as an MSv4 tree.

    Args:
        ms_path: Path or URI of a CASA table, Zarr store or MeerKAT dataset.
        partition_columns: MSv2 partition keys. Defaults to field, data
            description and scan number.
        auto_corrs: Include autocorrelations when opening an MSv2 table.
        main_ninstances: Number of MSv2 MAIN table instances. Use one when
            adding columns so subsequent reads see the updated schema.
            By default xarray-ms chooses the number of instances.

    Returns:
        Keyword arguments for ``xarray.open_datatree``.

    Raises:
        ValueError: If the backend is unknown.
        ImportError: If the MeerKAT backend needs an unavailable xarray-kat installation.
    """
    if "file://" in ms_path:
        ms_path = ms_path.replace("file://", "")
    backend = infer_backend(ms_path)
    if backend == MSv4Backend.CASA_TABLE:
        # deferred: registers the xarray-ms engine; only needed for this backend
        import xarray_ms  # noqa: F401

        # default schema suits mv4toms.py-style MSs; other instruments may need
        # extra columns (e.g. SOURCE_ID) -- override via partition_columns.
        # (sjperkins, PR #252 review; see xarray-ms partitioning docs.)
        kwargs = {
            "engine": "xarray-ms:msv2",
            "partition_schema": partition_columns or ["FIELD_ID", "DATA_DESC_ID", "SCAN_NUMBER"],
            "auto_corrs": auto_corrs,
        }
        # A schema change on instance 0 can leave other instances stale (ska-sa/arcae#241).
        if main_ninstances is not None:
            # deferred: xarray-ms internals, only needed for this backend
            from xarray_ms.backend.msv2.entrypoint_utils import (
                DEFAULT_DRIVER_KWARGS,
                MAIN_TABLE,
                TABLE_OVERRIDES,
            )

            # start from xarray-ms's defaults: an explicit driver_kwargs replaces
            # them wholesale, which would silently drop the cache_size bound
            kwargs["driver_kwargs"] = {
                **DEFAULT_DRIVER_KWARGS,
                TABLE_OVERRIDES: {MAIN_TABLE: {"ninstances": main_ninstances}},
            }
        return kwargs
    elif backend == MSv4Backend.ZARR:
        return {
            "engine": "zarr",
            "chunks": None,
        }
    elif backend == MSv4Backend.MEERKAT:
        # deferred: optional dependency; registers the xarray-kat engine
        import xarray_kat  # noqa: F401

        return {
            "engine": "xarray-kat",
            "applycal": "all",
            "chunked_array_type": "xarray-kat",
            "chunks": {},
            "uvw_sign_convention": "casa",
        }
    else:
        raise ValueError(f"Unhandled MSv4 backend {backend!r} for {ms_path}")


def parse_data_column(expression: str) -> tuple[str, str | None, str | None]:
    """Split a visibility column expression into operands and an operator.

    Args:
        expression: One column name or two joined by ``+`` or ``-``. Spaces are ignored.

    Returns:
        A tuple of the first column, second column and operator. The last
        two entries are ``None`` for a single column.

    Raises:
        ValueError: If an operand is empty or the expression has multiple operators.
    """
    expr = expression.replace(" ", "")
    for sign in ("+", "-"):
        if sign in expr:
            left, _, right = expr.partition(sign)
            if not left or not right or any(op in left + right for op in "+-"):
                raise ValueError(f"Expected one column or two columns separated by + or -, got {expression!r}")
            return left, right, sign
    if not expr:
        raise ValueError("The data column must have a name")
    return expr, None, None


_GROUP_ALIASES = {"DATA": "correlated_data", "WEIGHT_SPECTRUM": "weight", "FLAG": "flag"}


def resolve_ms_column(name: str | None, group: dict) -> str | None:
    """Map a conventional MSv2 column name to its MSv4 data variable.

    Args:
        name: Column name or ``None``.
        group: The node's data group with its variable names.

    Returns:
        The group's correlated data, weight or flag variable for ``DATA``,
        ``WEIGHT_SPECTRUM`` or ``FLAG``, respectively. Other inputs pass through.

    Raises:
        KeyError: If the group lacks the requested mapping.
    """
    key = _GROUP_ALIASES.get(name)
    return group[key] if key is not None else name


def imaging_basis(correlations: Iterable[str]) -> str:
    """Identify the receptor basis expected by the Stokes kernels.

    Args:
        correlations: Ordered correlation labels. Use XX, XY, YX, YY for
            linear feeds or RR, RL, LR, LL for circular feeds. Both also
            support just the two parallel hands in the same order.

    Returns:
        The basis name, ``linear`` or ``circular``.

    Raises:
        ValueError: If the labels or their order are unsupported.
    """
    corr = tuple(correlations)
    if corr in (("XX", "YY"), ("XX", "XY", "YX", "YY")):
        return "linear"
    if corr in (("RR", "LL"), ("RR", "RL", "LR", "LL")):
        return "circular"
    raise ValueError(f"Unsupported correlations {corr}; expected XX,XY,YX,YY / XX,YY or RR,RL,LR,LL / RR,LL")


def baseline_dimension(ds: xr.Dataset) -> str:
    """Find the shared baseline dimension of a visibility dataset.

    Args:
        ds: Dataset with both baseline antenna name coordinates.

    Returns:
        The dimension name shared by the two coordinates.

    Raises:
        KeyError: If either coordinate is missing.
        ValueError: If the coordinates do not share a single dimension.
    """
    dims = ds.variables["baseline_antenna1_name"].dims
    if len(dims) != 1 or ds.variables["baseline_antenna2_name"].dims != dims:
        raise ValueError("Baseline antenna coordinates must share a single dimension")
    return dims[0]


@dataclass(frozen=True)
class VisibilityColumns:
    """Describe input visibility columns for one imaging run.

    Attributes:
        data: Primary visibility column.
        operand: Second visibility column for arithmetic in the observed frame.
        operator: ``+`` or ``-`` for a two-column expression.
        model: Model column to subtract after applying any antenna gains to the model.
        uncertainty: Weight or standard deviation column.

    Raises:
        ValueError: If the expression already subtracts the model column.
    """

    data: str
    operand: str | None = None
    operator: str | None = None
    model: str | None = None
    uncertainty: str | None = None

    def __post_init__(self) -> None:
        self._check_subtraction(self.operand, self.model)

    def _check_subtraction(self, operand: str | None, model: str | None) -> None:
        """Reject subtracting the explicit model twice, including through MSv2 aliases."""
        if self.operator == "-" and model is not None and operand == model:
            raise ValueError(
                f"Column {model!r} would be subtracted twice. Use --data-column {self.data} "
                f"with --model-column {self.model}, or use the data expression alone."
            )

    def validate(self, ds: xr.Dataset, group: dict | None = None) -> None:
        """Check column dimensions and model subtraction without loading visibilities.

        Args:
            ds: Visibility dataset. Only columns present in the dataset are checked.
            group: Optional MSv4 data group for resolving MSv2 aliases.

        Raises:
            KeyError: If an alias or a baseline antenna coordinate is missing.
            ValueError: If the model would be subtracted twice or a column has
                incompatible dimensions. Visibilities require time, baseline,
                frequency and polarization in that order. Uncertainties can
                omit frequency, polarization or both.
        """
        names = (self.data, self.operand, self.model)
        if group is not None:
            names = tuple(resolve_ms_column(name, group) for name in names)
            self._check_subtraction(names[1], names[2])
        expected = ("time", baseline_dimension(ds), "frequency", "polarization")
        for name in names:
            if name is not None and name in ds.data_vars and (dims := ds.variables[name].dims) != expected:
                raise ValueError(f"Visibility column {name!r} has dimensions {dims}; expected {expected}")

        uncertainty = resolve_ms_column(self.uncertainty, group) if group is not None else self.uncertainty
        if uncertainty is not None and uncertainty in ds.data_vars:
            dims = ds.variables[uncertainty].dims
            if dims[:2] != expected[:2] or dims != tuple(dim for dim in expected if dim in dims):
                raise ValueError(
                    f"Weight or sigma column {uncertainty!r} has dimensions {dims}; expected {expected[:2]}"
                    " optionally followed by frequency, polarization, or both in that order"
                )


def sample_weights(column: xr.DataArray, data: xr.DataArray, from_sigma: bool) -> np.ndarray:
    """Broadcast weights or convert standard deviations to inverse variances.

    Args:
        column: Uncertainty column with dimensions checked by :meth:`VisibilityColumns.validate`.
        data: Visibility array defining the output shape and dimension order.
        from_sigma: Convert standard deviations to weights before broadcasting.
            Nonpositive or NaN values give NaN weights. Positive infinity gives zero.

    Returns:
        Weights on the visibility grid. Broadcast views are read-only.
    """
    values = column.values
    if from_sigma:
        values = ne.evaluate("where(s > 0, 1.0/s**2, nan)", local_dict={"s": values, "nan": np.nan})
    if column.dims == data.dims:
        return values
    shape = tuple(column.sizes.get(dim, 1) for dim in data.dims)
    return np.broadcast_to(values.reshape(shape), data.shape)


def sample_flags(flags: xr.DataArray, data: xr.DataArray) -> np.ndarray:
    """Expand row flags or pass through per-correlation channel flags.

    Args:
        flags: Boolean or integer flags. Nonzero values mark flagged samples.
        data: Visibility array in time, baseline, frequency, polarization order.

    Returns:
        Flags with the input flag dtype and the visibility shape. Broadcast
        row flags are read-only.

    Raises:
        ValueError: If the dtype is unsupported or the dimensions match
            neither the visibility grid nor its first two axes.
    """
    if flags.dtype.kind not in "bui":
        raise ValueError(f"Flag column {flags.name!r} must be boolean or integer, got {flags.dtype}")
    if flags.dims == data.dims:
        return flags.values
    if flags.dims == data.dims[:2]:
        return np.broadcast_to(flags.values[..., None, None], data.shape)
    raise ValueError(f"Flag column {flags.name!r} has dimensions {flags.dims}; expected {data.dims} or {data.dims[:2]}")


def wrapped_angle_diff(a, b):
    """Compute the shortest absolute difference between angles across the wrap at zero.

    Args:
        a: Angle or array of angles in radians.
        b: Angles in radians broadcastable against ``a``.

    Returns:
        Elementwise differences from zero to pi radians. For coordinate pairs
        this gives separate right ascension and declination differences.
    """
    return np.abs((np.asarray(a) - np.asarray(b) + np.pi) % (2.0 * np.pi) - np.pi)


def channel_widths(ds: xr.Dataset) -> xr.DataArray:
    """Read signed channel widths from an MSv4 visibility dataset.

    Args:
        ds: Dataset with a frequency axis. A ``CHANNEL_WIDTH`` variable
            takes precedence over the ``channel_width`` frequency attribute.

    Returns:
        Widths in Hz along the frequency axis. A per-channel variable stays
        lazy. A scalar width broadcasts to all channels and missing metadata gives NaN.

    Raises:
        ValueError: If the width dimensions or shape conflict with the frequency axis.
    """
    if "CHANNEL_WIDTH" in ds:
        widths = ds.CHANNEL_WIDTH
        if widths.dims == ("frequency",):
            return widths
        if widths.ndim:
            raise ValueError(f"CHANNEL_WIDTH must have dimension frequency, got {widths.dims}")
        recorded = widths.values
    else:
        recorded = ds.frequency.attrs.get("channel_width")
        if isinstance(recorded, dict):
            recorded = recorded.get("data")
    values = np.asarray(recorded, dtype=np.float64)
    if values.size == 0:
        values = np.nan
    try:
        values = np.broadcast_to(values, (ds.sizes["frequency"],))
    except ValueError as exc:
        raise ValueError(f"CHAN_WIDTH shape {np.shape(values)} does not match the frequency axis") from exc
    return xr.DataArray(values, dims=("frequency",))


@dataclass(frozen=True)
class SelectedNode:
    """Locate a selection on the original time and frequency axes of one visibility node.

    Attributes:
        path: Node path in the original DataTree.
        chan0: First selected channel index. Add this offset to frequency
            slices when writing into the full node.
        nchan: Number of selected channels.
        chan_width: Smallest finite nonzero absolute width in Hz, or NaN if unavailable.
        ntime: Number of selected timestamps.
        field_name: Field name.
        spw_name: Spectral window name.
        scan_name: Scan name.
        field_radec: Phase centre right ascension and declination in radians.
        corr_types: Correlation labels in the stored polarization order.
        freq: Selected channel frequencies in Hz, in the original order.
        time0: First selected time index on a contiguous axis.
        time_order: Original indices in chronological order for a reordered
            axis, otherwise ``None``.
        chan_widths: Signed channel widths in Hz, in selected frequency order.
    """

    path: str
    chan0: int
    nchan: int
    chan_width: float
    ntime: int
    field_name: str
    spw_name: str
    scan_name: str
    field_radec: np.ndarray
    corr_types: tuple[str, ...]
    freq: np.ndarray
    time0: int = 0
    time_order: np.ndarray | None = None
    chan_widths: np.ndarray | None = None

    def time_index(self, start: int = 0, stop: int | None = None) -> slice | np.ndarray:
        """Map a block of selected timestamps back to the original node.

        Args:
            start: First position in the selection, counted from zero.
            stop: Exclusive end position, defaulting to the end of the selection.

        Returns:
            A slice for contiguous times or an array of original indices for a
            reordered time axis.
        """
        if stop is None:
            stop = self.ntime
        if self.time_order is not None:
            return self.time_order[start:stop]
        return slice(self.time0 + start, self.time0 + stop)


def select_vis_nodes(
    dt: xr.DataTree,
    *,
    data_group: str = "base",
    field_names: list[str] | None = None,
    spw_names: list[str] | None = None,
    scan_names: list[str] | None = None,
    freq_min: float = -np.inf,
    freq_max: float = np.inf,
    quack: int = 0,
    chronological: bool = False,
) -> list[SelectedNode]:
    """Select visibility nodes and channel ranges from an MSv4 tree.

    Nodes retain their original channel order, including descending spectral
    windows. With time trimming or chronological ordering, use
    :meth:`SelectedNode.time_index` to recover the original indices.

    Args:
        dt: Open MSv4 tree with one field and scan per visibility node.
        data_group: Group identifying the field and source subtable.
        field_names: Field names to keep. ``None`` keeps all.
        spw_names: Spectral window names to keep. ``None`` keeps all.
        scan_names: Scan names to keep. ``None`` keeps all.
        freq_min: Inclusive lower frequency bound in Hz.
        freq_max: Inclusive upper frequency bound in Hz.
        quack: Distinct timestamps to remove from each end of a scan,
            counted across all its visibility nodes. Empty selections drop out.
        chronological: Order each node's timestamps from earliest to latest.
            A positive ``quack`` also enables this ordering.

    Returns:
        One :class:`SelectedNode` per surviving node, in tree order.

    Raises:
        ValueError: If a node spans multiple fields or scans, a frequency
            selection is discontiguous, channel widths have incompatible
            dimensions, or ``quack`` is negative. Time ordering also rejects
            non-finite timestamps and duplicates within a selected node.
        KeyError: If a required group, coordinate or metadata entry is absent.
    """
    if quack < 0:
        raise ValueError("--quack must be non-negative")
    out: list[SelectedNode] = []
    # Match sync_msv2 across the entire subtree or column creation can silently miss nodes.
    for node in dt.subtree:
        if node.attrs.get("type") not in VISIBILITY_XDS_TYPES:
            continue
        # Select by index, not by label slice. `sel(frequency=slice(lo, hi))`
        # silently returns nothing for a descending spectral window, and
        # `searchsorted` below would carry the same assumption. MS spectral
        # windows can be descending, so find the matching channels explicitly.
        full_freqs = node.ds.frequency.load().values
        keep = np.nonzero((full_freqs >= freq_min) & (full_freqs <= freq_max))[0]
        if keep.size == 0:
            continue
        if keep.size != keep[-1] - keep[0] + 1:
            raise ValueError(
                f"Frequency selection on {node.path} is not contiguous in channel "
                f"index (channels {keep.tolist()}); a write region must be a slice. "
                "This means the spectral window is not monotonic in frequency."
            )
        chan0 = int(keep[0])
        ds = node.ds.isel(frequency=slice(chan0, int(keep[-1]) + 1))
        # partitioned by FIELD_ID / SCAN_NUMBER, so each is a single value
        field_name = np.unique(ds.field_name.load().values).item()
        scan_name = np.unique(ds.scan_name.load().values).item()
        spw_name = ds.frequency.attrs["spectral_window_name"]
        if (field_names is not None) and (field_name not in field_names):
            continue
        if (spw_names is not None) and (spw_name not in spw_names):
            continue
        if (scan_names is not None) and (scan_name not in scan_names):
            continue

        grp = node.ds.attrs["data_groups"][data_group]
        fns = node[grp["field_and_source"].rsplit("/", 1)[-1]].ds
        field_radec = np.asarray(fns.FIELD_PHASE_CENTER_DIRECTION.sel(field_name=field_name).values).squeeze()

        widths = channel_widths(node.ds).isel(frequency=slice(chan0, int(keep[-1]) + 1)).values
        absolute = np.abs(widths)
        usable = absolute[np.isfinite(absolute) & (absolute > 0)]
        out.append(
            SelectedNode(
                path=node.path,
                chan0=chan0,
                nchan=int(ds.frequency.size),
                chan_width=float(usable.min()) if usable.size else np.nan,
                chan_widths=widths,
                ntime=int(node.ds.sizes["time"]),
                field_name=str(field_name),
                spw_name=str(spw_name),
                scan_name=str(scan_name),
                field_radec=field_radec,
                corr_types=tuple(str(p) for p in node.ds.polarization.values),
                freq=full_freqs[chan0 : int(keep[-1]) + 1],
            )
        )
    if not quack and not chronological:
        return out

    # SPWs/fields in a scan can have different time coverage. Trim the scan's
    # distinct integrations once, then intersect that interval with each node.
    bounds = {}
    if quack:
        by_scan: dict[str, list[np.ndarray]] = {sel.scan_name: [] for sel in out}
        for node in dt.subtree:
            if node.attrs.get("type") in VISIBILITY_XDS_TYPES:
                name = str(np.unique(node.ds.scan_name.values).item())
                if name in by_scan:
                    by_scan[name].append(node.ds.time.values)
        for name, axes in by_scan.items():
            times = np.unique(np.concatenate(axes))
            if not np.isfinite(times).all():
                raise ValueError(f"Scan {name} has non-finite timestamps")
            if times.size > 2 * quack:
                bounds[name] = (times[quack], times[-quack - 1])

    selected = []
    for sel in out:
        if quack and sel.scan_name not in bounds:
            continue
        times = dt[sel.path].time.values
        if not np.isfinite(times).all():
            raise ValueError(f"{sel.path} has non-finite timestamps")
        order = None
        if not np.all(times[1:] > times[:-1]):
            order = np.argsort(times, kind="stable")
            times = times[order]
            if np.any(times[1:] == times[:-1]):
                raise ValueError(f"{sel.path} has duplicate timestamps")
        if order is None and not quack:
            selected.append(sel)
            continue
        first, stop = 0, times.size
        if quack:
            lo, hi = bounds[sel.scan_name]
            first = int(np.searchsorted(times, lo))
            stop = int(np.searchsorted(times, hi, side="right"))
        if first < stop:
            selected.append(
                replace(sel, time0=first, ntime=stop - first, time_order=None if order is None else order[first:stop])
            )
    return selected


def load_detached(ds: xr.Dataset) -> xr.Dataset:
    """Load a selected dataset without pinning its lazy arrays in the parent tree.

    Select the variables and region first. A full slice creates fresh array
    wrappers so loading this selection leaves the tree's cache untouched.

    Args:
        ds: Dataset selected from an open DataTree node.

    Returns:
        An in-memory dataset. Arrays already in memory may share storage.
    """
    # A shallow copy still fills shared MemoryCachedArray wrappers (docs/msv4_issues.md, issue 6).
    return ds.isel({dim: slice(None) for dim in ds.dims}).load()
