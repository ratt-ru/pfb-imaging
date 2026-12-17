"""Shared MSv4 access helpers.

`get_engine` is lifted verbatim out of `core/imager.py` so both MSv4 front
ends (`imager`, `degrid`) resolve backend kwargs the same way. The
selection and angle helpers below are new and used only by `degrid`:
the imager's own node loop also computes imaging geometry and the rephasing
barycentre, so sharing it would be a contortion, not a simplification.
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
    """Resolve `xr.open_datatree` kwargs for the backend `ms_path` lives on.

    Args:
        ms_path: Path to the MS, zarr store or MeerKAT dataset.
        partition_columns: MSv2 partition schema override.
        auto_corrs: Include autocorrelation baselines (MSv2 only).
        main_ninstances: MSv2 only. Number of casacore table instances on the
            MAIN table; `None` keeps xarray-ms's default (8). Pass `1` for a tree
            that will add columns: arcae adds a column on instance 0 but serves
            reads from whichever instance is least busy, and any other instance
            then either fails to resync ("another process changed the number of
            columns") or returns a stale column list (ska-sa/arcae#241).

    Returns:
        Keyword arguments for `xr.open_datatree`.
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
    """Separate a data column or legacy binary column expression into its operands and sign."""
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
    """Resolve an MSv2 option alias against the current node's data group."""
    key = _GROUP_ALIASES.get(name)
    return group[key] if key is not None else name


def imaging_basis(correlations: Iterable[str]) -> str:
    """Identify the receptor basis in the correlation order used by the Stokes kernels."""
    corr = tuple(correlations)
    if corr in (("XX", "YY"), ("XX", "XY", "YX", "YY")):
        return "linear"
    if corr in (("RR", "LL"), ("RR", "RL", "LR", "LL")):
        return "circular"
    raise ValueError(f"Unsupported correlations {corr}; expected XX,XY,YX,YY / XX,YY or RR,RL,LR,LL / RR,LL")


def baseline_dimension(ds: xr.Dataset) -> str:
    """Name of the shared baseline axis of the two MSv4 antenna coordinates."""
    dims = ds.variables["baseline_antenna1_name"].dims
    if len(dims) != 1 or ds.variables["baseline_antenna2_name"].dims != dims:
        raise ValueError("Baseline antenna coordinates must share a single dimension")
    return dims[0]


@dataclass(frozen=True)
class VisibilityColumns:
    """Input expression and optional correlation-frame columns for one imaging run."""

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
        """Check variable dimension order and the resolved subtraction using metadata alone."""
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
    """Broadcast validated row, correlation or channel weights onto the full visibility grid.

    Convert sigmas at their stored resolution before broadcasting to avoid repeated arithmetic.
    A sigma that is not positive, or is NaN, gives a NaN weight, which both readers flag.
    An infinite sigma gives a zero weight.
    """
    values = column.values
    if from_sigma:
        values = ne.evaluate("where(s > 0, 1.0/s**2, nan)", local_dict={"s": values, "nan": np.nan})
    if column.dims == data.dims:
        return values
    shape = tuple(column.sizes.get(dim, 1) for dim in data.dims)
    return np.broadcast_to(values.reshape(shape), data.shape)


def sample_flags(flags: xr.DataArray, data: xr.DataArray) -> np.ndarray:
    """Return the selected spectrum or row flags on the visibility grid. Nonzero means flagged."""
    if flags.dtype.kind not in "bui":
        raise ValueError(f"Flag column {flags.name!r} must be boolean or integer, got {flags.dtype}")
    if flags.dims == data.dims:
        return flags.values
    if flags.dims == data.dims[:2]:
        return np.broadcast_to(flags.values[..., None, None], data.shape)
    raise ValueError(f"Flag column {flags.name!r} has dimensions {flags.dims}; expected {data.dims} or {data.dims[:2]}")


def wrapped_angle_diff(a, b):
    """Smallest absolute angular separation between two angles, in radians.

    Compare sky coordinates with this, never with a bare ``abs(a - b)``: two
    RAs either side of zero differ by ~2*pi under subtraction while being the
    same direction, and a signed difference accepts half of all real
    mismatches. Correct for declination too, since |dec| <= pi/2 never wraps.

    Args:
        a: Angle(s) in radians.
        b: Angle(s) in radians, broadcastable against ``a``.

    Returns:
        Elementwise separation in radians, in [0, pi].
    """
    return np.abs((np.asarray(a) - np.asarray(b) + np.pi) % (2.0 * np.pi) - np.pi)


def channel_widths(ds: xr.Dataset) -> xr.DataArray:
    """Return signed channel widths in Hz, indexed by the node's frequency dimension.

    MSv4 stores irregular widths in CHANNEL_WIDTH and regular widths in a coordinate
    measure. Keep the variable lazy so callers can select channels before reading.
    Missing or empty metadata are represented by NaN.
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
    """A visibility node that passed selection, plus what the driver needs.

    Attributes:
        path: DataTree node path, e.g. `/name_partition_000`. Replicas index
            their own reconstructed tree with this.
        chan0: Offset of the frequency selection in **full-node** channel
            indices. Write regions are expressed against the unsliced node, so
            every frequency slice this node produces is shifted by `chan0`.
            Derived from matching channel indices, not a label slice, so it is
            correct for a descending spectral window.
        nchan: Number of selected channels.
        chan_width: Smallest finite, positive channel width among the selected channels, in Hz.
        chan_widths: Signed per-channel widths in selected frequency order, in Hz.
        ntime: Number of selected timestamps.
        time0: First selected index when the region is contiguous.
        time_order: Full-node indices in chronological order for a permuted axis.
        field_name: The node's single field name.
        spw_name: The node's spectral window name.
        scan_name: The node's single scan name.
        field_radec: `(ra, dec)` of `FIELD_PHASE_CENTER_DIRECTION`, radians.
        corr_types: The `polarization` coord values, e.g. `("XX", "XY", "YX", "YY")`.
        freq: The selected channel frequencies in Hz, in node order (so
            descending for a descending spectral window).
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
        """Map a chronological block to its original node rows, using slices on ordered data."""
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
    """Enumerate the visibility nodes of an MSv4 DataTree that pass selection.

    Iterates `dt.subtree`, not `dt.children`: `sync_msv2` counts correlated
    nodes over the whole subtree, and the two must agree about which nodes
    exist or column creation silently drops variables.

    Args:
        dt: An opened MSv4 DataTree.
        data_group: Data group used to resolve the field_and_source subtable.
        field_names: Field names to keep; `None` keeps all.
        spw_names: Spectral window names to keep; `None` keeps all.
        scan_names: Scan names to keep; `None` keeps all.
        freq_min: Lower frequency bound in Hz, inclusive.
        freq_max: Upper frequency bound in Hz, inclusive.
        quack: Number of distinct timestamps to discard at each end of a scan.
        chronological: Plan time blocks in increasing timestamp order (imaging).

    Returns:
        One `SelectedNode` per surviving node, in tree order.
    """
    if quack < 0:
        raise ValueError("--quack must be non-negative")
    out: list[SelectedNode] = []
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
    """Load ``ds`` into memory without caching the data on the tree it came from.

    A Dataset taken from a tree node (``node.ds``, ``node.ds[names]``) shares
    its Variables' lazy-array wrappers with that node, and loading caches the
    data in them: in place for ``.load()``, and inside any ``MemoryCachedArray``
    in the chain even for a shallow copy. xarray-ms opens every MSv4 partition
    with xarray's default ``cache=True`` and does not forward the caller's
    ``cache``, so its variables always carry such a layer (docs/msv4_issues.md
    6). A load pinned on the tree lives as long as the tree: a Ray task
    argument until it is collected -- the next gc, after the next task has
    peaked -- or an open store until it is closed (#339: ~1.7 GiB per pass-1
    task on real data; every scratch piece in pass 2).

    Indexing a wrapper returns a new one rather than populating it, so a
    full-slice ``isel`` gives the load private wrappers to fill.

    Args:
        ds: a Dataset taken from an open DataTree node.

    Returns:
        An in-memory Dataset that nothing else references.
    """
    return ds.isel({dim: slice(None) for dim in ds.dims}).load()
