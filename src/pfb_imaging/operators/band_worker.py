"""Keep each band's deconvolution state together across major cycles.

A :class:`BandWorkerPool` shares the same per-band actors between PSF
convolution, wavelet transforms and exact residual calculations.
Each actor retains its partition data, FFT plans and compiled kernels
between iterations, so each band pays the setup cost once. Only the
requested roles are initialized. A single band runs in the caller's
process without Ray.
"""

import functools
import time

import numpy as np

from pfb_imaging import scoped_numba_threads, set_numba_threads
from pfb_imaging.utils import inplace
from pfb_imaging.utils.memprof import ActorCapture, CallClock, format_memory, task_memory


def _timed(method):
    """Run a worker role method under the worker's ``CallClock`` (see ``BandWorkerPool.call_stats``).

    Also under its opt-in ``ActorCapture``, so a cProfile capture covers the
    role methods and nothing else.
    """

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._clock.call(method.__name__), self._capture.call():
            return method(self, *args, **kwargs)

    return wrapper


def _uv_profile(uvw, freq, wgt, mask, rvis, nbins=20):
    """Weighted residual power binned by baseline length in wavelengths.

    Returns ``(edges (nbins+1,), power (nbins,), weight (nbins,), count (nbins,))``
    with ``power = sum(w |rvis|^2) / sum(w)`` per bin over the unflagged samples
    of correlation 0 — flat for noise-like residuals, structured when the misfit
    lives at specific baseline lengths.
    """
    c_ms = 299792458.0
    uvdist = np.hypot(uvw[:, 0], uvw[:, 1])[:, None] * (freq[None, :] / c_ms)
    m = mask.astype(bool)
    d = uvdist[m]
    z = np.zeros(nbins)
    if d.size == 0:
        return np.linspace(0.0, 1.0, nbins + 1), z, z.copy(), z.copy()
    edges = np.linspace(0.0, float(d.max()) * (1 + 1e-9), nbins + 1)
    idx = np.clip(np.digitize(d, edges) - 1, 0, nbins - 1)
    w = wgt[0][m]
    power, weight, count = z, np.zeros(nbins), np.zeros(nbins)
    np.add.at(power, idx, w * np.abs(rvis[0][m]) ** 2)
    np.add.at(weight, idx, w)
    np.add.at(count, idx, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        power = np.where(weight > 0, power / weight, 0.0)
    return edges, power, weight, count


class _BandWorkerImpl:
    """One band's co-located deconv state; roles initialised on demand.

    Role imports are deferred into the init methods: they execute in the
    actor process (keeping actor startup lazy) and avoid a module-level
    import cycle with ``operators.hessian``/``operators.psi``, whose Ray
    facades construct a ``BandWorkerPool``.
    """

    def __init__(self, nthreads, capture=False, *, in_process=False):
        # Load TBB in this process — ctypes.CDLL in the driver process does
        # not carry over to forked/spawned Ray workers. Off x86_64 there is no
        # TBB to load (no wheel, no sdist) and _load_tbb() is a no-op returning
        # None; numba uses its OpenMP layer there instead.
        # deferred: worker-side setup; keeps driver-side import of this module light
        from pfb_imaging import _load_tbb

        _load_tbb()
        if not in_process:
            # Ray owns its worker thread. The local path borrows the caller's in _map.
            set_numba_threads(nthreads)

        # deferred: worker-side setup; keeps driver-side import light
        # resize ducc thread pool for worker
        from ducc0.misc import resize_thread_pool

        resize_thread_pool(nthreads)
        self._nthreads = nthreads
        self._clock = CallClock()
        # PFB_CPROFILE_DIR / PFB_MEMRAY_DIR captures for the actor's life;
        # never for the in-process worker, which is the driver's process
        self._capture = ActorCapture("band_worker", enabled=capture)
        self._hess = None
        self._psib = None
        self._parts = None

    # --- band loading (worker-side reads; the driver never touches these arrays) ---

    def _image_out(self, ncorr, ny, nx):
        """The one output image every role returns into.

        Ray copies a returned array into the object store as the call returns
        and the in-process path's callers copy it at once, and an actor runs
        one call at a time, so the Hessian and Psi roles can share it: one
        ``(ny, nx)`` raster per band worker instead of two.
        """
        size = ncorr * ny * nx
        if getattr(self, "_img", None) is None or self._img.size < size:
            self._img = np.empty(size)
        return self._img[:size].reshape(ncorr, ny, nx)

    @_timed
    def load_band(self, store_url, node_name):
        """Read this band's worker-side inputs straight from the ``.dt`` store.

        Loads the per-partition gridding inputs (``UVW``/``WEIGHT``/``MASK``/
        ``FREQ``/``BEAM``) and the Hessian inputs (``PSFHAT``/``BEAM``/``wsum``)
        in this process, so vis-scale data never enters the driver or the Ray
        object store. ``DIRTY``/``BDIRTY`` are not pinned: ``residual`` reads
        them once per major cycle. Selective loads only, then the
        Dataset handles are released and cycles collected (the ``stokes_vis``
        discipline; docs/wiki/memory-and-ray.md). Everything loaded is held
        for the life of the run — a deliberate RSS-for-work trade, visible in
        get_mem telemetry.
        """
        # deferred: worker-side loading; keeps driver-side import light
        import gc

        import xarray as xr

        try:
            # kept for lazy re-reads (partition_debug loads VIS on demand)
            self._store_url = store_url
            self._node_name = node_name
            # cache=False: the tree would otherwise hold its own copy of every
            # variable read here (the complex PSFHATs among them) until gc
            band = xr.open_datatree(store_url, engine="zarr", chunks=None, cache=False)[node_name]
            # residual() reads these per major cycle; fail at load, not after a solve
            missing = {"DIRTY", "BDIRTY"} - set(band.ds.data_vars)
            if missing:
                raise ValueError(f"{node_name} has no {sorted(missing)}; re-run pfb imager")
            parts = []
            hess_parts = []
            self._part_names = sorted(band.children)
            for cname in self._part_names:
                child = band[cname].ds
                pds = child[["UVW", "WEIGHT", "MASK", "FREQ", "BEAM"]].load()
                pds.attrs.update(child.attrs)
                hess_parts.append(
                    {
                        # HessianTree expects the real, non-negative
                        # Fourier-domain PSF magnitude (the legacy sara()
                        # `abspsf` convention) -- the stored PSFHAT is the raw
                        # complex FFT of the PSF, so it must be abs()'d here,
                        # else the "Hessian" carries a phase and is no longer
                        # Hermitian-positive, breaking CG.
                        "psfhat": np.abs(child.PSFHAT.values),
                        "beam": pds.BEAM.values,
                        "wsum": np.asarray(child.attrs["wsum"]),
                    }
                )
                parts.append(pds)
            self._parts = parts
            self._hess_parts = hess_parts
        finally:
            # deserialised/lazy xarray objects sit in reference cycles that
            # refcounting cannot free
            gc.collect()

    # --- Hessian role ---

    @_timed
    def init_hess(self, partitions, nx, ny, nx_psf, ny_psf, eta, wsum, eta_mode=None, eta_cap=1e2):
        # deferred: import cycle with operators.hessian
        from pfb_imaging.operators.hessian import HessianTree

        if partitions is None:
            partitions = getattr(self, "_hess_parts", None)
            if partitions is None:
                raise RuntimeError("no partitions passed and none loaded; call load_band first")
        self._hess = HessianTree(
            partitions,
            nx,
            ny,
            nx_psf,
            ny_psf,
            eta=eta,
            nthreads=self._nthreads,
            wsum=wsum,
            eta_mode=eta_mode,
            eta_cap=eta_cap,
        )
        # one output image for every call: Ray copies a returned array into the
        # object store as the call returns, and pool.hess_dot / pcg_numba
        # consume it before the next call (D56)
        self._hout = self._image_out(self._hess.ncorr, ny, nx)
        self._hess.dot(np.zeros((ny, nx)), out=self._hout)  # warm up the FFT plans ((Y, X) rasters)

    @_timed
    def hess_dot(self, x):
        return self._hess.dot(x, out=self._hout)

    def get_eta(self):
        """This band's Tikhonov coefficient: a float, or the ``eta_mode`` profile.

        Image-scale, so returning it to the driver costs nothing (unlike this
        band's vis-scale inputs, which never leave the worker -- D10).
        """
        return self._hess.eta

    @_timed
    def cg(self, rhs, x0, tol, maxit, minit, verbosity):
        # deferred: worker-side only; keeps driver-side import light
        from pfb_imaging.opt.pcg import pcg_numba

        if x0 is not None:
            # Ray deserialises task args as read-only zero-copy views;
            # pcg_numba updates x0 in place
            x0 = x0.copy()
        # the driver logs the outcome (log_cg_summary): this worker's log
        # reaches the console but never the driver's log file
        info = {}
        x = pcg_numba(
            lambda z: self._hess.dot(z, out=self._hout)[0],
            rhs,
            x0=x0,
            tol=tol,
            maxit=maxit,
            minit=minit,
            verbosity=verbosity,
            info=info,
        )
        return x, info

    # --- Psi (wavelet dictionary) role ---

    @_timed
    def init_psi(self, nx, ny, bases, nlevel):
        # deferred: import cycle with operators.psi
        from pfb_imaging.operators.psi import psi_band_maker_nocopyt

        # rasters are (Y, X)-ordered end to end (wiki D19): axis 0 = ny
        # every synthesis here consumes its coefficients (hdot_inplace), so
        # the jitclass needs no coefficient-sized working copy
        self._psib = psi_band_maker_nocopyt(nx, ny, bases, nlevel, synthesis_scratch=False)
        # pre-allocate output buffers (reused every call; the jitclass zeros
        # them internally) and trigger JIT compilation
        self._alphao = np.empty((self._psib.nbasis, self._psib.nymax, self._psib.nxmax))
        self._xo = self._image_out(1, ny, nx)[0]
        self._psib.dot(np.zeros((ny, nx)), self._alphao)
        self._psib.hdot_inplace(self._alphao, self._xo)
        return int(self._psib.nymax), int(self._psib.nxmax)

    @_timed
    def psi_dot(self, x):
        self._psib.dot(x, self._alphao)
        return self._alphao

    @_timed
    def psi_hdot(self, alpha):
        # Ray hands over a read-only view, and the synthesis consumes its input
        inplace.copy(self._alphao, alpha)
        self._psib.hdot_inplace(self._alphao, self._xo)
        return self._xo

    # --- worker-held l21 dual (PsiNocopytRay.dual_begin/dual_finish) ---

    def init_dual(self, dtype=np.float64):
        """Allocate this band's dual at zero; it persists across solves (warm start).

        One buffer: ``vt`` lives in ``_alphao`` between ``dual_begin`` and
        ``dual_finish``, which saves a coefficient buffer per band
        (``nbasis`` images, ~2.4 GB at 8748^2 x 4 bases). ``dtype=float32``
        halves this one (``--single-precision-dual``); ``_alphao`` and the
        update arithmetic stay float64, so only the stored dual rounds.
        """
        self._v = np.zeros_like(self._alphao, dtype=dtype)

    @_timed
    def dual_begin(self, x, sigma, return_coeffs=False):
        """Hold ``vt = v + sigma * Psi^T x`` in ``_alphao`` for ``dual_finish``.

        Returns ``Psi^T x`` only when asked: the in-process single-band path
        uses it as the band sum, and a multi-band driver never needs it.
        """
        # deferred: worker-side only; keeps driver-side import light
        from pfb_imaging.prox.prox_21m import l21_dual_begin

        self._psib.dot(x, self._alphao)
        coeffs = self._alphao.copy() if return_coeffs else None
        l21_dual_begin(self._alphao, self._v, sigma)
        return coeffs

    @_timed
    def dual_finish(self, scale):
        """Shrink the held ``vt`` into the new dual and return ``Psi(2 v_new - v)``."""
        # deferred: worker-side only; keeps driver-side import light
        from pfb_imaging.prox.prox_21m import l21_dual_finish

        l21_dual_finish(self._alphao, self._v, scale)
        self._psib.hdot_inplace(self._alphao, self._xo)
        return self._xo

    def dual_value(self):
        """This band's held dual ``v``, for re-syncing the driver's band sum."""
        return self._v

    # --- exact residual role ---

    @_timed
    def residual(self, model, cell_rad, epsilon, do_wgridding, double_accum):
        # deferred: worker-side only; keeps driver-side import light
        import gc

        import xarray as xr

        from pfb_imaging.operators.gridder import residual_from_partitions

        # DIRTY/BDIRTY (the model-free terms, D23) are read here rather than
        # pinned by load_band: once per major cycle, two images per band
        # only this band's group: opening the whole tree builds every band and
        # partition node, which costs seconds per call on a many-partition .dt
        ds = xr.open_zarr(self._store_url, group=self._node_name, chunks=None)
        dirty = ds.DIRTY.values  # (corr, ny, nx)
        bdirty = ds.BDIRTY.values
        del ds
        gc.collect()  # the tree's reference cycles (memory-and-ray.md, layer 1)
        # (apparent residual, beam-attenuated gradient residual) -- D23
        return residual_from_partitions(
            dirty,
            self._parts,
            model,
            cell_rad,
            nthreads=self._nthreads,
            epsilon=epsilon,
            do_wgridding=do_wgridding,
            double_accum=double_accum,
            bdirty=bdirty,
        )

    def _iter_partition_rvis(self, model, cell_rad, epsilon, do_wgridding):
        """Yield ``(cname, pds, vis, rvis, common)`` per partition.

        ``rvis = VIS - G(B_p * model)``; ``common`` carries the shared wgridder
        kwargs for follow-up gridding of either vis set. ``VIS`` is not pinned
        by :meth:`load_band`, so it is read from the store one partition at a
        time (debug paths only; the hot path never calls this).
        """
        # deferred: worker-side only; keeps driver-side import light
        import xarray as xr
        from ducc0.wgridder.experimental import dirty2vis

        from pfb_imaging.operators.gridder import wgridder_conventions

        band = xr.open_datatree(self._store_url, engine="zarr", chunks=None)[self._node_name]
        for cname, pds in zip(self._part_names, self._parts):
            vis = band[cname].ds.VIS.load().values
            beam = pds.BEAM.values
            flip_u, flip_v, flip_w, x0, y0 = wgridder_conventions(pds.attrs.get("l0", 0.0), pds.attrs.get("m0", 0.0))
            common = dict(
                uvw=pds.UVW.values,
                freq=pds.FREQ.values,
                # shared by the degrid and grid directions. Load-bearing for
                # dirty2vis: xarray-ms pads absent (time, baseline) rows with
                # NaN UVW, and an unmasked degrid derives its w range from
                # them -> ducc "too many w planes" (see gridder.py).
                mask=pds.MASK.values,
                pixsize_x=cell_rad,
                pixsize_y=cell_rad,
                center_x=x0,
                center_y=y0,
                flip_u=flip_u,
                flip_v=flip_v,
                flip_w=flip_w,
                epsilon=epsilon,
                do_wgridding=do_wgridding,
                divide_by_n=False,
                nthreads=self._nthreads,
            )
            rvis = np.empty_like(vis)
            for c in range(model.shape[0]):
                rvis[c] = vis[c] - dirty2vis(dirty=(beam[c] * model[c]).T, **common)
            yield cname, pds, vis, rvis, common

    @_timed
    def partition_debug(self, model, cell_rad, epsilon, do_wgridding, double_accum):
        """Per-partition debug products for mosaic misfit analysis (D23 aid).

        For each of this band's partitions: re-grid the stored ``VIS`` into a
        per-partition dirty, grid the residual visibilities
        ``VIS - G(B_p * model)``, and accumulate the vis-space misfit
        ``chi2 = sum(w |V - Vmodel|^2)`` over unflagged samples. Output size
        scales with npart * image size.
        """
        # deferred: worker-side only; keeps driver-side import light
        from ducc0.wgridder.experimental import vis2dirty

        out = []
        for cname, pds, vis, rvis, common in self._iter_partition_rvis(model, cell_rad, epsilon, do_wgridding):
            wgt = pds.WEIGHT.values
            mask = pds.MASK.values
            ncorr, ny, nx = model.shape
            dirty_p = np.zeros((ncorr, ny, nx))
            resid_p = np.zeros((ncorr, ny, nx))
            chi2 = np.zeros(ncorr)
            for c in range(ncorr):
                chi2[c] = float(np.sum(wgt[c] * np.abs(rvis[c]) ** 2 * mask))
                for v, im in ((vis[c], dirty_p), (rvis[c], resid_p)):
                    vis2dirty(
                        vis=v,
                        wgt=wgt[c],
                        # mask comes from `common`
                        npix_x=nx,
                        npix_y=ny,
                        double_precision_accumulation=double_accum,
                        dirty=im[c].T,
                        **common,
                    )
            out.append(
                {
                    "name": cname,
                    "field": pds.attrs.get("field_name", ""),
                    "wsum": np.asarray(pds.attrs["wsum"], dtype=float),
                    "chi2": chi2,
                    "ndata": float(mask.sum()),
                    "dirty": dirty_p,
                    "residual": resid_p,
                    "amodel": pds.BEAM.values * model,
                }
            )
        return out

    @_timed
    def partition_chi2(self, model, cell_rad, epsilon, do_wgridding):
        """Per-partition vis-space chi2 against the current model (per-iteration debug).

        Degrid-only (no image outputs): cheap enough to run every major cycle.
        Returns plain JSON-serialisable dicts.
        """
        out = []
        for cname, pds, _vis, rvis, _common in self._iter_partition_rvis(model, cell_rad, epsilon, do_wgridding):
            wgt = pds.WEIGHT.values
            mask = pds.MASK.values
            out.append(
                {
                    "name": cname,
                    "field": str(pds.attrs.get("field_name", "")),
                    "chi2": [float(np.sum(wgt[c] * np.abs(rvis[c]) ** 2 * mask)) for c in range(model.shape[0])],
                    "ndata": float(mask.sum()),
                    "wsum": [float(x) for x in np.atleast_1d(pds.attrs["wsum"])],
                }
            )
        return out

    @_timed
    def partition_uvprofile(self, model, cell_rad, epsilon, do_wgridding, nbins):
        """Baseline-length-binned weighted residual power per partition (debug).

        Returns plain JSON-serialisable dicts (see :func:`_uv_profile`).
        """
        out = []
        for cname, pds, _vis, rvis, _common in self._iter_partition_rvis(model, cell_rad, epsilon, do_wgridding):
            edges, power, weight, count = _uv_profile(
                pds.UVW.values, pds.FREQ.values, pds.WEIGHT.values, pds.MASK.values, rvis, nbins
            )
            out.append(
                {
                    "name": cname,
                    "field": str(pds.attrs.get("field_name", "")),
                    "uvdist_edges_lambda": edges.tolist(),
                    "resid_power": power.tolist(),
                    "weight": weight.tolist(),
                    "count": count.tolist(),
                }
            )
        return out

    # --- telemetry ---

    def stop_capture(self):
        """Write this worker's cProfile/memray captures (``ActorCapture.stop``)."""
        self._capture.stop()

    def take_call_stats(self):
        """This worker's per-call times since the last take (``CallClock.take``)."""
        return self._clock.take()

    def get_mem(self):
        """Post-gc ``task_memory()``: RSS split into anon and shm (docs/wiki/memory-and-ray.md)."""
        # deferred: telemetry-only, worker-side
        import gc

        gc.collect()
        return task_memory()

    def get_memory_mb(self):
        """RSS/USS in MB (rss includes shared pages; uss is private only)."""
        # deferred: telemetry-only, worker-side
        import psutil

        info = psutil.Process().memory_full_info()
        return {"rss": info.rss / 1e6, "uss": info.uss / 1e6}


class BandWorkerPool:
    """Dispatch image cubes to one local implementation or one Ray actor per band.

    Call :meth:`load_bands` before requesting residuals or diagnostics.
    Initialize the Hessian and wavelet transforms separately as needed.
    Each initialization replaces that role's state for every user of the pool.

    Args:
        nband: Number of imaging bands.
        nthreads: Number of compute threads per band. A single band applies
            this Numba limit only during worker calls and restores the caller's
            thread count afterwards.
    """

    def __init__(self, nband, nthreads=1):
        self.nband = nband
        self.nthreads_per_band = max(1, nthreads)
        if nband == 1:
            # single band: in-process worker, no Ray overhead
            self._local = _BandWorkerImpl(self.nthreads_per_band, in_process=True)
            self.actors = None
        else:
            # deferred: optional heavy runtime (ray); the single-band local path never needs it
            import ray

            # num_cpus is Ray's *scheduling* resource claim,
            # kept nominal because the workers are thread-pool-bound,
            # not Ray-scheduler-bound: compute concurrency comes from each
            # worker's own numba/FFT thread count, and any claim that scales
            # with nband can exceed the cluster's num_cpus and deadlock on
            # the init ray.get for large enough nband (e.g. the default
            # nworkers=1 driver cluster).
            self._local = None
            worker_cls = ray.remote(num_cpus=1e-2)(_BandWorkerImpl)
            self.actors = [worker_cls.remote(self.nthreads_per_band, True) for _ in range(nband)]
        # driver-side round trip per _map call, paired with the workers' own
        # clocks in call_stats
        self._roundtrip = {}
        # driver work run between a non-blocking dispatch and its ray.get
        # (dual_begin), kept out of the round trip
        self._overlap = {}

    def _map(self, method, per_band_args):
        """Run ``method(*args)`` on every band worker; return per-band results."""
        t0 = time.perf_counter()
        try:
            if self.actors is None:
                with scoped_numba_threads(self.nthreads_per_band):
                    return [getattr(self._local, method)(*per_band_args[0])]
            # deferred: optional heavy runtime (ray)
            import ray

            return ray.get([getattr(a, method).remote(*args) for a, args in zip(self.actors, per_band_args)])
        finally:
            self._roundtrip.setdefault(method, []).append(time.perf_counter() - t0)

    # --- band loading ---

    def load_bands(self, store_url, node_names):
        """Load each band's partition arrays directly from the imaging store.

        Args:
            store_url: Zarr DataTree location accessible to all actors.
            node_names: One band node name per band, in cube order.

        Raises:
            ValueError: If the node count differs from the band count or a
                band lacks the dirty image or its beam-weighted counterpart.
        """
        if len(node_names) != self.nband:
            raise ValueError(f"got {len(node_names)} band nodes for {self.nband} workers")
        self._map("load_band", [(store_url, node_names[b]) for b in range(self.nband)])

    # --- Hessian role ---

    def init_hess(self, partitions_per_band, nx, ny, nx_psf, ny_psf, etas, wsums, eta_mode=None, eta_cap=1e2):
        """Build one PSF-convolution Hessian per band.

        Args:
            partitions_per_band: Partition lists for each band, or ``None``
                to use the data from :meth:`load_bands`.
            nx: Image width in pixels.
            ny: Image height in pixels.
            nx_psf: PSF width in pixels.
            ny_psf: PSF height in pixels.
            etas: Tikhonov coefficients in band order.
            wsums: Normalisation overrides in band order. A ``None`` entry
                uses that band's weight sum.
            eta_mode: Optional spatial regularisation profile.
            eta_cap: Upper bound on the spatial multiplier.

        Raises:
            RuntimeError: If no partition data are supplied or loaded.
        """
        self._map(
            "init_hess",
            [
                (
                    None if partitions_per_band is None else partitions_per_band[b],
                    nx,
                    ny,
                    nx_psf,
                    ny_psf,
                    etas[b],
                    wsums[b],
                    eta_mode,
                    eta_cap,
                )
                for b in range(self.nband)
            ],
        )

    def hess_dot(self, x, out=None):
        """Apply each band's Hessian independently.

        Args:
            x: Input image cube in band, Y, X order.
            out: Optional destination cube with the same shape.

        Returns:
            The transformed cube in ``out`` if supplied.

        Raises:
            ValueError: If the number of input or output bands differs from the pool size.
        """
        # empty, not zeros: every band is overwritten below, and zeroing costs a
        # full pass over the cube -- 1.07 s at 8 bands x 8000^2, paid once per
        # CG iteration on the band-coupled forward path. That makes "every band
        # is overwritten" load-bearing rather than merely true, so check it:
        # _map's local branch returns ONE result whatever nband is (it exists
        # only for nband == 1) and its Ray branch zips against self.actors, so
        # either mismatch would leave uninitialised rows instead of the zeros
        # the old allocation happened to supply.
        if x.shape[0] != self.nband:
            raise ValueError(f"got {x.shape[0]} bands for {self.nband} workers")
        if out is None:
            out = np.empty_like(x)
        nwritten = 0
        for b, res in enumerate(self._map("hess_dot", [(x[b],) for b in range(self.nband)])):
            inplace.copy(out[b], res[0])
            nwritten += 1
        if nwritten != self.nband:
            raise ValueError(f"{nwritten} band results for {self.nband} workers")
        return out

    def get_eta(self, ny, nx):
        """Collect the Tikhonov profiles and broadcast uniform coefficients.

        Args:
            ny: Image height in pixels.
            nx: Image width in pixels.

        Returns:
            A new coefficient cube of shape ``(nband, ny, nx)``.
        """
        out = np.zeros((self.nband, ny, nx))
        for b, e in enumerate(self._map("get_eta", [()] * self.nband)):
            # a profile carries a leading correlation axis; deconv is single-corr
            out[b] = np.asarray(e).reshape(-1, ny, nx)[0] if np.ndim(e) else e
        return out

    def hess_cg(self, rhs, x0, tol, maxit, minit, verbosity):
        """Run independent conjugate gradient solves in parallel across bands.

        Args:
            rhs: Right-hand side in band, Y, X order.
            x0: Initial iterate copied per band, or ``None`` for a zero start.
            tol: Convergence tolerance.
            maxit: Maximum iteration count.
            minit: Minimum iteration count.
            verbosity: Solver logging verbosity.

        Returns:
            The solution cube and a list of convergence records in band order.
        """
        out = np.zeros_like(rhs)
        args = [(rhs[b], None if x0 is None else x0[b], tol, maxit, minit, verbosity) for b in range(self.nband)]
        infos = []
        for b, (res, info) in enumerate(self._map("cg", args)):
            out[b] = res
            infos.append(info)
        return out, infos

    # --- Psi role ---

    def init_psi(self, nx, ny, bases, nlevel):
        """Build a wavelet dictionary and allocate transform buffers per band.

        Args:
            nx: Image width in pixels.
            ny: Image height in pixels.
            bases: Ordered dictionary basis names.
            nlevel: Number of wavelet levels.

        Returns:
            The two packed coefficient dimensions in buffer order,
            ``(nymax, nxmax)`` on the cube operator.
        """
        shapes = self._map("init_psi", [(nx, ny, bases, nlevel)] * self.nband)
        return shapes[0]  # (nxmax, nymax), identical across bands

    def psi_dot(self, x, alphao):
        """Analyse all bands into the supplied coefficient buffer.

        Args:
            x: Image cube in band, Y, X order.
            alphao: Destination with band and basis axes followed by
                the two dimensions returned by :meth:`init_psi`.
        """
        for b, res in enumerate(self._map("psi_dot", [(x[b],) for b in range(self.nband)])):
            alphao[b] = res

    def psi_hdot(self, alpha, xo):
        """Synthesize each image from its packed coefficients.

        Args:
            alpha: Coefficient buffer in the layout used by :meth:`psi_dot`.
            xo: Output image cube in band, Y, X order.
        """
        for b, res in enumerate(self._map("psi_hdot", [(alpha[b],) for b in range(self.nband)])):
            xo[b] = res

    def init_dual(self, dtype=np.float64):
        """Allocate or reset the dual coefficients after :meth:`init_psi`.

        Args:
            dtype: Storage dtype for the per-band duals. Updates use float64.
        """
        self._map("init_dual", [(dtype,)] * self.nband)

    def dual_sum(self, out):
        """Sum the current duals, fetching one band at a time.

        Args:
            out: Destination for one band's worth of coefficient data.
                Previous values are overwritten.
        """
        if self.actors is None:
            out[...] = self._local.dual_value()
            return
        # deferred: optional heavy runtime (ray)
        import ray

        out[...] = 0.0
        for a in self.actors:
            np.add(out, ray.get(a.dual_value.remote()), out=out)

    def dual_begin(self, x, sigma):
        """Start the dual update for each band.

        Pair this with :meth:`dual_finish` before reusing the wavelet
        buffers. A multi-band call dispatches asynchronously so the
        driver can analyse the sum of the images in parallel.

        Args:
            x: Image cube in band, Y, X order.
            sigma: Dual step size.

        Returns:
            A handle for :meth:`dual_finish`. With one band the update runs
            synchronously and the handle contains the analysis coefficients.
        """
        if self.actors is None:
            return self._map("dual_begin", [(x[0], sigma, True)])[0]
        t0 = time.perf_counter()
        refs = [a.dual_begin.remote(x[b], sigma) for b, a in enumerate(self.actors)]
        return t0, time.perf_counter(), refs

    def dual_finish(self, pending, scale, xo):
        """Shrink the held duals and synthesize the extrapolated update.

        Args:
            pending: Handle from the matching :meth:`dual_begin`.
            scale: Per-coefficient shrink factor shared by all bands.
            xo: Output cube for the synthesis of ``2 * v_new - v`` in band, Y, X order.
        """
        if self.actors is not None:
            # deferred: optional heavy runtime (ray)
            import ray

            t0, t_sent, refs = pending
            t_get = time.perf_counter()
            try:
                ray.get(refs)
            finally:
                # the driver's own work between dispatch and ray.get (the
                # band-summed analysis) is not Ray's: record it apart, so the
                # round trip is the time the driver spent on this call
                overlap = t_get - t_sent
                self._roundtrip.setdefault("dual_begin", []).append(time.perf_counter() - t0 - overlap)
                self._overlap.setdefault("dual_begin", []).append(overlap)
            # one copy in the object store, read zero-copy by every worker
            scale = ray.put(scale)
        for b, res in enumerate(self._map("dual_finish", [(scale,)] * self.nband)):
            xo[b] = res

    # --- exact residual role ---

    def residual(self, model, cell_rad, epsilon=1e-7, do_wgridding=True, double_accum=True, out=None):
        """Compute apparent and beam-weighted residuals by exact prediction and gridding.

        Args:
            model: Intrinsic sky model in band, correlation, Y, X order.
            cell_rad: Pixel size in radians.
            epsilon: Requested relative gridder accuracy.
            do_wgridding: Include the non-coplanar baseline correction.
            double_accum: Accumulate gridded values in double precision.
            out: Optional pair of destination cubes with the model shape.

        Returns:
            The apparent residual and the beam-weighted residual used in
            the gradient, in the supplied buffers if given.
        """
        args = [(model[b], cell_rad, epsilon, do_wgridding, double_accum) for b in range(self.nband)]
        results = self._map("residual", args)
        if out is None:
            out = tuple(np.empty((self.nband, *results[0][0].shape)) for _ in range(2))
        res, bres = out
        for b, (r, g) in enumerate(results):
            inplace.copy(res[b], r)
            inplace.copy(bres[b], g)
        return res, bres

    def partition_debug(self, model, cell_rad, epsilon=1e-7, do_wgridding=True, double_accum=True):
        """Regrid stored data and model residuals for each partition.

        Args:
            model: Intrinsic sky model in band, correlation, Y, X order.
            cell_rad: Pixel size in radians.
            epsilon: Requested relative gridder accuracy.
            do_wgridding: Include the non-coplanar baseline correction.
            double_accum: Accumulate gridded values in double precision.

        Returns:
            Partition records grouped by band, including dirty, residual and
            apparent model images, weight sums and visibility misfit.
        """
        args = [(model[b], cell_rad, epsilon, do_wgridding, double_accum) for b in range(self.nband)]
        return self._map("partition_debug", args)

    def partition_chi2(self, model, cell_rad, epsilon=1e-7, do_wgridding=True):
        """Measure visibility misfit without gridding residual images.

        Args:
            model: Intrinsic sky model in band, correlation, Y, X order.
            cell_rad: Pixel size in radians.
            epsilon: Requested relative gridder accuracy.
            do_wgridding: Include the non-coplanar baseline correction.

        Returns:
            Partition records grouped by band with weighted squared residual
            sums per correlation, weight sums and unflagged sample counts.
        """
        args = [(model[b], cell_rad, epsilon, do_wgridding) for b in range(self.nband)]
        return self._map("partition_chi2", args)

    def partition_uvprofile(self, model, cell_rad, epsilon=1e-7, do_wgridding=True, nbins=20):
        """Measure residual power against projected baseline length for correlation zero.

        Args:
            model: Intrinsic sky model in band, correlation, Y, X order.
            cell_rad: Pixel size in radians.
            epsilon: Requested relative gridder accuracy.
            do_wgridding: Include the non-coplanar baseline correction.
            nbins: Number of equal-width bins per partition.

        Returns:
            Partition records grouped by band with bin edges in wavelengths,
            weighted mean residual power, weight sums and counts.
        """
        args = [(model[b], cell_rad, epsilon, do_wgridding, nbins) for b in range(self.nband)]
        return self._map("partition_uvprofile", args)

    # --- telemetry ---

    def call_stats(self):
        """Per-method call statistics since the previous call, then reset.

        Every ``_map`` call reaches each worker once and in order, so the i-th
        worker record of a method pairs with the i-th driver round trip. Per
        method:

        * ``calls``, ``roundtrip_s``: driver wall time from dispatch until
          every band's result is back (``ray.get`` included);
        * ``exec_max_s``: the slowest band's execution summed over calls --
          what the round trip would be if Ray were free;
        * ``exec_mean_s``: one band's execution time, averaged over bands;
          ``exec_max_s - exec_mean_s`` is load imbalance;
        * ``cores``: worker CPU time over execution time, i.e. how many of its
          threads a worker kept busy.

        ``roundtrip_s - exec_max_s`` is the Ray overhead: pickling arguments
        into the object store, reading them in the worker, storing results and
        reading them back. Copying a result into the caller's cube happens
        after ``_map`` returns and is not in any of these; the backward solver's
        own clock (``PrimalDual.clock``) includes it.

        A method dispatched without waiting (``dual_begin``) also has
        ``overlap_s``, the driver's own work between dispatch and ``ray.get``.
        It is excluded from ``roundtrip_s``, which is then the time the driver
        spent dispatching and waiting. The workers may run during the overlap,
        so ``roundtrip_s - exec_max_s`` is no longer the Ray overhead: it is
        negative when the overlap hid the workers' execution.
        """
        if self.actors is None:
            per_band = [self._local.take_call_stats()]
        else:
            # deferred: optional heavy runtime (ray)
            import ray

            per_band = ray.get([a.take_call_stats.remote() for a in self.actors])
        roundtrip, self._roundtrip = self._roundtrip, {}
        overlap, self._overlap = self._overlap, {}
        stats = {}
        for method, rt in roundtrip.items():
            rec = [band.get(method, []) for band in per_band]
            entry = {"calls": len(rt), "roundtrip_s": float(sum(rt))}
            if method in overlap:
                entry["overlap_s"] = float(sum(overlap[method]))
            if all(len(r) == len(rt) for r in rec):
                wall = np.array([[w for w, _ in r] for r in rec])  # (nband, ncall)
                cpu = sum(c for r in rec for _, c in r)
                entry["exec_max_s"] = float(wall.max(axis=0).sum())
                entry["exec_mean_s"] = float(wall.sum(axis=1).mean())
                entry["cores"] = cpu / wall.sum() if wall.sum() > 0 else 0.0
            # else an untimed method (get_eta): the round trip is all there is
            stats[method] = entry
        return stats

    def log_telemetry(self, log):
        """Log and reset the call statistics, then report actor memory usage.

        Args:
            log: Logger receiving informational messages.
        """
        for method, s in self.call_stats().items():
            line = f"band workers {method}: {s['calls']} calls, round trip {s['roundtrip_s']:.1f} s"
            if "overlap_s" in s:
                line += f" (+{s['overlap_s']:.1f} s of driver work overlapped)"
            if "exec_max_s" in s:
                line += f", slowest band {s['exec_max_s']:.1f} s, mean band {s['exec_mean_s']:.1f} s"
                if "overlap_s" not in s:
                    over = s["roundtrip_s"] - s["exec_max_s"]
                    share = 100 * over / s["roundtrip_s"] if s["roundtrip_s"] > 0 else 0.0
                    line += f", Ray overhead {over:.1f} s ({share:.0f}%)"
                line += f", {s['cores']:.1f} cores"
            log.info(line)
        for m in self.get_mem():
            log.info(f"band worker {format_memory(m)}")

    def stop_capture(self):
        """Write every worker's opt-in cProfile/memray captures; no-op in process.

        Call before the run ends: a capture is only written when it is closed.
        """
        if not self.actors:
            return
        # deferred: optional heavy runtime (ray)
        import ray

        ray.get([a.stop_capture.remote() for a in self.actors])

    def get_mem(self):
        """Per-worker post-gc memory telemetry (empty for the local path)."""
        if self.actors is None:
            return []
        # deferred: optional heavy runtime (ray)
        import ray

        return ray.get([a.get_mem.remote() for a in self.actors])

    # --- lifecycle ---

    def shutdown(self):
        """Kill this pool's Ray actors; no-op on the in-process (nband == 1) path.

        Idempotent, so a fixture finaliser and an explicit call can both run.
        Sets ``actors`` to ``[]`` rather than ``None`` on purpose: ``None`` is
        the sentinel for "this pool has an in-process worker", and a shut-down
        multi-band pool is not that -- ``_map`` must fail on it rather than
        quietly run a single band locally.
        """
        if self.actors is None:
            return
        # deferred: optional heavy runtime (ray)
        import ray

        self.stop_capture()
        for a in self.actors:
            ray.kill(a)
        self.actors = []
