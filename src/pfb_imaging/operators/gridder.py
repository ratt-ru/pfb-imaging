import numpy as np
from ducc0.fft import r2c
from ducc0.misc import resize_thread_pool
from ducc0.wgridder.experimental import dirty2vis, vis2dirty

from pfb_imaging.utils.l2reweight import accumulate_hist, apply_l2, fit_scales, partition_sums, sample_bins
from pfb_imaging.utils.misc import fitcleanbeam
from pfb_imaging.utils.weighting import counts_to_weights

ifftshift = np.fft.ifftshift
fftshift = np.fft.fftshift


def wgridder_conventions(l0, m0):
    """
    Returns

    flip_u, flip_v, flip_w, x0, y0

    according to the conventions documented here https://github.com/mreineck/ducc/issues/34

    Note that these conventions are stored as dataset attributes in order
    to call the operators acting on datasets with a consistent convention.
    """
    return False, True, False, -l0, -m0


def _ducc_geom(cell_rad, flip_u, flip_v, flip_w, x0, y0, epsilon, do_wgridding, nthreads):
    """The ducc geometry/accuracy keywords shared by a partition's degrid and grid calls."""
    return {
        "pixsize_x": cell_rad,
        "pixsize_y": cell_rad,
        "center_x": x0,
        "center_y": y0,
        "flip_u": flip_u,
        "flip_v": flip_v,
        "flip_w": flip_w,
        "epsilon": epsilon,
        "do_wgridding": do_wgridding,
        "nthreads": nthreads,
    }


def degrid_apparent(uvw, freq, mask, beam, model, geom):
    """Model visibilities ``G(beam * model)`` of one correlation, masked.

    The forward half of every residual on the imager/deconv path: pass 2
    (``grid_partition`` with a model) and ``residual_from_partitions`` both
    call it, so the two compute the same model visibilities.

    Args:
        uvw, freq, mask: The partition's ``(row, 3)``, ``(chan,)`` and ``(row, chan)``.
        beam, model: ``(ny, nx)`` image-grid beam (``B/n``, D22) and model.
        geom: ducc geometry and accuracy keywords (``pixsize_*``, ``center_*``,
            ``flip_*``, ``epsilon``, ``do_wgridding``, ``nthreads``).

    Returns:
        ``(row, chan)`` complex model visibilities.
    """
    return dirty2vis(
        uvw=uvw,
        freq=freq,
        # MUST be masked: xarray-ms lays the data out on a regular
        # (time, baseline) grid and fills absent rows with NaN UVW
        # (see core/imager.py's uvw_mask). Those rows are fully
        # flagged and zero-weighted, so every vis2dirty ignores them --
        # but an unmasked dirty2vis still derives its w range from
        # them, giving a NaN w extent and ducc's "too many w planes".
        mask=mask,
        # (Y, X) product adapted to ducc's x-major input by a zero-copy strided view
        dirty=(beam * model).T,
        divide_by_n=False,
        **geom,
    )


def residual_vis(uvw, freq, mask, vis, beam, model, geom):
    """One Stokes' residual visibilities ``V - G(beam * model)``, zero where masked.

    Formed in the model visibilities' own buffer, so a residual costs one
    vis-sized array. The masked samples are zeroed outright: a NaN VIS under
    the mask leaks through vis2dirty on aarch64, so the mask alone is not
    enough. Shared by ``grid_partition`` and ``l2_partition_histogram``, so the
    two L2 modes see the same residuals.

    Args:
        uvw, freq, mask: The partition's ``(row, 3)``, ``(chan,)`` and ``(row, chan)``.
        vis: ``(row, chan)`` visibilities of one Stokes.
        beam, model: ``(ny, nx)`` image-grid beam and model of that Stokes.
        geom: ducc geometry and accuracy keywords (``_ducc_geom``).

    Returns:
        ``(row, chan)`` complex residual visibilities.
    """
    rvis = degrid_apparent(uvw, freq, mask, beam, model, geom)
    np.subtract(vis, rvis, out=rvis)
    rvis[mask == 0] = 0
    return rvis


def _channel_wsum(wgt, mask):
    """Corr-summed imaging weight per channel over the unflagged samples, float64.

    Summed one Stokes at a time, so no weight-sized temporary is formed.

    Args:
        wgt: ``(corr, row, chan)`` imaging weights.
        mask: ``(row, chan)``, non-zero where unflagged.

    Returns:
        ``(chan,)`` weight sums.
    """
    out = np.zeros(mask.shape[1])
    for c in range(wgt.shape[0]):
        out += np.einsum("rf,rf->f", wgt[c], mask, dtype=np.float64)
    return out


def grid_partition(
    part,
    counts,
    nx,
    ny,
    nx_psf,
    ny_psf,
    cell_rad,
    robustness=None,
    counts_nx=None,
    counts_ny=None,
    counts_cell=None,
    l0=0.0,
    m0=0.0,
    nthreads=1,
    epsilon=1e-7,
    do_wgridding=True,
    double_accum=True,
    do_psf=True,
    overwrite_weight=False,
    model=None,
    l2=None,
    l2_edges=None,
    l2_scales=None,
):
    """Grid one data partition's image-space products with ducc0 (casacore-free).

    Applies imaging weights from a reduced counts grid, then grids the dirty
    image, PSF, its FT and the primary beam. This is the per-partition term of
    the sum-over-partitions Hessian; the caller sums the returned image-space
    products over a band's partitions.

    Args:
        part: Partition dataset with corr-first ``VIS``/``WEIGHT`` ``(corr,row,chan)``,
            ``MASK`` ``(row,chan)``, ``UVW`` ``(row,3)``, ``FREQ`` ``(chan,)`` and
            ``BEAM`` ``(corr, ny, nx)`` already on the output image grid
            (placed by ``stokes2vis.partition_beam`` in pass 2).
        counts: Reduced counts grid ``(ncorr, counts_nx, counts_ny)`` (already passed
            through ``filter_extreme_counts``/``box_sum_counts`` by the caller).
            Ignored when ``robustness`` is ``None``; copied before in-place use.
        nx, ny, nx_psf, ny_psf: Image and PSF sizes.
        cell_rad: Image cell size (rad).
        robustness: Briggs robustness; ``None`` (or ``> 2``) leaves natural weights.
        counts_nx, counts_ny, counts_cell: ``counts`` is the padded uv grid of a
            ``counts_nx`` x ``counts_ny`` image of cell ``counts_cell`` (rad);
            ``counts_cell`` defaults to ``cell_rad`` (weights on the image grid).
        l0, m0: Partition phase-centre offset (rad).
        nthreads, epsilon, do_wgridding, double_accum: gridder controls.
        do_psf: skip the PSF/PSFHAT/PSFPARSN products entirely when False
            (quicklook mode).
        overwrite_weight: compute the imaging weights in ``part.WEIGHT``'s own
            buffer instead of a copy -- for callers that own ``part`` and do
            not need its natural weights afterwards. Saves a vis-sized array.
        model: Optional band model ``(corr, ny, nx)``. When given, the
            residual visibilities ``r = V - G(BEAM * model)`` are formed while
            ``VIS`` is in memory and gridded into ``RESIDUAL``: the same
            quantity as ``DIRTY - G^T W G(BEAM * model)``, but gridded from the
            small residual, so ducc's relative ``epsilon`` applies to it.
        l2: Optional ``l2reweight.L2Config`` (needs ``model``). Each Stokes'
            imaging weights are multiplied by the Student-t factor of its
            residual visibilities before anything is gridded, so DIRTY, PSF and
            RESIDUAL all see the reweighted weights (#432, D72).
        l2_edges: Under ``l2``, the partition's baseline-length bin edges in
            natural log |uv| (``l2reweight.l2_edges``, placed by the driver).
        l2_scales: Under ``l2``, per-Stokes noise scales ``(nbins,)`` (or
            ``None``) pooled over the output image (``scale_per="image"``);
            ``None`` fits them to this partition alone.

    Returns:
        dict with ``DIRTY`` ``(corr,ny,nx)``, ``BEAM`` ``(corr,ny,nx)``,
        ``WSUM`` ``(corr,)`` and the imaging ``WEIGHT`` ``(corr,row,chan)``.
        ``PSF`` ``(corr,ny_psf,nx_psf)``, ``PSFHAT`` ``(corr,ny_psf,nx_psf//2+1)``
        and ``PSFPARSN`` ``(corr,3)`` are present only when ``do_psf``, and
        ``RESIDUAL`` ``(corr,ny,nx)`` only when ``model`` is given. Under ``l2``
        also: ``L2_SCALE`` ``(corr, nbins)``, NaN where a bin's samples kept
        their weights (an empty bin, a zero residual, a Stokes not reweighted);
        ``L2_DOWN`` ``(corr,)``, the fraction of samples down-weighted below
        ``l2reweight.L2_DOWN``; ``WSUM_PRE`` ``(corr,)``, the imaging wsum
        before tau; and ``FREQ_SHIFT``, how far tau moved the channel-weighted
        frequency of the imaging weights (Hz).
        Image-space arrays are (Y, X)-ordered (wiki D19); ducc's x-major
        layout exists only behind transposed views.
    """
    if l2 is not None and (model is None or l2_edges is None):
        raise ValueError("L2 reweighting needs a model to form the residual visibilities, and bin edges")
    resize_thread_pool(nthreads)
    flip_u, flip_v, flip_w, x0, y0 = wgridder_conventions(l0, m0)
    uvw = part.UVW.values
    vis = part.VIS.values
    wgt = part.WEIGHT.values
    # the reweighting reads the natural weights after the imaging weights are formed
    wnat = wgt if l2 is not None else None
    if l2 is not None or not (overwrite_weight and wgt.flags.writeable):
        wgt = wgt.copy()
    mask = part.MASK.values
    freq = part.FREQ.values
    ncorr = part.corr.size

    # imaging weights from the reduced density grid (counts_to_weights mutates
    # both weight and density in place, so pass a copy of the shared grid)
    if robustness is not None:
        wgt = counts_to_weights(
            counts.copy(),
            uvw,
            freq,
            wgt,
            mask,
            counts_nx,
            counts_ny,
            cell_rad if counts_cell is None else counts_cell,
            cell_rad if counts_cell is None else counts_cell,
            robustness,
            usign=1.0 if flip_u else -1.0,
            vsign=1.0 if flip_v else -1.0,
        )

    # the partition BEAM is already on the output image grid: core.imager
    # reduces the pieces' field-centred beams (_concat_pieces, wsum_img-weighted
    # mean, wiki D28) and places the mean once (stokes2vis.partition_beam, #365):
    # (corr, ny, nx), tangent point + target offset and 1/n included. Here it is
    # pure pass-through -- cast to the vis dtype and returned, never used in
    # the gridding itself.
    # ducc templates every real-valued array on the vis dtype: complex64 vis
    # require float32 wgt/dirty buffers (mixing trips an "incorrect data type"
    # assertion), so image buffers follow the precision of the stored data
    real_type = vis.real.dtype

    beam = np.require(part.BEAM.values, dtype=real_type)

    residual = None
    l2_out = {}
    if model is not None:
        geom = _ducc_geom(cell_rad, flip_u, flip_v, flip_w, x0, y0, epsilon, do_wgridding, nthreads)
        model = np.require(model, dtype=real_type)
        residual = np.zeros((ncorr, ny, nx), dtype=real_type)
        if l2 is not None:
            bins = sample_bins(uvw, freq, mask, l2_edges)
            nbins = l2_edges.size - 1
            l2_scale = np.full((ncorr, nbins), np.nan, dtype=real_type)
            l2_down = np.zeros(ncorr)
            # the imaging weights before tau: what the driver predicted (D65)
            wsum_pre = wgt[:, mask.astype(bool)].sum(axis=-1)
            wchan_pre = _channel_wsum(wgt, mask)
        # the residual is gridded first: under L2 it sets each Stokes' final
        # weights, which DIRTY and the PSF below are gridded with
        for c in range(ncorr):
            rvis = residual_vis(uvw, freq, mask, vis[c], beam[c], model[c], geom)
            if l2 is not None:
                if l2_scales is None:
                    scale = fit_scales(partition_sums(bins, wnat[c], rvis, l2.dof, nbins), nbins)
                else:
                    scale = l2_scales[c]
                l2_down[c] = apply_l2(bins, wnat[c], rvis, scale, l2.dof, wgt[c])
                if scale is not None:
                    l2_scale[c] = np.where(scale > 0, scale, np.nan)
            vis2dirty(
                uvw=uvw,
                freq=freq,
                vis=rvis,
                wgt=wgt[c],
                mask=mask,
                npix_x=nx,
                npix_y=ny,
                divide_by_n=False,
                double_precision_accumulation=double_accum,
                dirty=residual[c].T,
                **geom,
            )
            del rvis

    if l2 is not None:
        del bins
        # tau's own move of the channel-weighted frequency; the frequency it moves
        # is D28's (natural weights within each piece), which the caller holds
        wchan_post = _channel_wsum(wgt, mask)
        shift = 0.0
        if wchan_pre.sum() > 0 and wchan_post.sum() > 0:
            shift = float((wchan_post * freq).sum() / wchan_post.sum() - (wchan_pre * freq).sum() / wchan_pre.sum())
        l2_out = {
            "L2_SCALE": l2_scale,
            "L2_DOWN": l2_down,
            "WSUM_PRE": wsum_pre,
            "FREQ_SHIFT": shift,
        }

    wsum = wgt[:, mask.astype(bool)].sum(axis=-1)

    # ducc's x-major world exists only at the vis2dirty seams below via
    # zero-copy transposed views (the hci cfc96b9 pattern)
    dirty = np.zeros((ncorr, ny, nx), dtype=real_type)
    for c in range(ncorr):
        vis2dirty(
            uvw=uvw,
            freq=freq,
            vis=vis[c],
            wgt=wgt[c],
            mask=mask,
            npix_x=nx,
            npix_y=ny,
            pixsize_x=cell_rad,
            pixsize_y=cell_rad,
            center_x=x0,
            center_y=y0,
            epsilon=epsilon,
            flip_u=flip_u,
            flip_v=flip_v,
            flip_w=flip_w,
            do_wgridding=do_wgridding,
            divide_by_n=False,
            nthreads=nthreads,
            double_precision_accumulation=double_accum,
            dirty=dirty[c].T,
        )

    if do_psf:
        # PSF visibilities carry a phase ramp when the field is off image centre:
        # they must be the response of a delta function sitting at the image
        # centre (l0, m0), so that re-gridding with the same center_x/center_y
        # places its peak back at the PSF array's own centre. Predicting from an
        # actual unit-peak image via dirty2vis (rather than a hand-rolled trig
        # formula) guarantees the phase is the exact adjoint of the vis2dirty
        # call below for these same center_x/center_y/flip_* conventions.
        if x0 or y0:
            # match the weight dtype so single-precision runs get complex64 psf_vis
            # (ducc rejects mixed complex128 vis + float32 wgt); (Y, X) raster with
            # the ducc seam behind a zero-copy .T view, as everywhere else
            delta_im = np.zeros((ny, nx), dtype=real_type)
            delta_im[ny // 2, nx // 2] = 1.0
            psf_vis = dirty2vis(
                uvw=uvw,
                freq=freq,
                # masked for the same reason as residual_from_partitions: NaN
                # UVW on xarray-ms's absent-row padding poisons the w range
                mask=mask,
                dirty=delta_im.T,
                pixsize_x=cell_rad,
                pixsize_y=cell_rad,
                center_x=x0,
                center_y=y0,
                epsilon=epsilon,
                flip_u=flip_u,
                flip_v=flip_v,
                flip_w=flip_w,
                do_wgridding=do_wgridding,
                divide_by_n=False,
                nthreads=nthreads,
            )
        else:
            psf_vis = np.broadcast_to(np.ones((1,), dtype=vis.dtype), (uvw.shape[0], freq.size))

        psf = np.zeros((ncorr, ny_psf, nx_psf), dtype=real_type)
        for c in range(ncorr):
            vis2dirty(
                uvw=uvw,
                freq=freq,
                vis=psf_vis,
                wgt=wgt[c],
                mask=mask,
                npix_x=nx_psf,
                npix_y=ny_psf,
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
                nthreads=nthreads,
                double_precision_accumulation=double_accum,
                dirty=psf[c].T,
            )
        psfhat = r2c(ifftshift(psf, axes=(1, 2)), axes=(1, 2), nthreads=nthreads, forward=True, inorm=0)
        # fitcleanbeam returns python floats; keep the products at the data precision
        psfparsn = np.array(fitcleanbeam(psf, level=0.5, pixsize=1.0, yx_order=True), dtype=real_type)

    out = {
        "DIRTY": dirty,
        "BEAM": beam,
        "WSUM": wsum,
        "WEIGHT": wgt,
    }
    if do_psf:
        out["PSF"] = psf
        out["PSFHAT"] = psfhat
        out["PSFPARSN"] = psfparsn
    if residual is not None:
        out["RESIDUAL"] = residual
    out.update(l2_out)
    return out


def l2_partition_histogram(
    part, model, cell_rad, l2_edges, hist, xsum, l0=0.0, m0=0.0, nthreads=1, epsilon=1e-7, do_wgridding=True
):
    """Add one partition's residuals to the per-Stokes histograms of ``image``-mode L2 reweighting.

    The first sweep of ``scale_per="image"`` (#432, D72): the residual
    visibilities are formed exactly as ``grid_partition`` forms them, and only
    their per-bin histograms of ``log10(|r|^2 w_nat)`` are kept.

    Args:
        part: Partition dataset as ``grid_partition`` takes it (natural ``WEIGHT``,
            ``BEAM`` on the image grid).
        model: Band model ``(corr, ny, nx)``.
        cell_rad: Image cell size (rad).
        l2_edges: The image's baseline-length bin edges in natural log |uv|.
        hist: ``(corr, nbins, HIST_NBIN)`` histograms, updated in place.
        xsum: ``(corr, nbins)`` exact ``sum(x)``, updated in place.
        l0, m0, nthreads, epsilon, do_wgridding: as ``grid_partition``.
    """
    resize_thread_pool(nthreads)
    flip_u, flip_v, flip_w, x0, y0 = wgridder_conventions(l0, m0)
    uvw = part.UVW.values
    vis = part.VIS.values
    wnat = part.WEIGHT.values
    mask = part.MASK.values
    freq = part.FREQ.values
    real_type = vis.real.dtype
    beam = np.require(part.BEAM.values, dtype=real_type)
    model = np.require(model, dtype=real_type)
    geom = _ducc_geom(cell_rad, flip_u, flip_v, flip_w, x0, y0, epsilon, do_wgridding, nthreads)
    bins = sample_bins(uvw, freq, mask, l2_edges)
    for c in range(part.corr.size):
        rvis = residual_vis(uvw, freq, mask, vis[c], beam[c], model[c], geom)
        accumulate_hist(bins, wnat[c], rvis, hist[c], xsum[c])
        del rvis


def residual_from_partitions(
    dirty,
    parts,
    model,
    cell_rad,
    nthreads=1,
    epsilon=1e-7,
    do_wgridding=True,
    double_accum=True,
    bdirty=None,
):
    """Recompute a band's residual by summing the exact degrid/grid over partitions.

    The DataTree analogue of ``compute_residual``: it reuses the per-partition
    gridding inputs already stored in pass 2 (``UVW``/``WEIGHT``/``MASK``/
    ``FREQ``/image-grid ``BEAM``) and never recomputes the PSF, so it is cheap
    enough to call once per major cycle. The beam is applied once on the degrid
    side, matching the once-attenuated convention of ``compute_residual`` and of
    the stored ``DIRTY``.

    When ``bdirty`` (the stored ``BDIRTY`` = ``Σ_p beam_p * dirty_p``) is given,
    the beam-attenuated **gradient** residual is accumulated in the same sweep:
    the data-term gradient of ``½‖V − G(B·x)‖²_W`` carries an outer per-partition
    beam, ``Σ_p beam_p·(dirty_p − GᵀWG(beam_p·model))``, which is NOT derivable
    from the apparent (once-attenuated) sum when partitions have distinct beams.
    This is what the forward solver must consume — the Hessian applies the beam
    on both sides (legacy sara's ``residual *= beam``; wiki D23).

    Args:
        dirty: Band-node dirty image ``(corr, ny, nx)`` (sum over partitions,
            un-normalised by wsum, as produced in pass 2).
        parts: Iterable of partition datasets, each with corr-first ``WEIGHT``,
            ``MASK`` ``(row,chan)``, ``UVW`` ``(row,3)``, ``FREQ`` ``(chan,)`` and
            image-grid ``BEAM`` ``(corr,ny,nx)``, plus ``l0``/``m0`` attrs (0 if absent).
        model: Band model image ``(corr, ny, nx)``.
        cell_rad: Image cell size (rad).
        nthreads, epsilon, do_wgridding, double_accum: gridder controls.
        bdirty: Optional beam-attenuated dirty ``Σ_p beam_p * dirty_p``
            ``(corr, ny, nx)`` (the imager's ``BDIRTY`` band product).

    Returns:
        ``residual`` ``(corr, ny, nx)`` = ``dirty - Σ_p G_pᵀ W_p G_p (beam_p * model)``,
        or the tuple ``(residual, bresidual)`` with
        ``bresidual = bdirty - Σ_p beam_p · G_pᵀ W_p G_p (beam_p * model)`` when
        ``bdirty`` is given.
    """
    resize_thread_pool(nthreads)
    ncorr, ny, nx = dirty.shape
    convim = np.zeros_like(dirty)
    bconvim = np.zeros_like(dirty) if bdirty is not None else None
    tmp = np.zeros((ny, nx), dtype=dirty.dtype)
    for part in parts:
        uvw = part.UVW.values
        wgt = part.WEIGHT.values
        mask = part.MASK.values
        freq = part.FREQ.values
        beam = part.BEAM.values
        l0 = part.attrs.get("l0", 0.0)
        m0 = part.attrs.get("m0", 0.0)
        flip_u, flip_v, flip_w, x0, y0 = wgridder_conventions(l0, m0)
        geom = _ducc_geom(cell_rad, flip_u, flip_v, flip_w, x0, y0, epsilon, do_wgridding, nthreads)
        for c in range(ncorr):
            model_vis = degrid_apparent(uvw, freq, mask, beam[c], model[c], geom)
            vis2dirty(
                uvw=uvw,
                freq=freq,
                vis=model_vis,
                wgt=wgt[c],
                mask=mask,
                npix_x=nx,
                npix_y=ny,
                divide_by_n=False,
                double_precision_accumulation=double_accum,
                dirty=tmp.T,
                **geom,
            )
            convim[c] += tmp
            if bconvim is not None:
                # outer per-partition beam of the data-term gradient (D23)
                bconvim[c] += beam[c] * tmp
        # release this partition before the iterator loads the next one, so a
        # streamed `parts` holds one partition at a time (#309)
        del part, uvw, wgt, mask, freq, beam, model_vis

    if bdirty is not None:
        return dirty - convim, bdirty - bconvim
    return dirty - convim
