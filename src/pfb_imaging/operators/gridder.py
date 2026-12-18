"""Grid weighted visibilities, predict an apparent sky and form exact residuals.

Image arrays use Y, X order. Partition beams already include the projection
factor ``1/n``, so gridding and prediction both disable ducc's division by n.
"""

import numpy as np
from ducc0.fft import r2c
from ducc0.misc import resize_thread_pool
from ducc0.wgridder.experimental import dirty2vis, vis2dirty

from pfb_imaging.utils.gaussian import fitcleanbeam
from pfb_imaging.utils.l2reweight import apply_l2
from pfb_imaging.utils.weighting import counts_to_weights

ifftshift = np.fft.ifftshift
fftshift = np.fft.fftshift


def wgridder_conventions(l0, m0):
    """Translate phase-centre offsets to the ducc gridder convention.

    Args:
        l0: Offset along the l direction cosine.
        m0: Offset along the m direction cosine.

    Returns:
        The U, V and W flip flags and two centre coordinates as
        ``(False, True, False, -l0, -m0)``. Use the same settings for
        prediction and gridding.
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
        uvw: Baseline coordinates in metres, one triple per row.
        freq: Channel frequencies in Hz.
        mask: Unsigned byte array of shape ``(row, chan)``, nonzero for valid samples.
        beam: Effective beam on the image grid, including ``1/n``.
        model: Intrinsic sky image of shape ``(ny, nx)`` for one Stokes parameter.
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
    enough.

    Args:
        uvw: Baseline coordinates in metres, one triple per row.
        freq: Channel frequencies in Hz.
        mask: Unsigned byte array of shape ``(row, chan)``, nonzero for valid samples.
        vis: ``(row, chan)`` visibilities of one Stokes.
        beam: Effective beam on the image grid, including ``1/n``.
        model: Intrinsic sky image of shape ``(ny, nx)`` for one Stokes parameter.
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
    l2_density=None,
    l2_floor=None,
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
        counts: Reduced density grid in plane, U, V order. A single plane
            can serve all correlations. Ignored for natural weighting.
        nx: Image width in pixels.
        ny: Image height in pixels.
        nx_psf: PSF width in pixels.
        ny_psf: PSF height in pixels.
        cell_rad: Image cell size (rad).
        robustness: Briggs robustness, or ``None`` for natural weighting.
        counts_nx: Padded density grid size along U.
        counts_ny: Padded density grid size along V.
        counts_cell: Image cell size defining the density grid in radians.
            Defaults to ``cell_rad``.
        l0: Partition phase-centre offset along l.
        m0: Partition phase-centre offset along m.
        nthreads: Number of gridder threads.
        epsilon: Requested relative gridder accuracy.
        do_wgridding: Include the non-coplanar baseline correction.
        double_accum: Accumulate gridded values in double precision.
        do_psf: skip the PSF/PSFHAT/PSFPARSN products entirely when False
            (quicklook mode).
        overwrite_weight: compute the imaging weights in ``part.WEIGHT``'s own
            buffer instead of a copy -- for callers that own ``part`` and do
            not need its natural weights afterwards. Read-only weights and
            L2 reweighting always use a copy.
        model: Optional band model ``(corr, ny, nx)``. When given, the
            residual visibilities ``r = V - G(BEAM * model)`` are formed while
            ``VIS`` is in memory and gridded into ``RESIDUAL``: the same
            quantity as ``DIRTY - G^T W G(BEAM * model)``, but gridded from the
            small residual, so ducc's relative ``epsilon`` applies to it.
        l2: Optional ``l2reweight.L2Config`` (needs ``model``). Each Stokes'
            imaging weights are multiplied by the Student-t factor of its
            residual visibilities, using the scratch NOISE_SIGMA and the relative fit taper.
            DIRTY, PSF and RESIDUAL all see the reweighted weights (#432, D72).
        l2_density: Under ``l2`` with ``l2.fit_robustness`` set, the applied
            density grid the model's fit weighting is rebuilt from, on the
            ``counts`` grid's geometry. ``None`` means the model was fitted with
            this run's own weighting, so both tapers use the same cell lookup.
        l2_floor: Under ``l2`` with ``l2.fit_robustness`` set, the fit's smallest
            Briggs divisor per density plane (``weighting.briggs_floor``).

    Returns:
        dict with ``DIRTY`` ``(corr,ny,nx)``, ``BEAM`` ``(corr,ny,nx)``,
        ``WSUM`` ``(corr,)`` and the imaging ``WEIGHT`` ``(corr,row,chan)``.
        ``PSF`` ``(corr,ny_psf,nx_psf)``, ``PSFHAT`` ``(corr,ny_psf,nx_psf//2+1)``
        and ``PSFPARSN`` ``(corr,3)`` are present only when ``do_psf``, and
        ``RESIDUAL`` ``(corr,ny,nx)`` only when ``model`` is given. Under ``l2``
        also: ``L2_DOWN`` ``(corr,)``, the fraction of samples down-weighted below
        ``l2reweight.L2_DOWN``; ``WSUM_PRE`` ``(corr,)``, the imaging wsum
        before L2 reweighting, and ``FREQ_SHIFT``, the resulting shift
        in weighted frequency in Hz.

    Raises:
        ValueError: If L2 reweighting lacks the model or required fit
            density or Briggs floor.
    """
    if l2 is not None and model is None:
        raise ValueError("L2 reweighting needs a model to form the residual visibilities")
    if l2 is not None and l2.fit_robustness is not None:
        if l2_floor is None:
            raise ValueError("L2 reweighting against a robust fit needs the fit's Briggs floor")
        if l2_density is None and robustness is None:
            raise ValueError("L2 reweighting against a robust fit needs its density grid under natural weighting")
    resize_thread_pool(nthreads)
    flip_u, flip_v, flip_w, x0, y0 = wgridder_conventions(l0, m0)
    uvw = part.UVW.values
    vis = part.VIS.values
    wgt = part.WEIGHT.values
    if l2 is not None or not (overwrite_weight and wgt.flags.writeable):
        wgt = wgt.copy()
    mask = part.MASK.values
    freq = part.FREQ.values
    ncorr = part.corr.size

    # When the fit used this run's Briggs grid, sample its taper in the same
    # cell lookup that sets the imaging weights. Off-grid samples keep taper 1.
    fit_taper = None
    if l2 is not None and l2.fit_robustness is not None:
        fit_taper = np.ones(wgt.shape, dtype=np.float64)
    counts_geom = dict(
        nx=counts_nx,
        ny=counts_ny,
        cell_size_x=cell_rad if counts_cell is None else counts_cell,
        cell_size_y=cell_rad if counts_cell is None else counts_cell,
        usign=1.0 if flip_u else -1.0,
        vsign=1.0 if flip_v else -1.0,
    )
    if robustness is not None:
        counts_to_weights(
            counts.copy(),
            uvw,
            freq,
            wgt,
            mask,
            robust=robustness,
            **counts_geom,
            fit_taper=fit_taper if l2_density is None else None,
            fit_floor=l2_floor,
        )
    if fit_taper is not None and l2_density is not None:
        counts_to_weights(
            l2_density.copy(),
            uvw,
            freq,
            None,
            mask,
            robust=l2.fit_robustness,
            **counts_geom,
            fit_taper=fit_taper,
            fit_floor=l2_floor,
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
            l2_down = np.zeros(ncorr)
            # the imaging weights before tau: what the driver predicted (D65)
            wsum_pre = wgt[:, mask.astype(bool)].sum(axis=-1)
            wchan_pre = _channel_wsum(wgt, mask)
        # the residual is gridded first: under L2 it sets each Stokes' final
        # weights, which DIRTY and the PSF below are gridded with
        for c in range(ncorr):
            rvis = residual_vis(uvw, freq, mask, vis[c], beam[c], model[c], geom)
            if l2 is not None:
                l2_down[c] = apply_l2(
                    mask,
                    part.NOISE_SIGMA.values[c],
                    rvis,
                    l2.dof,
                    wgt[c],
                    fit_taper=fit_taper[c] if fit_taper is not None else None,
                )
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
        # tau's own move of the channel-weighted frequency; the frequency it moves
        # is D28's (natural weights within each piece), which the caller holds
        wchan_post = _channel_wsum(wgt, mask)
        shift = 0.0
        if wchan_pre.sum() > 0 and wchan_post.sum() > 0:
            shift = float((wchan_post * freq).sum() / wchan_post.sum() - (wchan_pre * freq).sum() / wchan_pre.sum())
        l2_out = {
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
        nthreads: Number of gridder threads.
        epsilon: Requested relative gridder accuracy.
        do_wgridding: Include the non-coplanar baseline correction.
        double_accum: Accumulate gridded values in double precision.
        bdirty: Optional beam-attenuated dirty ``Σ_p beam_p * dirty_p``
            ``(corr, ny, nx)`` (the imager's ``BDIRTY`` band product).

    Returns:
        ``residual`` ``(corr, ny, nx)`` = ``dirty - Σ_p G_pᵀ W_p G_p (beam_p * model)``,
        or the tuple ``(residual, bresidual)`` with
        ``bresidual = bdirty - Σ_p beam_p · G_pᵀ W_p G_p (beam_p * model)`` when
        ``bdirty`` is given.
    """
    # The worker may share the driver's process. Both gridder calls receive
    # nthreads through _ducc_geom, leaving the process-wide DUCC pool alone.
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
