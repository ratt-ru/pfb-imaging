---
type: Subsystem Notes
title: Image and beam orientation conventions (hci)
description: The measured axis conventions of the wgridder image, the hci cube/FITS header, BeamWizard beam maps and reproject_interp; the post-mortem of the transpose+flip beam hack; the corrected reprojection construction, since retired; and the one beam placement hci and the imager now share.
tags: [hci, beam, orientation, wcs, reproject, wgridder, conventions]
timestamp: 2026-12-11T15:40:43Z
last_verified_commit: fd9c4b1
---

# Image and beam orientation conventions (hci)

Three different array orders coexist on the `hci` beam path. Every historical
alignment bug (including the "hack to get the images to align",
`547458f`/`330bc5d`) came from conflating them. The facts below were **measured**
with synthetic point sources / asymmetric beams, not derived from documentation —
re-run the pinning test (`tests/test_beam_orientation.py`, see Status) before "fixing" anything here.

## 1. The three array orders

| Object | Index order | Axis directions |
|--------|-------------|-----------------|
| ducc wgridder images (`vis2dirty`/`dirty2vis` view of the image) | `arr[ix, iy]`, shape `(nx, ny)` | `ix`: l **descending** (East at low `ix`, RA descending); `iy`: m **ascending** (Dec ascending) |
| Legacy hci cube / FITS data (`cube` dims `(STOKES, FREQ, TIME, Y, X)`; legacy `save_fits` writes `(..., ny, nx)`); **all sky-image working arrays** (`residual`, `dirty`, `psf`, `pbeam`) | `arr[iy, ix]` | `X` coord `out_ras` descending (header `CDELT1 = -cell`); `Y` coord `out_decs` ascending (`CDELT2 = +cell`) |
| `BeamWizard.get_rotation_averaged_beam` maps (meerkat-beams ≥ `616906b`) and `bds` variables (dims `(..., Y, X)`) | `arr[iy, ix]` — FITS convention | direction follows the l/m grid handed in (or the wizard's image grid, which inherits the header's `CDELT` signs) |

The wgridder image and the cube/FITS layer are exactly each other's transpose
(no flips). On the hci path the (Y, X) order is canonical end to end and **no
data-moving transposes exist**: ducc's x-major world is confined to the
`vis2dirty` call sites, which fill the `(ny, nx)` buffers through zero-copy
transposed views (`dirty=buf.T` — ducc accepts strided output; verified to
1e-12 against the C-ordered return path). The other x-major citizen is
`fitcleanbeam` (shared with the imager and restore paths, PA convention defined
by its input axes); `image_item` calls it with `yx_order=True`, which adapts via
an internal zero-copy view and returns bitwise-identical parameters.

With `--output-format xradio`, the cube writes
`(time, frequency, polarization, l, m)`. Its `l` axis follows FITS X and its
`m` axis follows FITS Y. Workers and reductions still use the same image order.
The writer maps slices into the stored axis order and transposes the corresponding
views on writes and on flagged-plane readback. The FITS mean-beam fit uses the
same chunk adapter to read contributing PSFs in (time, Y, X) order from either
layout. Missing integrations are excluded before weighting. Each slab still writes once.
The native layout's metadata and pixels match breifast's
`conform(from_legacy(ds))`, including MJD seconds, with one exception: the
`frequency` coordinate's `channel_width` is the first band's summed `CHAN_WIDTH`.
The planner sums absolute widths over each selected band, using MSv4's
`CHANNEL_WIDTH(frequency)` for an irregular spectral window and the frequency
coordinate's width measure for a regular one. Native output requires a finite,
positive width for every selected channel and a consistent bandwidth across
snapshots of the same band. The driver checks this before replacing the store.
The legacy `channel_width` variable is the spread of the band's channel centres,
which is 0 Hz for a one-channel band, and `from_legacy` copies it. `tests/test_hci_xradio.py` checks rectangular images, time gaps,
flagging, FITS export and, in a joint breifast environment, the reader oracle.
The 0.0.2 schema accepts PSFs on the sky grid. Breifast retains off-grid
PSFs and padded UV products as extra dimensions, which its schema checker
reports (#412).

The optional `weight_grid` is in Fourier space (#360). Its axes `(V, U)` are
cell centres in wavelengths, spaced `1 / (ny_pad * cell_rad)` and
`1 / (nx_pad * cell_rad)`. The Briggs kernels bin `usign * u` and `vsign * v`
(`hci_common.weight_grid_signs`, from the wgridder conventions: `usign = -1`,
`vsign = +1`) after folding each sample onto `vsign * v >= 0`. The kernel's u
axis therefore runs against u, just as the image's X axis runs against l. The
coordinates undo the signs: a sample at `(u, v)` lands in the cell labelled
`(u, v)` or `(-u, -v)`. Only the folded half is stored (`ny_pad // 2` rows).
Before this was pinned, the labels used `+u` and mirrored the grid in u. FITS uses
linear `UU` and `VV` axes, and `UU`'s `CDELT1` is negative like the image's.
HCI bins folded v relative to the exact origin in grid cells. On its even padded grid,
`v = 0` falls in the first stored row for both the density scatter and the weight lookup.
Pinned by `tests/test_stokes2im.py::test_weight_grid_labels_each_sample_by_its_folded_uv`.

## 2. Measured ground truth for the wgridder image

With pfb's fixed convention set `wgridder_conventions(0,0) = (flip_u=False,
flip_v=True, flip_w=False)`, a unit point source at offset (l, m) (l East, m
North) whose visibilities follow

    V(u,v,w) = exp(+2πi (u·l + v·m + w(n-1)) ν / c)

peaks at `(ix, iy) = (nx//2 - l/cell, ny//2 + m/cell)` — i.e. the effective sign
convention of real MS data through this pipeline is the **+2πi** one (the −2πi
convention produces a 180°-rotated image). This is what makes the hci coordinate
assignment (`out_ras` descending along `ix`, `out_decs` ascending along `iy`)
and the legacy `save_fits` transpose (`(..., nx, ny) → (..., ny, nx)`, no flips,
`CDELT1 = -cell`) label the sky correctly — long validated in production.

The hci reference header (`utils/fits.py::hci_fits_header`):
`CTYPE = [RA---SIN, DEC--SIN, ...]`, `CDELT = [-cell_deg, +cell_deg, ...]`,
`CRPIX = [1 + nx//2, 1 + ny//2, ...]`, `CRVAL = radec_new` (the rephased/
barycentre target, **not** the per-scan pointing).

HCI FITS exports of `psf` and `psf2` use the PSF array’s own dimensions for
the reference pixel. On a 6 × 4 PSF from a 12 × 8 image, the phase centre is at
FITS pixel (4, 3), while the sky image is centred at (7, 5).

Any subset of IQUV is accepted, in any order, and its planes are stored in IQUV
order. A FITS STOKES axis is linear, so it labels evenly spaced selections
exactly (IV has CDELT 3). IQV and IUV keep their three planes unpadded. Their
axis falls back to CDELT 1 from the first plane, a `POLAXIS` card names the
true planes, and `imager` and `hci` log a warning before imaging. The Zarr
polarization coordinate and the `.dt` `corr` coordinate always carry the true
labels. A BEAMS table's `POL` column is the 0-based plane index.

HCI's `cube`, `dirty` and `psf` exports carry a BEAMS table of the per-image beams
(`psf_maj`, `psf_min`, `psf_pa`), with `CHAN` indexing the INTEGRATION axis.
`cube_mean`'s table has one beam per band and Stokes, with `CHAN` indexing FREQ.
That beam is the fit to the weighted mean of the unflagged PSFs when `--psf-out`
stored them, and otherwise the same weighted mean of the per-image beam
parameters. A zero-weight image gets the null beam 0, 0, 0.

## 3. BeamWizard semantics that matter here

* `hci_beam_wizard` builds a **BDS-only** `BeamWizard(band=<resolved band>,
  freq_extrapolation="scale")`, as imager and degrid do, so it has no default
  pointing and every call passes one (design-decisions.md D69). Until #402/#417
  it attached the hci scaffold, which made the wizard's pointing default to the
  cube centre: parallactic angles and the injected-transient gain were then
  taken about the cube centre instead of each image's pointing, which is wrong
  for every image whose pointing is not the cube centre (OTF, mosaics).
* `get_rotation_averaged_beam` returns maps in **(Y, X)** order since
  meerkat-beams `616906b` (pinned there by
  `test_rotation_averaged_beam_map_indexes_as_y_x`); with 1D `l`/`m` inputs the
  shape is `(len(m), len(l))`. Before that commit it returned (X, Y) — the era
  in which pfb's `(nx, ny)` buffers were filled from it.
* `bds.X`/`bds.Y` (the MdV beam grid) are **degrees**, centred on 0, ascending
  (`mdv_beams_to_bds`: `degs = margin_deg`, `CRPIX = len//2 + 1`,
  `CDELT = degs[1]-degs[0] > 0`).

## 4. `reproject_interp` semantics (the root of the confusion)

For a 2-axis celestial WCS, astropy/reproject binds the numpy array as
`arr[row, col]` with **col ↔ WCS axis 1 (RA-like)** and **row ↔ WCS axis 2
(Dec-like)** — i.e. arrays must be **(Y, X)-ordered**, and `WCS.array_shape` is
in numpy `(rows, cols)` order. For `RA---SIN` the intermediate coordinate
`(pixel - crpix) * cdelt1` **is l** (a direction cosine, East positive), so a
beam map whose columns run l-ascending is correctly described by a *positive*
`CDELT1` — the output image header has negative `CDELT1` only because its X axis
runs East-to-West.

`reproject_and_interp_beam` / `reproject_and_interp_scat_beam` (pre-fix state at
`9a46876`) violated this three ways — `reproject_and_interp_scat_beam` was
fixed (§6) and survived as hci's `BeamReprojection` until #402 retired it for
meerkat-beams `beam_on_grid` (§7), and `reproject_and_interp_beam`
went uncalled when the zarr-beam branch was deleted (§5) and has since been removed:

1. **Transposed feed** — they pass (X, Y)-ordered `(l, m)` maps, so reproject
   reads the l axis as Dec and the m axis as RA. Measured consequence: with
   identical input/output centres the call degenerates to a pure copy (the array
   stays (X, Y)-ordered while downstream treats the result per its own
   bookkeeping), and a rephasing offset is applied **along the wrong array
   axis** (an eastward `radec_new` offset shifted the map along m).
2. **Target `crpix` off by one** — `[nxo//2, nyo//2]` vs the reference's (and the
   real header's) `[1 + n//2, 1 + n//2]`: every reprojected beam is shifted by
   one pixel in both axes. For a σ≈0.2° Gaussian on 36″ pixels this alone is a
   **4.3 % of peak** error.
3. **Target `CDELT1` sign** — `+cell` instead of the output header's `-cell`, so
   even a correctly-fed map would come out East-West mirrored.

## 5. Why the old transpose+flip hack appeared to work

The hack (`pbeam.transpose(0, 2, 1)` then `[:, ::-1, :]`, `547458f`, now gone from the
codebase) composed with the buggy reprojection to return the beam at `(l, m) = (q, -p)·cell`
where the correct value is at `(-p, -q)·cell` — a 90° rotation composed with a reflection,
which is **identical for a circularly symmetric beam**. The MeerKAT rotation-averaged beam is
nearly circular, so the images "aligned". Measured against an analytic reference:

* circular beam: max error 4.3 % of peak (entirely the 1-pixel `crpix` shift);
* elliptical beam (axial ratio 0.6, PA 30°): max error **21 %** of peak;
* any rephasing offset lands on the wrong axis regardless of beam shape — worst for MeerKLASS
  drift scans, whose per-scan pointings are rephased mostly along RA.

It also silently required `nx == ny`. **The lesson generalises: a symmetric test object cannot
distinguish an orientation bug from correctness.** Validate orientation with an asymmetric beam.

The `[:, ::-1, :]` flip was *not* the physical feed-plane→sky flip. Only the wizard path
survives, so that parity question is owned entirely by meerkat-beams (landmanbester/meerkat-beams#8,
M1 validation) and would have to be re-answered from scratch if raw MdV zarr beams ever came back.

**Interim answer: flip vertically.** pfb depends on meerkat-beams >= 0.4.0rc1, whose
`BeamWizard.flip_y` (default `True`, landmanbester/meerkat-beams#62) negates
the beam-frame `m` after the parallactic rotation, as meerkat-beams'
`docs/beam_orientation_diagram.pdf` says the supplied patterns need. Every pfb beam (imager
`BEAM`/`BEAM_SMALL`, degrid's Mueller beams, hci's `beam_weight`) goes through the renders
that take it, and so does hci's point-evaluated injection gain since meerkat-beams `193dddb`
(§7). The
evidence is an ESO137-006 MeerKAT+ residual diagnostic: with a fixed model the flipped per-scan beams
lowered the residual near the brightest sources by up to 14-19% while `flip_x` was neutral.
It stays a stop-gap until the reference beams are regenerated; the parity is still
meerkat-beams' to settle (landmanbester/meerkat-beams#9 to landmanbester/meerkat-beams#12).

## 6. The corrected construction (validated)

Feed **(Y, X)-ordered** maps; describe the beam grid honestly; make the target
WCS *equal* the real output header:

```python
# beam[iy, ix] on the bds grid, around the pointing centre radec0
wcs_ref.wcs.cdelt = (l_beam[1] - l_beam[0], m_beam[1] - m_beam[0])  # signed, +ve for bds
wcs_ref.wcs.crval = radec0_deg
wcs_ref.wcs.crpix = (1 + (0 - l_beam[0]) / dl, 1 + (0 - m_beam[0]) / dm)

# target = the hci output header, exactly
wcs_target.wcs.cdelt = (-cell_deg, cell_deg)
wcs_target.wcs.crval = radec_new_deg
wcs_target.wcs.crpix = (1 + nx // 2, 1 + ny // 2)

pbeam = reproject_interp((beam_yx, wcs_ref), wcs_target, shape_out=(ny, nx))[0]
# already cube (Y, X)-ordered — used as-is by image_item
```

Validated against the analytic reference: exact (≤ 5e-5, bilinear interpolation
error) for circular and elliptical beams, with and without rephasing, blob
positions land on the predicted output pixels (astropy `world_to_pixel`
cross-check).

## 7. Status

The §6 construction was implemented in `utils/beam.BeamReprojection` (cached per
worker by `hci_common._beam_reprojection`, #358) until #402, when hci moved to the
imager's placement below and `BeamReprojection` and the `reproject` dependency were
deleted (git at `3a344c7`). `beam_for_band` — wizard-only since the zarr branch was deleted —
evaluates the rotation-averaged beam on the coarse `bds` grid about the pointing
`radec` (`pointing_centre=phase_centre=radec`: the grid stays about the pointing,
whose parallactic angles it takes), places it on the image grid about `radec_new`
with `utils/beam.beam_on_image_grid` (the `--target` offset included, which
`BeamReprojection` was never given), and returns cube-ordered `(nstokes, ny, nx)`
maps, filling the Stokes axis in **I, Q, U, V** order
(`sorted(set(product))`) to match the data's Stokes axis (`stokes_expr_funcs`
always emits I, Q, U, V) and the sorted `corr` coordinate of the output dataset.
`image_item` works in
(Y, X) order throughout, so the beam is used as returned and the cube/psf/
beam_weight are written without transposition — the only x-major seams are the
`vis2dirty` calls (zero-copy `dirty=buf.T` views) and the `fitcleanbeam` call
(`yx_order=True`); see §1 and design-decisions.md D19. Non-square images work.
The `.dt` imager+deconv path now follows the same discipline (D20): `.dt` dims
are `("corr", "y", "x")`, the scratch beam is `(m_beam, l_beam)`-ordered, and
its x-major seams are the same two (ducc `.T` views, `fitcleanbeam
yx_order=True`) plus `save_fits(yx_order=True)`.
On the `.dt` path the stored `BEAM` is placed by the same
`utils/beam.beam_on_image_grid`, one path for every partition and every hci image: pfb-model-spec's
`pixel_lm` (East at low x, the map degrid also uses), with the partition's `--target`
offset, handed to meerkat-beams `beam_on_grid` (landmanbester/meerkat-beams#60), which
rotates each pixel to the field's pointing and interpolates bilinearly, 0 outside the
small grid. It replaced a reproject branch for offset partitions and a scipy
interpolator for single-field ones, and agrees with both to 4e-13 of the peak. Before
#355 the single-field branch used ascending x as l and stored the beam mirrored
east-west (design-decisions.md D55).
Pinned by `tests/test_beam_orientation.py` (point-source wgridder orientation,
elliptical-beam placement vs analytic for the shared `beam_on_grid` placement,
with rephasing and non-square output,
`fitcleanbeam` order-invariance), and the refactor was verified bitwise-
equivalent in output against the pre-refactor code on the test MS (cube/psf to
single-precision threading noise ~1e-7; `psf_pa` exactly). The interim
no-reprojection state (`a516530`, the jagged-gain sampling experiment for
breifast#208 — which ruled out coarse sampling as the cause) is gone. So is the
zarr-beam branch, along with its hack and the pre-D19 reproject bugs: `hci`'s
`--beam-model` selects a meerkat-beams band explicitly or per window with `auto` (design-decisions.md D25),
after which `utils/beam.reproject_and_interp_beam` was removed as dead code.

hci's placement against the cube's own pixel convention, rephased and with a
`--target` offset, is pinned by
`tests/test_hci_common.py::test_beam_for_band_places_the_beam_about_pointing_and_target`
(a linear beam, which bilinear placement reproduces exactly, against each pixel's
sky direction worked out independently of `pixel_lm`).

The transient-injection beam is a separate, point-evaluated path with no
orientation content of its own: `beam_gain_for_source` asks the wizard for the power beam of
one Stokes plane at a fixed sky position on the chunk's own `(row, chan)` grid
(`get_time_variable_beamgain` returns `(nchan, ntime)`, expanded onto rows) —
no maps, no reprojection, no transposes. It is taken about the chunk's own
pointing, passed per call (`pointing_centre=`, landmanbester/meerkat-beams#64).
The point gain takes meerkat-beams' interim `flip_y` too, so the injection
gain and `beam_weight` see the same pattern. Until meerkat-beams `193dddb`
`flip_y` reached only the render path (`lm_to_pixel` with an angle), not
`get_source_coordinates`: on the L cube, 0.4 deg off the pointing, the
time-mean point gain was 0.7717 against a rotation-averaged 0.7472 at 1300 MHz,
and centred hci injections came out 0.986-1.036 of the expected flux per
channel. Both paths now give 0.7472, and the same run gives 1.0015-1.0038
(D69). The orientation convention itself stays provisional, meerkat-beams'
to settle.

Sources: `src/pfb_imaging/utils/hci_common.py` (`beam_for_band`,
`beam_gain_for_source`, `build_scaffold`), `utils/fits.py` (`hci_fits_header` for the scaffold),
`src/pfb_imaging/utils/stokes2im.py` (`image_item`), `src/pfb_imaging/utils/beam.py`,
`src/pfb_imaging/utils/beam.py` (`beam_on_image_grid`), meerkat-beams
`utils.beam_on_grid`,
`utils/fits.py` (`save_fits`/`set_wcs`), commits `547458f`, `330bc5d`,
`a516530`; meerkat-beams `616906b` + PR landmanbester/meerkat-beams#8,
`193dddb` (`flip_y` in `get_source_coordinates`, landmanbester/meerkat-beams#64);
ratt-ru/pfb-imaging#263, ratt-ru/breifast#208.
