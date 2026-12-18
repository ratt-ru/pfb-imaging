---
type: Glossary
title: Domain glossary
description: The canonical names for the imaging, weighting and deconvolution concepts and for the ways pfb-imaging is installed and run, with the synonyms to avoid.
tags: [glossary, imager, deconv, datatree, weighting, parallelism, install, extras, container]
timestamp: 2026-12-18T13:57:15Z
last_verified_commit: 6d163c5
---

# Domain glossary

The words this project uses for its own concepts. Use them in code, issues, tests and docs,
and avoid the listed synonyms. Each definition says what a thing is; how it is stored lives in
[imager-pipeline.md](imager-pipeline.md).

**Time block** and **Hessian term** are planned under #401 and are not in the code yet. Until
then a partition has no time slot, and the Hessian has one term per partition.

## The `.dt` and its terms

**Output image**:
One band and one time of the deconvolved sky: the domain that the Hessian and the model are
summed and solved over. Its time axis is separate from the time block.
_Avoid_: band node (that is the storage), image group

**Partition**:
One term of the gradient: the visibilities, weights and beam of one
`(ms, field, spw, baseline group, time block)` slice of an output image's data.
_Avoid_: piece (a piece is the finer pass-1 unit a partition is reduced from), chunk

**Time block**:
The time slot in a partition's identity, one or more scans. It splits an output image's data
for the gradient and does not create an output image.
_Avoid_: time chunk, timeid (that is the output image's time index)

**Hessian term**:
One term of the approximate Hessian: the image-space PSF and beam of the partitions that share
a field, spw and baseline group, summed over their time blocks.
_Avoid_: partition (a Hessian term is coarser), Hessian partition

## Instrument response

**Beam**:
The primary beam: the antennas' direction-dependent response, which attenuates the sky away
from the pointing centre. Never the PSF.
_Avoid_: beam for the PSF, synthesized beam, dirty beam

**PSF**:
The point spread function: the image a unit point source makes through an output image's
sampling and weights, which the dirty and residual images are the sky convolved with. Never
called a beam.
_Avoid_: synthesized beam, dirty beam, beam

## Deconvolution

**Wavelet level**:
One step of a wavelet basis's decomposition, numbered from 1 (finest) to `--nlevels`
(coarsest).
_Avoid_: subband (band is the frequency axis), scale (see noise scale), band

**Detail coefficients**:
The coefficients one wavelet level adds, in three orientations (horizontal, vertical and
diagonal).
_Avoid_: high band, subband

**Approximation coefficients**:
The coarse remainder of a wavelet basis after its last wavelet level.
_Avoid_: low band, smooth

**Coefficient rms**:
The value the l1 reweighting compares a coefficient's magnitude with, estimated from the
update. Coefficients well above it are penalised less than the unweighted threshold, and those
below it up to `1 + rmsfactor` times the unweighted threshold. The default shares the image
estimate across bases. Level mode measures each approximation and detail orientation separately.
_Avoid_: noise scale (that is L2's), sigma, rms_comps in prose

**Denoiser shelf**:
The AIRI denoisers a run chooses from, each trained at one noise level, listed with those
levels in the `--airi-shelf` CSV.
_Avoid_: network list, model shelf (the model is the sky)

**Denoiser noise level**:
The noise standard deviation AIRI assigns to one band's image before each backward step,
estimated from the update. The image is rescaled so it reaches the selected network at that
network's training noise level.
_Avoid_: noise scale (that is L2's), coefficient rms, lambda

## Weighting

**Raw sample**:
One visibility as it was recorded, before channel averaging and baseline-dependent averaging.
_Avoid_: unaveraged visibility (an averaged visibility stands for several raw samples)

**Counts**:
The number of unflagged raw samples that fall in one uv cell. Averaging does not change them;
only a flag does.
_Avoid_: counts for the weight sum (the code called the weight sums "counts" before #432)

**Weight sum**:
The sum of the natural weights of the samples that fall in one uv cell.
_Avoid_: counts

**Density**:
What robust and uniform weighting divide by in each uv cell: the counts or the weight sum,
whichever the run chooses.
_Avoid_: counts grid (that is the uv grid the density lives on), weight grid

**Fit weights**:
The weights a transferred model was fitted with: each visibility's natural weight tapered as
that fit's robust weighting tapered it, relative to its least-tapered uv cell. L2 reweighting
applies this relative taper to each Stokes visibility's propagated thermal precision.
_Avoid_: imaging weights (those are this run's), model weights

**L2 factor**:
The multiplier L2 reweighting applies to one visibility's weight: well below 1 for an outlier,
somewhat above 1 for a small residual, and 1 on average over pure noise.
_Avoid_: tau in prose, robust weight (that is the Briggs weighting), reweighting factor

## Parallelism

**Worker**:
One node of the cluster a run executes on. Reserved for multi-node runs (#399); it is never
a process, a thread or a concurrent task.
_Avoid_: worker for a Ray worker process or a task slot

**Core budget**:
The logical CPU cores a run may use across its cluster (`--ncpu`), shared out afresh by each
pass of the imager. Locally, by default, every logical core the process may use.
_Avoid_: nworkers, nthreads

**Memory budget**:
The memory a run may use across its cluster (`--mem-limit`), shared out afresh by each pass
of the imager against each task's estimated peak.
_Avoid_: mem limit per worker

**Concurrent tasks**:
How many tasks of one pass run at once: as many as both the core budget and the memory
budget allow.
_Avoid_: workers, nworkers

## Installing and running

**Lightweight install**:
pfb-imaging with no extras: the command line and the cab definitions, with every command run by
container fallback. It is the only install on Python 3.10.
_Avoid_: base install, minimal install, CLI-only install

**Full install**:
pfb-imaging with the `full` extra: everything any command needs to run natively, except the
options that need the casacore extra.
_Avoid_: all, the scientific stack (as the name of an install)

**Casacore extra**:
The optional addition to a full install for `--uvw-engine measures` during rephasing,
`hci --target` and named `imager --target` lookups. A full install can rephase with
katpoint, including automatic selection when casacore is unavailable.
_Avoid_: all

**Container fallback**:
Running a command in the published container image because the local install cannot run it.
_Avoid_: remote execution, docker mode
