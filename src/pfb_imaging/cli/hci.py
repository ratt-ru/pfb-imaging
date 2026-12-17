from typing import Annotated, Literal

import typer
from hip_cargo import (
    URI,
    Directory,
    ListStr,
    StimelaMeta,
    parse_list_str,
    parse_upath,
    stimela_cab,
    stimela_output,
)


@stimela_cab(
    name="hci",
    info="Make a time and frequency cube of high-cadence images from MSv4 data.",
)
@stimela_output(
    dtype="Directory",
    name="output-dataset",
    info="Basename of output. On a multi-node Ray cluster it must be on a filesystem every node can see.",
    required=True,
    policies={"positional": True},
    must_exist=True,
    mkdir=False,
    path_policies={"write_parent": True},
    metadata={"rich_help_panel": "Output"},
)
@stimela_output(
    dtype="Directory",
    name="log-directory",
    info="Directory to write logs and performance reports to.",
    must_exist=False,
    mkdir=False,
    path_policies={"write_parent": True},
    metadata={"rich_help_panel": "Output"},
)
@stimela_output(
    dtype="Directory",
    name="fits-output-folder",
    info="Optional path to write fits files to. "
    "Written next to output-dataset if not provided. "
    "The same naming conventions apply.",
    must_exist=False,
    mkdir=False,
    path_policies={"write_parent": True},
    metadata={"rich_help_panel": "Output"},
)
@stimela_output(
    dtype="Directory",
    name="numba-cache-dir",
    info="Implicit output ensuring the numba cache location is mounted. "
    "The cache defaults to a per-user directory under /tmp. "
    "Override it by setting the NUMBA_CACHE_DIR environment variable.",
    implicit="/tmp/numba-cache",
    must_exist=False,
    mkdir=False,
    path_policies={"write_parent": True},
)
@stimela_output(
    dtype="Directory",
    name="beam-cache-dir",
    info="Implicit output ensuring the beam cache location is mounted. "
    "The cache defaults to a per-user directory under /tmp. "
    "Override it by setting the MBEAMS_CACHE_DIR environment variable.",
    implicit="/tmp/mbeams-cache",
    must_exist=False,
    path_policies={"write_parent": True},
)
def hci(
    ms: Annotated[
        list[URI],
        typer.Option(
            ...,
            parser=parse_upath,
            help="Path to measurement set",
            rich_help_panel="Input",
        ),
    ],
    output_dataset: Annotated[
        Directory,
        typer.Option(
            ...,
            parser=parse_upath,
            help="Basename of output. On a multi-node Ray cluster it must be on a filesystem every node can see.",
            rich_help_panel="Output",
        ),
        StimelaMeta(
            must_exist=True,
            mkdir=False,
            path_policies={
                "write_parent": True,
            },
        ),
    ],
    product: Annotated[
        str,
        typer.Option(
            help="Stokes parameters to image, for example I or IQUV. Output planes are in alphabetical order.",
            rich_help_panel="Data Selection",
        ),
    ] = "I",
    scan_names: Annotated[
        ListStr | None,
        typer.Option(
            parser=parse_list_str,
            help="Scan names to image. All scans if not set.",
            rich_help_panel="Data Selection",
        ),
    ] = None,
    spw_names: Annotated[
        ListStr | None,
        typer.Option(
            parser=parse_list_str,
            help="Spectral window names to image. All spectral windows if not set.",
            rich_help_panel="Data Selection",
        ),
    ] = None,
    field_names: Annotated[
        ListStr | None,
        typer.Option(
            parser=parse_list_str,
            help="Field names to image. All fields if not set.",
            rich_help_panel="Data Selection",
        ),
    ] = None,
    freq_range: Annotated[
        str | None,
        typer.Option(
            help="Frequency range to image in Hz. Specify as a string with colon delimiter ('1e9:1.1e9').",
            rich_help_panel="Data Selection",
        ),
    ] = None,
    overwrite: Annotated[
        bool,
        typer.Option(
            help="Allow overwrite of output xds",
            rich_help_panel="Control",
        ),
    ] = False,
    transfer_model_from: Annotated[
        str | None,
        typer.Option(
            help="Not supported by hci and refused. Use the degrid app to populate a model column instead.",
            rich_help_panel="Input",
        ),
    ] = None,
    data_column: Annotated[
        str,
        typer.Option(
            help="Data column to image. "
            "Use --model-column to subtract a model. "
            "Legacy sums and differences of two input columns are also accepted. "
            "The gain table corrects these input correlations.",
            rich_help_panel="Data Selection",
        ),
    ] = "DATA",
    data_group: Annotated[
        str,
        typer.Option(
            help="MSv4 data group to read. DATA resolves to its correlated data variable.",
            rich_help_panel="Data Selection",
        ),
    ] = "base",
    model_column: Annotated[
        str | None,
        typer.Option(
            help="Model visibility column in calibrated correlations. "
            "With a gain table, its single direction corrupts this model before subtraction from the data.",
            rich_help_panel="Data Selection",
        ),
    ] = None,
    weight_column: Annotated[
        str | None,
        typer.Option(
            help="Column containing natural weights. Must be the same across MSs",
            rich_help_panel="Data Selection",
        ),
    ] = None,
    sigma_column: Annotated[
        str | None,
        typer.Option(
            help="Initialise natural weights as 1/sigma² from this standard deviation column. "
            "For MSv2 use SIGMA_SPECTRUM, which falls back to SIGMA across channels. "
            "This takes precedence over --weight-column.",
            rich_help_panel="Data Selection",
        ),
    ] = None,
    flag_column: Annotated[
        str,
        typer.Option(
            help="Spectrum or row flag variable. FLAG selects the flag variable of each MSv4 data group.",
            rich_help_panel="Data Selection",
        ),
    ] = "FLAG",
    gain_table: Annotated[
        list[URI] | None,
        typer.Option(
            parser=parse_upath,
            help="Path to a QuartiCal gain term, gains.qc/NET or gains.qc::NET. "
            "Any term name is accepted. "
            "There must be a table for each MS. "
            "glob(ms) and glob(gt) should match up when running from CLI.",
            rich_help_panel="Input",
        ),
    ] = None,
    max_simul_chunks: Annotated[
        int,
        typer.Option(
            help="Maximum number of time blocks the writer holds in memory at once. "
            "Bounds writer memory together with images-per-chunk.",
            rich_help_panel="Performance",
        ),
    ] = 2,
    images_per_chunk: Annotated[
        int,
        typer.Option(
            help="Number of images per TIME chunk of the output cube. "
            "Downstream readers want long time axes. "
            "The writer holds max-simul-chunks such blocks per band in memory.",
            rich_help_panel="Performance",
        ),
    ] = 128,
    spatial_chunk: Annotated[
        int,
        typer.Option(
            help="Y and X chunk of the output cube, in pixels. "
            "A chunk holds images-per-chunk x spatial-chunk^2 float32 values. "
            "Image variables are clipped to the image and PSF variables to the PSF.",
            rich_help_panel="Performance",
        ),
    ] = 128,
    quack: Annotated[
        int,
        typer.Option(
            help="Discard this many timestamps from each end of every scan before forming images.",
            rich_help_panel="Input",
        ),
    ] = 0,
    integrations_per_image: Annotated[
        int,
        typer.Option(
            help="Time integrations per image. Use -1 or 0 to combine all integrations in each scan.",
            rich_help_panel="Imaging",
        ),
    ] = 1,
    channels_per_image: Annotated[
        int,
        typer.Option(
            help="Channels per image. Use -1 or 0 for the full selected spectral window.",
            rich_help_panel="Imaging",
        ),
    ] = -1,
    channels_per_bin: Annotated[
        int,
        typer.Option(
            help="Number of channels per frequency bin for beam correction, deconvolution etc. "
            "This effectively upsamples the frequency resolution when doing beam correction and deconvolution. "
            "Default of -1 results in one bin per output image. "
            "Bins are collapsed via a weighted sum.",
            rich_help_panel="Imaging",
        ),
    ] = -1,
    precision: Annotated[
        Literal["single", "double"],
        typer.Option(
            help="Gridding precision",
            rich_help_panel="Imaging",
        ),
    ] = "double",
    beam_model: Annotated[
        str | None,
        typer.Option(
            help="Primary beam, as a meerkat-beams band name. "
            "Use auto to select the MeerKAT receiver from each full spectral window. "
            "One of U, L or S0 to S4 initialises a BeamWizard from the meerkat-beams band cache. "
            "katbeam is not supported here. "
            "With auto, multi-node clusters need MBEAMS_CACHE_DIR on shared storage.",
            rich_help_panel="Input",
        ),
    ] = None,
    field_of_view: Annotated[
        float,
        typer.Option(
            help="Field of view in degrees",
            rich_help_panel="Imaging",
        ),
    ] = 1.0,
    super_resolution_factor: Annotated[
        float,
        typer.Option(
            help="Will over-sample Nyquist by this factor at max frequency",
            rich_help_panel="Imaging",
        ),
    ] = 1,
    cell_size: Annotated[
        float | None,
        typer.Option(
            help="Cell size in arc-seconds",
            rich_help_panel="Imaging",
        ),
    ] = None,
    nx: Annotated[
        int | None,
        typer.Option(
            help="Number of x pixels",
            rich_help_panel="Imaging",
        ),
    ] = None,
    ny: Annotated[
        int | None,
        typer.Option(
            help="Number of y pixels",
            rich_help_panel="Imaging",
        ),
    ] = None,
    psf_relative_size: Annotated[
        float | None,
        typer.Option(
            help="Relative size of the PSF in pixels. "
            "A value of 1.0 means the PSF will be the same size as the image. "
            "The default is to make the PSF just big enough to extract the PSF parameters. "
            "Ideally requires double sized PSF.",
            rich_help_panel="Imaging",
        ),
    ] = None,
    uv_min: Annotated[
        float | None,
        typer.Option(
            help="Minimum projected baseline in wavelengths at each channel (inclusive).",
            rich_help_panel="Imaging",
        ),
    ] = None,
    uv_max: Annotated[
        float | None,
        typer.Option(
            help="Maximum projected baseline in wavelengths at each channel (inclusive).",
            rich_help_panel="Imaging",
        ),
    ] = None,
    uv_taper: Annotated[
        float | None,
        typer.Option(
            help="Sigma in wavelengths for the inner taper 1 - exp(-0.5 * (uv / sigma)^2).",
            rich_help_panel="Imaging",
        ),
    ] = None,
    robustness: Annotated[
        float | None,
        typer.Option(
            help="Robustness factor for Briggs weighting. None means natural",
            rich_help_panel="Weighting",
        ),
    ] = None,
    target: Annotated[
        str | None,
        typer.Option(
            help="Predefined celestial objects known to astropy. "
            "Or a string in the format 'HH:MM:SS,DD:MM:SS' (note the , delimiter). "
            "The image centre moves to the target. "
            "A named body moves between images, so it needs a single time bin.",
            rich_help_panel="Imaging",
        ),
        StimelaMeta(
            metadata={
                "requires_extra": "casacore",
            },
        ),
    ] = None,
    eta: Annotated[
        float,
        typer.Option(
            help="Value to add to Hessian to make it invertible. "
            "Smaller values tend to fit more noise and make the inversion less stable.",
            rich_help_panel="Imaging",
        ),
    ] = 1e-05,
    output_format: Annotated[
        Literal["legacy", "xradio"],
        typer.Option(
            help="Store the cube in the legacy HCI layout or the XRadio 0.0.2 image layout.",
            rich_help_panel="Output",
        ),
    ] = "legacy",
    psf_out: Annotated[
        bool,
        typer.Option(
            help="Whether to produce output PSF's or not.",
            rich_help_panel="Output",
        ),
    ] = False,
    dirty: Annotated[
        bool,
        typer.Option(
            help="Also compute and write a dirty cube from the data before any model subtraction. "
            "That is A in --data-column A-B, or the data column before --model-column. "
            "Off by default. "
            "Both cubes share flags, weights, gains and the PSF.",
            rich_help_panel="Output",
        ),
    ] = False,
    weight_grid_out: Annotated[
        bool,
        typer.Option(
            help="Write Briggs factors on the occupied half of the padded uv grid, before the per-visibility UV taper. "
            "Requires --robustness and adds half a padded image per Stokes, band and time.",
            rich_help_panel="Output",
        ),
    ] = False,
    natural_grad: Annotated[
        bool,
        typer.Option(
            help="Compute natural gradient. Needs a PSF twice the image size (--psf-relative-size 2).",
            rich_help_panel="Imaging",
        ),
    ] = False,
    inject_transients: Annotated[
        str | None,
        typer.Option(
            help="YAML file containing transients to inject into the data.",
            rich_help_panel="Imaging",
        ),
    ] = None,
    filter_counts_level: Annotated[
        float,
        typer.Option(
            help="Set minimum counts in the uniform weighting grid to the median divided by this value. "
            "This is useful to avoid artificially up-weighting nearly empty uv-cells.",
            rich_help_panel="Weighting",
        ),
    ] = 10.0,
    npix_super: Annotated[
        int,
        typer.Option(
            help="Half-size in pixels of the box used for super-uniform weighting. "
            "Each visibility is normalised by the sum of counts over a (2*npix_super+1)^2 box around its uv-cell. "
            "0 (default) recovers standard uniform weighting. "
            "Combines with robustness to give super-robust weighting.",
            rich_help_panel="Weighting",
        ),
    ] = 0,
    min_padding: Annotated[
        float,
        typer.Option(
            help="Minimum padding to be applied during gridding.",
            rich_help_panel="Imaging",
        ),
    ] = 2.0,
    uvw_engine: Annotated[
        Literal["auto", "measures", "katpoint"],
        typer.Option(
            help="UVW synthesis engine used when rephasing. Auto compares available engines against the recorded UVW.",
            rich_help_panel="Imaging",
        ),
    ] = "auto",
    phase_dir: Annotated[
        str | None,
        typer.Option(
            help="Rephase visibilities to this phase center. "
            "Should be a string in the format 'HH:MM:SS,DD:MM:SS' (note the , delimiter)",
            rich_help_panel="Imaging",
        ),
    ] = None,
    epsilon: Annotated[
        float,
        typer.Option(
            help="Gridder accuracy. Needs at least 1e-6 at single precision and 1e-12 at double.",
            rich_help_panel="WGridder",
        ),
    ] = 1e-05,
    do_wgridding: Annotated[
        bool,
        typer.Option(
            help="Perform w-correction via improved w-stacking",
            rich_help_panel="WGridder",
        ),
    ] = True,
    double_accum: Annotated[
        bool,
        typer.Option(
            help="Accumulate onto grid using double precision. Only has an affect when using single precision.",
            rich_help_panel="WGridder",
        ),
    ] = True,
    ray_address: Annotated[
        str,
        typer.Option(
            help="Address of the ray cluster to connect to. "
            "If not provided, will run locally. "
            "A multi-node cluster needs a filesystem shared by every node. "
            "It must hold the output store, measurement sets, gain terms and transient files.",
            rich_help_panel="Performance",
        ),
    ] = "local",
    nworkers: Annotated[
        int,
        typer.Option(
            help="Number of HciWorker actors. Each reads and images one image at a time.",
            rich_help_panel="Performance",
        ),
    ] = 1,
    nthreads: Annotated[
        int | None,
        typer.Option(
            help="Number of threads per HciWorker actor, used for gridding and FFTs. "
            "Will attempt to use half the available threads by default.",
            rich_help_panel="Performance",
        ),
    ] = None,
    cg_tol: Annotated[
        float,
        typer.Option(
            help="Tolerance of conjugate gradient algorithm",
            rich_help_panel="ConjugateGradient",
        ),
    ] = 0.001,
    cg_maxit: Annotated[
        int,
        typer.Option(
            help="Maximum iterations for conjugate gradient algorithm",
            rich_help_panel="ConjugateGradient",
        ),
    ] = 150,
    object_store_memory: Annotated[
        float | None,
        typer.Option(
            help="Object store memory (in GB) when using the distributed scheduler.",
            rich_help_panel="Performance",
        ),
    ] = None,
    fits_vars: Annotated[
        ListStr | None,
        typer.Option(
            parser=parse_list_str,
            help="Write these variables to fits. "
            "Options are 'cube', 'dirty', 'cube_mean', 'psf', 'psf2', 'beam_weight' and 'weight_grid'. "
            "Time cubes are written per band.",
            rich_help_panel="Output",
        ),
    ] = None,
    wgt_mode: Annotated[
        Literal["l2", "minvar"],
        typer.Option(
            help="Controls how the Stokes weights are computed. "
            "l2 -> use standard Gaussian formula. "
            "minvar -> use minimum between correlations (wsclean Stokes I style).",
            rich_help_panel="Weighting",
        ),
    ] = "l2",
    obs_label: Annotated[
        str | None,
        typer.Option(
            help="Optional observation label to include in the stacked cube.",
            rich_help_panel="Output",
        ),
    ] = None,
    flag_excess_rms: Annotated[
        float,
        typer.Option(
            help="Flag data with RMS values exceeding the median by this factor.",
            rich_help_panel="Imaging",
        ),
    ] = 1.5,
    log_directory: Annotated[
        Directory | None,
        typer.Option(
            parser=parse_upath,
            help="Directory to write logs and performance reports to.",
            rich_help_panel="Output",
        ),
        StimelaMeta(
            must_exist=False,
            mkdir=False,
            path_policies={
                "write_parent": True,
            },
        ),
    ] = None,
    fits_output_folder: Annotated[
        Directory | None,
        typer.Option(
            parser=parse_upath,
            help="Optional path to write fits files to. "
            "Written next to output-dataset if not provided. "
            "The same naming conventions apply.",
            rich_help_panel="Output",
        ),
        StimelaMeta(
            must_exist=False,
            mkdir=False,
            path_policies={
                "write_parent": True,
            },
        ),
    ] = None,
    backend: Annotated[
        Literal["auto", "native", "apptainer", "singularity", "docker", "podman"],
        typer.Option(
            help="Execution backend.",
        ),
        StimelaMeta(
            skip=True,
        ),
    ] = "auto",
    always_pull_images: Annotated[
        bool,
        typer.Option(
            help="Always pull container images, even if cached locally.",
        ),
        StimelaMeta(
            skip=True,
        ),
    ] = False,
):
    """
    Make a time and frequency cube of high-cadence images from MSv4 data.
    """
    params = dict(
        ms=ms,
        product=product,
        scan_names=scan_names,
        spw_names=spw_names,
        field_names=field_names,
        freq_range=freq_range,
        overwrite=overwrite,
        transfer_model_from=transfer_model_from,
        data_column=data_column,
        data_group=data_group,
        model_column=model_column,
        weight_column=weight_column,
        sigma_column=sigma_column,
        flag_column=flag_column,
        gain_table=gain_table,
        max_simul_chunks=max_simul_chunks,
        images_per_chunk=images_per_chunk,
        spatial_chunk=spatial_chunk,
        quack=quack,
        integrations_per_image=integrations_per_image,
        channels_per_image=channels_per_image,
        channels_per_bin=channels_per_bin,
        precision=precision,
        beam_model=beam_model,
        field_of_view=field_of_view,
        super_resolution_factor=super_resolution_factor,
        cell_size=cell_size,
        nx=nx,
        ny=ny,
        psf_relative_size=psf_relative_size,
        uv_min=uv_min,
        uv_max=uv_max,
        uv_taper=uv_taper,
        robustness=robustness,
        target=target,
        eta=eta,
        output_format=output_format,
        psf_out=psf_out,
        dirty=dirty,
        weight_grid_out=weight_grid_out,
        natural_grad=natural_grad,
        inject_transients=inject_transients,
        filter_counts_level=filter_counts_level,
        npix_super=npix_super,
        min_padding=min_padding,
        uvw_engine=uvw_engine,
        phase_dir=phase_dir,
        epsilon=epsilon,
        do_wgridding=do_wgridding,
        double_accum=double_accum,
        ray_address=ray_address,
        nworkers=nworkers,
        nthreads=nthreads,
        cg_tol=cg_tol,
        cg_maxit=cg_maxit,
        object_store_memory=object_store_memory,
        fits_vars=fits_vars,
        wgt_mode=wgt_mode,
        obs_label=obs_label,
        flag_excess_rms=flag_excess_rms,
        output_dataset=output_dataset,
        log_directory=log_directory,
        fits_output_folder=fits_output_folder,
    )

    if backend == "native" or backend == "auto":
        # Only a missing install falls back to the container, so only the
        # imports and the pre-flight are guarded; the core call is not.
        try:
            from hip_cargo.utils.runner import preflight  # noqa: E402

            # Check the extras this run needs and remote must_exist URIs before any work.
            preflight(hci, params)
            from pfb_imaging.core.hci import hci as hci_core  # noqa: E402
        except ImportError as exc:
            # A failed import from this package is a bug, not a missing install.
            if backend == "native" or (exc.name or "").split(".")[0] == "pfb_imaging":
                raise
            typer.echo(f"Cannot run natively ({exc!r}); falling back to a container.", err=True)
        else:
            hci_core(**params)
            return

    # Resolve container image from installed package metadata
    from hip_cargo.utils.config import get_container_image  # noqa: E402
    from hip_cargo.utils.runner import run_in_container  # noqa: E402

    image = get_container_image("pfb-imaging")
    if image is None:
        raise RuntimeError("No Container URL in pfb-imaging metadata.")

    run_in_container(
        hci,
        params,
        image=image,
        backend=backend,
        always_pull_images=always_pull_images,
    )
