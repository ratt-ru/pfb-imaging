"""Resolve measurement set and output store URIs and prepare local FITS and log directories."""

import fsspec


def set_output_names(
    output_filename: str, product: str, fits_output_folder: str | None = None, log_directory: str | None = None
):
    """Create output directories and append the Stokes product to the output name.

    Args:
        output_filename: Local path or fsspec URL for the output prefix.
        product: Stokes selection, appended in uppercase after an underscore.
        fits_output_folder: Local FITS directory. Defaults to a sibling directory named ``fits`` for local output.
        log_directory: Local log directory. Defaults to a sibling directory named ``logs`` for local output.

    Returns:
        The expanded output prefix, local FITS directory, local log directory
        and product-qualified basename, in that order.

    Raises:
        ValueError: If a non-file URL is missing either local directory.
    """
    if "://" in output_filename:
        protocol = output_filename.split("://")[0]
        prefix = f"{protocol}://"
    else:
        protocol = "file"
        prefix = ""

    fs = fsspec.filesystem(protocol)
    basedir = fs.expand_path("/".join(output_filename.split("/")[:-1]))[0]
    if not fs.exists(basedir):
        fs.makedirs(basedir)

    oname = output_filename.split("/")[-1] + f"_{product.upper()}"

    output_filename = f"{prefix}{basedir}/{oname}"

    if fits_output_folder is not None:
        # this should be a file system
        fs = fsspec.filesystem("file")
        fbasedir = fs.expand_path(fits_output_folder)[0]
        if not fs.exists(fbasedir):
            fs.makedirs(fbasedir)
        fits_output_folder = fbasedir
    else:
        if protocol != "file":
            raise ValueError(f"You must provide a separate fits-output-folder when output protocol is {protocol}")
        fits_output_folder = f"{basedir}/fits"
        if not fs.exists(fits_output_folder):
            fs.makedirs(fits_output_folder)

    if log_directory is not None:
        # this should be a file system
        fs = fsspec.filesystem("file")
        lbasedir = fs.expand_path(log_directory)[0]
        if not fs.exists(lbasedir):
            fs.makedirs(lbasedir)
        log_directory = lbasedir
    else:
        if protocol != "file":
            raise ValueError(f"You must provide a separate log-directory when output protocol is {protocol}")
        log_directory = f"{basedir}/logs"
        if not fs.exists(log_directory):
            fs.makedirs(log_directory)

    return output_filename, fits_output_folder, log_directory, oname


def uri_and_fs(path):
    """Resolve a store path to its fsspec filesystem and absolute URI.

    Relative paths become absolute. Remote stores use fsspec's configured
    credentials. Select MSv4 subtables
    through DataTree nodes. A double colon in a path would make fsspec
    interpret it as a chained URL and could redirect a write.

    Args:
        path: Local path, path-like object or URL. The store need not exist.

    Returns:
        ``(fs, uri)``, where ``uri`` includes the protocol and can be passed
        directly to the filesystem, Zarr or xarray.

    Raises:
        ValueError: If the path contains ``::``.
    """
    path = str(path)
    if "::" in path:
        raise ValueError(
            f"'::' is not supported in a store path ({path!r}). fsspec reads it as chained-URL "
            "syntax and would resolve this to a different location; rename the path."
        )
    fs, root = fsspec.core.url_to_fs(path)
    return fs, fs.unstrip_protocol(root)


def glob_uris(pattern):
    """Expand a glob pattern to absolute, protocol-qualified URIs.

    Args:
        pattern: Path or URL pattern. A trailing slash is ignored.

    Returns:
        A list of matching URIs, empty if nothing matches.

    Raises:
        ValueError: If the pattern contains ``::``.
    """
    pattern = str(pattern).rstrip("/")
    fs, _ = uri_and_fs(pattern)
    return [fs.unstrip_protocol(p) for p in fs.glob(pattern)]
