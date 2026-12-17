#!/usr/bin/env python
"""Check that xarray-ms exposes MSv2 noise as SIGMA_SPECTRUM.

    uv run python scripts/msv4_issues/sigma_not_exposed.py <any.ms>

The variable can come from a stored spectrum or from row SIGMA broadcast
over channels (ratt-ru/xarray-ms#195). Only inspect metadata.
"""

import sys
import warnings

import arcae
import xarray as xr

warnings.filterwarnings("ignore")


def main(ms: str) -> int:
    with arcae.table(ms) as tab:
        sigma_v2 = sorted({"SIGMA", "SIGMA_SPECTRUM"}.intersection(tab.columns()))
    print(f"MSv2 MAIN sigma columns: {sigma_v2}")

    dt = xr.open_datatree(ms, engine="xarray-ms:msv2", partition_schema=["FIELD_ID", "DATA_DESC_ID", "SCAN_NUMBER"])
    try:
        node = next(n for n in dt.subtree if n.attrs.get("type") == "visibility")
        names = sorted(node.ds.data_vars)
    finally:
        dt.close()
    print(f"MSv4 data variables: {names}")
    if sigma_v2 and "SIGMA_SPECTRUM" not in names:
        print("Missing MSv4 SIGMA_SPECTRUM")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
