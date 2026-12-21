#!/usr/bin/env python3
"""
build_corrected_temperature_dataset_2023.py

Build the corrected 2023 Oklahoma hourly T2m ML-DA dataset from:

  1) corrected hourly observation NPZ files produced directly from
     authoritative final_deduplicated_obs_t2m CSV files,
  2) 1-h forecast / 2dvarges GRIB2 fields used as background,
  3) URMA 2dvaranl GRIB2 fields used as reference analysis,
  4) static terrain and land-mask GRIB2 fields.

SCIENTIFIC PURPOSE
------------------
This script is intentionally a controlled modification of the original
Oklahoma temperature dataset builder.

The ONLY scientific change is the source of the observations:

    OLD:
        processed monthly NetCDF -> cleaned monthly obs

    NEW:
        authoritative deduplicated CSV
            -> corrected hourly observation NPZ

Therefore the observation tuple

    (Tobs, LAT, LON, DHR, SAID)

remains associated exactly as it appeared in the authoritative CSV row.

The same:
  - Oklahoma grid
  - background/reference fields
  - GRIB valid-time matching
  - bilinear H(x_b)
  - nearest-grid indexing
  - static fields
  - target definition

are retained from the previous builder.

IMPORTANT TERMINOLOGY
---------------------
The URMA analysis is the REFERENCE ANALYSIS, not atmospheric truth.

Output sample
-------------
sample_YYYYMMDDHH.npz

contains:

    time
    background_t           [171,331]
    analysis_t             [171,331]
    target_increment       [171,331]

    obs_t                  [Nobs]
    obs_lat                [Nobs]
    obs_lon                [Nobs]

    obs_background_t       [Nobs]
    obs_innovation         [Nobs]
    obs_grid_index         [Nobs]

    obs_dhr                [Nobs]
    obs_absdhr             [Nobs]
    obs_said               [Nobs]
    obs_raw_row_index      [Nobs]

Static grid information is saved separately in:

    oklahoma_grid_static.npz

Requirements
------------
Python:
    numpy
    scipy

System:
    wgrib2 available in PATH
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


# ======================================================================
# Oklahoma grid definition -- unchanged from original dataset builder
# ======================================================================

NX = 331
NY = 171
NGRID = NX * NY

LAT0 = 33.500000
LAT1 = 37.325000
DLAT = 0.022500

LON0 = 256.800000
LON1 = 265.710000
DLON = 0.027000


# ======================================================================
# Default paths
# ======================================================================

BASE = Path(
    "/scratch3/NCEPDEV/da/Miodrag.Rancic/ML_DA_Oklahoma"
)

DEFAULT_OBS_ROOT = (
    BASE
    / "correct_temp_obs"
    / "corrected_2023"
)

DEFAULT_GRIB_ROOT = (
    BASE
    / "URMA"
)

DEFAULT_TERRAIN = (
    BASE
    / "static"
    / "nam_smarttopoconus2p5_OK.grb2"
)

DEFAULT_LAND_MASK = (
    BASE
    / "static"
    / "nam_smartmaskconus2p5_OK.grb2"
)

DEFAULT_OUTPUT_ROOT = (
    BASE
    / "dataset_temperature_2023_corrected"
)


# ======================================================================
# Command-line arguments
# ======================================================================

def parse_args():

    p = argparse.ArgumentParser(
        description=(
            "Build corrected 2023 Oklahoma hourly "
            "temperature ML-DA samples."
        )
    )

    p.add_argument(
        "--obs-root",
        default=str(DEFAULT_OBS_ROOT),
        help="Corrected hourly observation archive.",
    )

    p.add_argument(
        "--grib-root",
        default=str(DEFAULT_GRIB_ROOT),
        help=(
            "Root containing Oklahoma 2dvarges "
            "and 2dvaranl GRIB2 files."
        ),
    )

    p.add_argument(
        "--terrain",
        default=str(DEFAULT_TERRAIN),
        help="Static terrain GRIB2 file.",
    )

    p.add_argument(
        "--land-mask",
        default=str(DEFAULT_LAND_MASK),
        help="Static land-mask GRIB2 file.",
    )

    p.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Corrected ML dataset output directory.",
    )

    p.add_argument(
        "--year",
        type=int,
        default=2023,
    )

    p.add_argument(
        "--max-hours",
        type=int,
        default=None,
        help=(
            "Optional debug limit. "
            "Process only first N matched hours."
        ),
    )

    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing sample files.",
    )

    return p.parse_args()


# ======================================================================
# Subprocess helpers
# ======================================================================

def run(cmd):

    out = subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
    )

    return out.stdout


def require_wgrib2():

    exe = shutil.which("wgrib2")

    if exe is None:

        raise RuntimeError(
            "\nwgrib2 was not found in PATH.\n"
            "Load the wgrib2 module/environment before running this script.\n"
        )

    print(f"wgrib2      : {exe}")


# ======================================================================
# GRIB inventory and valid-time matching
# ======================================================================

def inventory(grib_path: Path):

    return run([
        "wgrib2",
        str(grib_path),
    ])


def parse_reference_datetime(line):

    m = re.search(
        r"d=(\d{10})",
        line,
    )

    if not m:
        return None

    return datetime.strptime(
        m.group(1),
        "%Y%m%d%H",
    )


def parse_forecast_offset_hours(line):
    """
    Examples:
        1 hour fcst
        3 hour fcst
        12 hour fcst

    Analysis records receive offset zero.
    """

    m = re.search(
        r"(\d+)\s+hour\s+fcst",
        line,
    )

    if m:
        return int(m.group(1))

    if (
        ":anl:" in line
        or line.rstrip().endswith(":anl:")
    ):
        return 0

    return 0


def valid_datetime_from_inventory_line(line):

    ref = parse_reference_datetime(
        line
    )

    if ref is None:
        return None

    fh = parse_forecast_offset_hours(
        line
    )

    return ref + timedelta(
        hours=fh
    )


def get_tmp_record_line(grib_path: Path):

    lines = inventory(
        grib_path
    ).splitlines()

    candidates = [
        ln
        for ln in lines
        if ":TMP:2 m above ground:" in ln
    ]

    if not candidates:

        candidates = [
            ln
            for ln in lines
            if ":TMP:" in ln
        ]

    if len(candidates) != 1:

        raise RuntimeError(
            f"{grib_path}: expected exactly one TMP record, "
            f"found {len(candidates)}.\n"
            + "\n".join(candidates[:20])
        )

    return candidates[0]


def build_grib_time_index(
    root: Path,
    token: str,
):

    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and token in p.name
    )

    index = {}
    details = []

    for f in files:

        try:

            line = get_tmp_record_line(
                f
            )

            vt = (
                valid_datetime_from_inventory_line(
                    line
                )
            )

            if vt is None:

                details.append(
                    (
                        str(f),
                        "",
                        line,
                        "NO_TIME",
                    )
                )

                continue

            if vt in index:

                raise RuntimeError(
                    f"Duplicate valid time "
                    f"{vt} for {token}:\n"
                    f"  {index[vt]}\n"
                    f"  {f}"
                )

            index[vt] = f

            details.append(
                (
                    str(f),
                    vt.isoformat(),
                    line,
                    "OK",
                )
            )

        except Exception as e:

            details.append(
                (
                    str(f),
                    "",
                    "",
                    f"ERROR: {e}",
                )
            )

    return index, details


# ======================================================================
# GRIB extraction
# ======================================================================

def extract_record_to_float32(
    grib_path: Path,
    match_pattern: str,
):
    """
    Extract one field using wgrib2 binary output.

    Output order is the native Oklahoma grid order used by the
    previous dataset builder.
    """

    with tempfile.NamedTemporaryFile(
        suffix=".bin",
        delete=False,
    ) as tf:

        tmp = Path(tf.name)

    try:

        run([
            "wgrib2",
            str(grib_path),
            "-match",
            match_pattern,
            "-no_header",
            "-bin",
            str(tmp),
        ])

        arr = np.fromfile(
            tmp,
            dtype=np.float32,
        )

    finally:

        try:
            tmp.unlink()

        except FileNotFoundError:
            pass

    if arr.size != NGRID:

        raise RuntimeError(
            f"{grib_path}: extracted "
            f"{arr.size} values, expected "
            f"{NGRID} ({NX} x {NY})."
        )

    return arr.reshape(
        NY,
        NX,
    )


# ======================================================================
# Grid
# ======================================================================

def build_grid():

    lat1d = (
        LAT0
        + np.arange(
            NY,
            dtype=np.float64,
        )
        * DLAT
    )

    lon1d = (
        LON0
        + np.arange(
            NX,
            dtype=np.float64,
        )
        * DLON
    )

    if abs(
        lat1d[-1] - LAT1
    ) > 1.0e-6:

        raise RuntimeError(
            f"Latitude endpoint mismatch: "
            f"{lat1d[-1]} vs {LAT1}"
        )

    if abs(
        lon1d[-1] - LON1
    ) > 1.0e-6:

        raise RuntimeError(
            f"Longitude endpoint mismatch: "
            f"{lon1d[-1]} vs {LON1}"
        )

    lon2d, lat2d = np.meshgrid(
        lon1d,
        lat1d,
    )

    return (
        lat1d,
        lon1d,
        lat2d,
        lon2d,
    )


# ======================================================================
# Observation operator H(x_b)
# ======================================================================

def bilinear_sample(
    field,
    obs_lat,
    obs_lon,
    lat1d,
    lon1d,
):
    """
    Bilinear interpolation on regular Oklahoma grid.

    field shape: [NY, NX]
    """

    fi = (
        obs_lon - lon1d[0]
    ) / DLON

    fj = (
        obs_lat - lat1d[0]
    ) / DLAT

    i0 = np.floor(
        fi
    ).astype(np.int64)

    j0 = np.floor(
        fj
    ).astype(np.int64)

    i0 = np.clip(
        i0,
        0,
        NX - 2,
    )

    j0 = np.clip(
        j0,
        0,
        NY - 2,
    )

    wi = np.clip(
        fi - i0,
        0.0,
        1.0,
    )

    wj = np.clip(
        fj - j0,
        0.0,
        1.0,
    )

    f00 = field[
        j0,
        i0,
    ]

    f10 = field[
        j0,
        i0 + 1,
    ]

    f01 = field[
        j0 + 1,
        i0,
    ]

    f11 = field[
        j0 + 1,
        i0 + 1,
    ]

    return (
        (1.0 - wi)
        * (1.0 - wj)
        * f00

        + wi
        * (1.0 - wj)
        * f10

        + (1.0 - wi)
        * wj
        * f01

        + wi
        * wj
        * f11
    )


# ======================================================================
# Nearest-grid-node mapping
# ======================================================================

def build_nearest_grid_tree(
    lat2d,
    lon2d,
):

    latc = np.mean(
        lat2d
    )

    x = (
        lon2d.ravel()
        * np.cos(
            np.deg2rad(latc)
        )
    )

    y = lat2d.ravel()

    pts = np.column_stack(
        [x, y]
    )

    return (
        cKDTree(pts),
        latc,
    )


def nearest_grid_indices(
    tree,
    latc,
    obs_lat,
    obs_lon,
):

    x = (
        obs_lon
        * np.cos(
            np.deg2rad(latc)
        )
    )

    y = obs_lat

    _, idx = tree.query(
        np.column_stack(
            [x, y]
        ),
        k=1,
    )

    return idx.astype(
        np.int32
    )


# ======================================================================
# Corrected observation reader
# ======================================================================

def load_corrected_obs(
    npz_path: Path,
):

    with np.load(
        npz_path,
        allow_pickle=False,
    ) as d:

        required = [
            "time",
            "obs_t",
            "obs_lat",
            "obs_lon",
            "dhr_hours",
            "absdhr_hours",
            "said",
            "raw_row_index",
        ]

        missing = [
            x
            for x in required
            if x not in d
        ]

        if missing:

            raise RuntimeError(
                f"{npz_path}: missing "
                f"fields {missing}"
            )

        return {
            key: d[key].copy()
            for key in required
        }


def np_datetime64_to_datetime(v):
    """
    Convert scalar/0-D numpy datetime64 to Python datetime.
    """

    v = np.asarray(v).astype("datetime64[s]")

    if v.size != 1:
        raise ValueError(
            f"Expected scalar time, got shape {v.shape}"
        )

    seconds = int(
        v.astype(np.int64).item()
    )

    return datetime(
        1970, 1, 1
    ) + timedelta(seconds=seconds)

# ======================================================================
# Reports
# ======================================================================

def write_inventory_report(
    path: Path,
    bg_details,
    an_details,
):

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        w = csv.writer(f)

        w.writerow([
            "kind",
            "file",
            "valid_time",
            "inventory_line",
            "status",
        ])

        for row in bg_details:

            w.writerow([
                "background",
                *row,
            ])

        for row in an_details:

            w.writerow([
                "analysis",
                *row,
            ])


# ======================================================================
# Atomic sample writer
# ======================================================================

def save_sample_atomic(
    sample_path: Path,
    overwrite: bool,
    **kwargs,
):

    if (
        sample_path.exists()
        and not overwrite
    ):
        return False

    tmp_path = (
        sample_path
        .with_suffix(".tmp")
    )

    with open(
        tmp_path,
        "wb",
    ) as f:

        np.savez_compressed(
            f,
            **kwargs,
        )

    tmp_path.replace(
        sample_path
    )

    return True


# ======================================================================
# Main
# ======================================================================

def main():

    args = parse_args()

    require_wgrib2()

    obs_root = (
        Path(args.obs_root)
        .expanduser()
        .resolve()
    )

    grib_root = (
        Path(args.grib_root)
        .expanduser()
        .resolve()
    )

    terrain_path = (
        Path(args.terrain)
        .expanduser()
        .resolve()
    )

    land_mask_path = (
        Path(args.land_mask)
        .expanduser()
        .resolve()
    )

    output_root = (
        Path(args.output_root)
        .expanduser()
        .resolve()
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )


    print("=" * 78)

    print(
        "BUILD CORRECTED OKLAHOMA TEMPERATURE DATASET"
    )

    print("=" * 78)

    print(
        f"Year         : {args.year}"
    )

    print(
        f"Obs root     : {obs_root}"
    )

    print(
        f"GRIB root    : {grib_root}"
    )

    print(
        f"Terrain      : {terrain_path}"
    )

    print(
        f"Land mask    : {land_mask_path}"
    )

    print(
        f"Output root  : {output_root}"
    )

    print()


    # --------------------------------------------------------------
    # Find corrected hourly observations
    # --------------------------------------------------------------

    obs_files = sorted(
        obs_root.glob(
            f"{args.year}??/"
            f"corrected_t2m_{args.year}??????.npz"
        )
    )

    if not obs_files:

        raise FileNotFoundError(
            f"No corrected observation files "
            f"found under {obs_root}"
        )

    print(
        "Corrected observation files:",
        len(obs_files),
    )


    # --------------------------------------------------------------
    # Build GRIB valid-time indices
    # --------------------------------------------------------------

    print()
    print(
        "Building GRIB valid-time indices..."
    )

    bg_index, bg_details = (
        build_grib_time_index(
            grib_root,
            "2dvarges",
        )
    )

    an_index, an_details = (
        build_grib_time_index(
            grib_root,
            "2dvaranl",
        )
    )


    inventory_report = (
        output_root
        / f"grib_inventory_report_{args.year}.csv"
    )

    write_inventory_report(
        inventory_report,
        bg_details,
        an_details,
    )

    print(
        "Background TMP files indexed:",
        len(bg_index),
    )

    print(
        "Analysis TMP files indexed  :",
        len(an_index),
    )

    print(
        "Inventory report            :",
        inventory_report,
    )


    # --------------------------------------------------------------
    # Grid and static fields
    # --------------------------------------------------------------

    lat1d, lon1d, lat2d, lon2d = (
        build_grid()
    )

    grid_tree, grid_latc = (
        build_nearest_grid_tree(
            lat2d,
            lon2d,
        )
    )


    print()
    print(
        "Reading static fields..."
    )

    terrain = extract_record_to_float32(
        terrain_path,
        ":DIST:",
    )

    land_mask = extract_record_to_float32(
        land_mask_path,
        ":LAND:",
    )


    static_path = (
        output_root
        / "oklahoma_grid_static.npz"
    )

    np.savez_compressed(
        static_path,

        grid_lat=lat2d.astype(
            np.float32
        ),

        grid_lon=lon2d.astype(
            np.float32
        ),

        terrain=terrain.astype(
            np.float32
        ),

        land_mask=land_mask.astype(
            np.float32
        ),
    )

    print(
        "Wrote static grid file:",
        static_path,
    )


    # --------------------------------------------------------------
    # Main processing
    # --------------------------------------------------------------

    manifest_rows = []

    processed = 0
    already_exists = 0

    missing_bg = 0
    missing_an = 0

    total_obs = 0

    innovation_sum = 0.0
    innovation_sq_sum = 0.0

    innovation_abs_sum = 0.0

    innovation_min = np.inf
    innovation_max = -np.inf


    for iobs, obs_file in enumerate(
        obs_files,
        start=1,
    ):

        obs = load_corrected_obs(
            obs_file
        )

        vt = np_datetime64_to_datetime(
            obs["time"]
        )

        if vt.year != args.year:
            continue


        nobs = int(
            obs["obs_t"].size
        )


        # ----------------------------------------------------------
        # Match background/reference at valid time
        # ----------------------------------------------------------

        bg_file = bg_index.get(
            vt
        )

        an_file = an_index.get(
            vt
        )


        if bg_file is None:

            missing_bg += 1

            manifest_rows.append([
                vt.isoformat(),
                vt.strftime("%Y%m"),
                str(obs_file),
                "",
                str(an_file or ""),
                nobs,
                "",
                "MISSING_BACKGROUND",
            ])

            continue


        if an_file is None:

            missing_an += 1

            manifest_rows.append([
                vt.isoformat(),
                vt.strftime("%Y%m"),
                str(obs_file),
                str(bg_file),
                "",
                nobs,
                "",
                "MISSING_ANALYSIS",
            ])

            continue


        # ----------------------------------------------------------
        # Output path
        # ----------------------------------------------------------

        sample_name = (
            f"sample_{vt:%Y%m%d%H}.npz"
        )

        sample_path = (
            output_root
            / sample_name
        )


        if (
            sample_path.exists()
            and not args.overwrite
        ):

            already_exists += 1

            manifest_rows.append([
                vt.isoformat(),
                vt.strftime("%Y%m"),
                str(obs_file),
                str(bg_file),
                str(an_file),
                nobs,
                str(sample_path),
                "EXISTS",
            ])

            continue


        # ----------------------------------------------------------
        # Read background and reference analysis
        # ----------------------------------------------------------

        background = (
            extract_record_to_float32(
                bg_file,
                ":TMP:2 m above ground:",
            )
        )

        analysis = (
            extract_record_to_float32(
                an_file,
                ":TMP:2 m above ground:",
            )
        )

        target = (
            analysis
            - background
        ).astype(
            np.float32
        )


        # ----------------------------------------------------------
        # Corrected observations
        # ----------------------------------------------------------

        obs_t = obs[
            "obs_t"
        ].astype(
            np.float32
        )

        obs_lat = obs[
            "obs_lat"
        ].astype(
            np.float32
        )

        obs_lon = obs[
            "obs_lon"
        ].astype(
            np.float32
        )

        obs_dhr = obs[
            "dhr_hours"
        ].astype(
            np.float32
        )

        obs_absdhr = obs[
            "absdhr_hours"
        ].astype(
            np.float32
        )

        obs_said = obs[
            "said"
        ].copy()

        obs_raw_row_index = obs[
            "raw_row_index"
        ].astype(
            np.int32
        )


        # ----------------------------------------------------------
        # Observation operator H(x_b)
        # ----------------------------------------------------------

        hxb = bilinear_sample(

            background.astype(
                np.float64
            ),

            obs_lat.astype(
                np.float64
            ),

            obs_lon.astype(
                np.float64
            ),

            lat1d,
            lon1d,

        ).astype(
            np.float32
        )


        innovation = (
            obs_t - hxb
        ).astype(
            np.float32
        )


        # ----------------------------------------------------------
        # Nearest grid node
        # ----------------------------------------------------------

        nearest_idx = (
            nearest_grid_indices(

                grid_tree,
                grid_latc,

                obs_lat.astype(
                    np.float64
                ),

                obs_lon.astype(
                    np.float64
                ),

            )
        )


        # ----------------------------------------------------------
        # Basic consistency check
        # ----------------------------------------------------------

        n = nobs

        arrays_to_check = {
            "obs_lat":
                obs_lat,

            "obs_lon":
                obs_lon,

            "obs_dhr":
                obs_dhr,

            "obs_absdhr":
                obs_absdhr,

            "obs_said":
                obs_said,

            "obs_raw_row_index":
                obs_raw_row_index,

            "obs_background_t":
                hxb,

            "obs_innovation":
                innovation,

            "obs_grid_index":
                nearest_idx,
        }


        for name, arr in (
            arrays_to_check.items()
        ):

            if len(arr) != n:

                raise RuntimeError(
                    f"{obs_file}: "
                    f"{name} length={len(arr)}, "
                    f"expected {n}"
                )


        if not np.all(
            np.isfinite(
                innovation
            )
        ):

            raise RuntimeError(
                f"{obs_file}: "
                "nonfinite innovation found"
            )


        # ----------------------------------------------------------
        # Save sample
        # ----------------------------------------------------------

        save_sample_atomic(

            sample_path,
            overwrite=args.overwrite,

            time=np.array(
                vt,
                dtype="datetime64[s]",
            ),

            background_t=background.astype(
                np.float32
            ),

            analysis_t=analysis.astype(
                np.float32
            ),

            target_increment=target,

            obs_t=obs_t,

            obs_lat=obs_lat,

            obs_lon=obs_lon,

            obs_background_t=hxb,

            obs_innovation=innovation,

            obs_grid_index=nearest_idx,

            obs_dhr=obs_dhr,

            obs_absdhr=obs_absdhr,

            obs_said=obs_said,

            obs_raw_row_index=(
                obs_raw_row_index
            ),
        )


        # ----------------------------------------------------------
        # Diagnostics
        # ----------------------------------------------------------

        innov64 = innovation.astype(
            np.float64
        )

        total_obs += nobs

        innovation_sum += float(
            np.sum(
                innov64
            )
        )

        innovation_abs_sum += float(
            np.sum(
                np.abs(
                    innov64
                )
            )
        )

        innovation_sq_sum += float(
            np.sum(
                innov64 ** 2
            )
        )

        if nobs > 0:

            innovation_min = min(
                innovation_min,
                float(
                    np.min(
                        innov64
                    )
                ),
            )

            innovation_max = max(
                innovation_max,
                float(
                    np.max(
                        innov64
                    )
                ),
            )


        manifest_rows.append([
            vt.isoformat(),
            vt.strftime("%Y%m"),
            str(obs_file),
            str(bg_file),
            str(an_file),
            nobs,
            str(sample_path),
            "OK",
        ])


        processed += 1


        if (
            processed == 1
            or processed % 100 == 0
            or iobs == len(obs_files)
        ):

            print(
                f"Processed "
                f"{processed:5d} samples  "
                f"cycle={vt:%Y%m%d%H}  "
                f"nobs={nobs:4d}"
            )


        if (
            args.max_hours is not None
            and processed >= args.max_hours
        ):
            break


    # --------------------------------------------------------------
    # Manifest
    # --------------------------------------------------------------

    manifest = (
        output_root
        / f"dataset_manifest_{args.year}.csv"
    )


    with open(
        manifest,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        w = csv.writer(f)

        w.writerow([
            "valid_time",
            "month",
            "observation_file",
            "background_file",
            "analysis_file",
            "nobs",
            "sample_file",
            "status",
        ])

        w.writerows(
            manifest_rows
        )


    # --------------------------------------------------------------
    # Innovation diagnostics
    # --------------------------------------------------------------

    if total_obs > 0:

        innovation_mean = (
            innovation_sum
            / total_obs
        )

        innovation_mae = (
            innovation_abs_sum
            / total_obs
        )

        innovation_rmse = np.sqrt(
            innovation_sq_sum
            / total_obs
        )

    else:

        innovation_mean = np.nan
        innovation_mae = np.nan
        innovation_rmse = np.nan


    # --------------------------------------------------------------
    # Final summary
    # --------------------------------------------------------------

    print()
    print("=" * 78)
    print("DATASET BUILD COMPLETE")
    print("=" * 78)

    print(
        "Corrected obs files          :",
        len(obs_files),
    )

    print(
        "Samples written              :",
        processed,
    )

    print(
        "Existing samples skipped     :",
        already_exists,
    )

    print(
        "Missing background           :",
        missing_bg,
    )

    print(
        "Missing analysis/reference   :",
        missing_an,
    )

    print(
        "Observations in written data :",
        f"{total_obs:,}",
    )

    print(
        "Innovation mean              :",
        f"{innovation_mean:+.6f} K",
    )

    print(
        "Innovation MAE               :",
        f"{innovation_mae:.6f} K",
    )

    print(
        "Innovation RMSE              :",
        f"{innovation_rmse:.6f} K",
    )

    print(
        "Innovation range             :",
        f"{innovation_min:+.6f} "
        f"to {innovation_max:+.6f} K",
    )

    print(
        "Static file                  :",
        static_path,
    )

    print(
        "Manifest                     :",
        manifest,
    )

    print(
        "Dataset                      :",
        output_root,
    )

    print()

    print(
        "No normalization has been applied."
    )

    print(
        "URMA analysis is used as the "
        "reference analysis, not truth."
    )

    print("=" * 78)


if __name__ == "__main__":
    main()
