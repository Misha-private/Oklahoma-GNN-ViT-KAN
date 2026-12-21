
#!/usr/bin/env python3
"""Build hourly five-variable ML-3DVAR samples for Oklahoma."""

import argparse
import importlib.util
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path("/scratch3/NCEPDEV/da/Miodrag.Rancic/ML_DA_Oklahoma")
STATE = ROOT / "Multivariate_4DVAR/state_bank_v0"
OBS = ROOT / "Multivariate_3DVAR/prepared_data"
OUT = ROOT / "Multivariate_3DVAR/monthly_samples_v0"
REFERENCE = ROOT / "Multivariate_3DVAR/sample_tests_v0"

STATIC = (
    ROOT / "dataset_temperature_2023_corrected/"
    "oklahoma_grid_static.npz"
)
TEMP_SCRIPT = (
    ROOT / "correct_temp_obs/scripts/"
    "build_corrected_temperature_dataset_2023.py"
)

VARIABLES = ("t", "q", "u", "v", "ps")
NY, NX = 171, 331
NGRID = NY * NX
G = 9.80665
RD = 287.05


def load_geometry():
    spec = importlib.util.spec_from_file_location(
        "temperature_geometry", TEMP_SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_obs_bank(month):
    for version in ("v4", "v3"):
        path = OBS / f"fivevar_obs_bank_{month}_{version}.npz"
        if path.exists():
            return path
    raise FileNotFoundError(f"No observation bank for {month}")


def grid_observations(indices, innovations):
    indices = np.asarray(indices, dtype=np.int64)
    innovations = np.asarray(innovations, dtype=np.float32)

    good = (
        np.isfinite(innovations)
        & (indices >= 0)
        & (indices < NGRID)
    )
    indices = indices[good]
    innovations = innovations[good]

    sums = np.bincount(
        indices, weights=innovations, minlength=NGRID
    )
    counts = np.bincount(indices, minlength=NGRID)

    field = np.zeros(NGRID, dtype=np.float32)
    mask = counts > 0
    field[mask] = (sums[mask] / counts[mask]).astype(np.float32)

    return (
        field.reshape(NY, NX),
        mask.astype(np.float32).reshape(NY, NX),
    )


def compare_reference(output, date, hour):
    reference = (
        REFERENCE / f"multivariate_sample_{date}_{hour:02d}.npz"
    )
    if not reference.exists():
        raise FileNotFoundError(reference)

    keys = (
        "background",
        "target_increment",
        "obs_innovation_grid",
        "obs_mask",
    )

    with np.load(reference, allow_pickle=False) as old:
        with np.load(output, allow_pickle=False) as new:
            for key in keys:
                if old[key].shape != new[key].shape:
                    raise RuntimeError(f"Shape mismatch: {key}")

                if not np.array_equal(old[key], new[key]):
                    difference = np.max(
                        np.abs(
                            old[key].astype(np.float64)
                            - new[key].astype(np.float64)
                        )
                    )
                    raise RuntimeError(
                        f"Mismatch in {key}: max diff={difference}"
                    )

                print(f"  PASS: {key} exactly matches reference")

    print("REFERENCE COMPARISON: PASS")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--month", type=str)
    group.add_argument("--date", type=str)
    parser.add_argument("--hour", type=int, default=12)
    parser.add_argument("--compare-reference", action="store_true")
    args = parser.parse_args()

    if args.date:
        date = datetime.strptime(args.date, "%Y%m%d")
        month = args.date[:6]
        if not 0 <= args.hour <= 23:
            raise ValueError("Hour must be between 0 and 23.")
        requested_hours = [
            ((date.day - 1) * 24 + args.hour, args.date, args.hour)
        ]
    else:
        first = datetime.strptime(args.month, "%Y%m")
        month = args.month
        import calendar
        ndays = calendar.monthrange(first.year, first.month)[1]
        requested_hours = [
            ((day - 1) * 24 + hour,
             f"{month}{day:02d}", hour)
            for day in range(1, ndays + 1)
            for hour in range(24)
        ]

    if args.compare_reference and len(requested_hours) != 1:
        raise ValueError(
            "--compare-reference requires --date and --hour"
        )

    obs_file = find_obs_bank(month)
    geometry = load_geometry()
    lat1d, lon1d, lat2d, lon2d = geometry.build_grid()
    tree, latc = geometry.build_nearest_grid_tree(lat2d, lon2d)

    with np.load(STATIC, allow_pickle=False) as d:
        terrain = d["terrain"].astype(np.float64)

    if terrain.shape != (NY, NX):
        raise RuntimeError("Unexpected terrain shape.")

    # Load and index all observations once.
    obs_data = {}
    with np.load(obs_file, allow_pickle=False) as d:
        wind_selected = None
        if "wind_assimilation_raw_index" in d.files:
            wind_selected = np.asarray(
                d["wind_assimilation_raw_index"],
                dtype=np.int64,
            )

        for var in VARIABLES:
            hour_index = np.asarray(d[f"{var}_hour_index"])
            indices = np.arange(len(hour_index), dtype=np.int64)

            if var in ("u", "v") and wind_selected is not None:
                indices = np.intersect1d(
                    indices, wind_selected, assume_unique=True
                )

            # Sort by monthly hour to allow efficient selection.
            order = np.argsort(hour_index[indices], kind="stable")
            indices = indices[order]
            sorted_hours = hour_index[indices]

            obs_data[var] = {
                "hours": sorted_hours,
                "values": np.asarray(d[f"{var}_value"][indices]),
                "lat": np.asarray(d[f"{var}_lat"][indices]),
                "lon": np.asarray(d[f"{var}_lon"][indices]),
                "alt": (
                    np.asarray(d["ps_alt"][indices])
                    if var == "ps" else None
                ),
            }

    destination = OUT / month
    destination.mkdir(parents=True, exist_ok=True)

    print("Observation bank:", obs_file.name)
    print("Output directory:", destination)
    print("Hours requested:", len(requested_hours))

    start = time.perf_counter()
    completed = 0

    # Cache one daily state at a time.
    cached_date = None
    daily_background = None
    daily_analysis = None
    daily_timestamps = None

    for hour_of_month, date, hour in requested_hours:
        if date != cached_date:
            state_file = (
                STATE / date[:4] / f"urma_fivevar_{date}.npz"
            )

            with np.load(state_file, allow_pickle=False) as d:
                channels = tuple(str(x) for x in d["channels"])
                if channels != VARIABLES:
                    raise RuntimeError(
                        f"Unexpected channels: {channels}"
                    )
                daily_background = d["background"].copy()
                daily_analysis = d["analysis"].copy()
                daily_timestamps = d["timestamps"].copy()

            cached_date = date

        background = daily_background[hour]
        analysis = daily_analysis[hour]
        timestamp = str(daily_timestamps[hour])

        if timestamp != f"{date}{hour:02d}":
            raise RuntimeError(
                f"Timestamp mismatch: {timestamp}"
            )

        if background.shape != (5, NY, NX):
            raise RuntimeError("Unexpected background shape.")
        if analysis.shape != background.shape:
            raise RuntimeError("Unexpected analysis shape.")
        if not (
            np.isfinite(background).all()
            and np.isfinite(analysis).all()
        ):
            raise RuntimeError("Nonfinite atmospheric state.")

        target = analysis - background
        obs_grids = np.zeros((5, NY, NX), dtype=np.float32)
        obs_masks = np.zeros((5, NY, NX), dtype=np.float32)

        for k, var in enumerate(VARIABLES):
            bank = obs_data[var]
            lo = np.searchsorted(
                bank["hours"], hour_of_month, side="left"
            )
            hi = np.searchsorted(
                bank["hours"], hour_of_month, side="right"
            )

            values = np.asarray(
                bank["values"][lo:hi], dtype=np.float64
            )
            lat = np.asarray(
                bank["lat"][lo:hi], dtype=np.float64
            )
            lon = np.asarray(
                bank["lon"][lo:hi], dtype=np.float64
            )

            if len(values) == 0:
                raise RuntimeError(
                    f"No {var} observations for {date} {hour:02d}"
                )

            if not (
                np.isfinite(values).all()
                and np.isfinite(lat).all()
                and np.isfinite(lon).all()
            ):
                raise RuntimeError(
                    f"Nonfinite observation data: {var}"
                )

            if np.any(
                (lat < lat1d[0])
                | (lat > lat1d[-1])
                | (lon < lon1d[0])
                | (lon > lon1d[-1])
            ):
                raise RuntimeError(
                    f"Observation outside grid: {var}"
                )

            hxb = geometry.bilinear_sample(
                background[k].astype(np.float64),
                lat, lon, lat1d, lon1d,
            )

            if var == "ps":
                station_alt = np.asarray(
                    bank["alt"][lo:hi], dtype=np.float64
                )
                if not np.isfinite(station_alt).all():
                    raise RuntimeError(
                        "Nonfinite station elevations."
                    )

                z_model = geometry.bilinear_sample(
                    terrain, lat, lon, lat1d, lon1d
                )
                t_model = geometry.bilinear_sample(
                    background[0].astype(np.float64),
                    lat, lon, lat1d, lon1d,
                )

                if np.any(t_model <= 0):
                    raise RuntimeError(
                        "Nonphysical background temperature."
                    )

                hxb = hxb * np.exp(
                    -G * (station_alt - z_model)
                    / (RD * t_model)
                )

            innovation = (
                values - hxb
            ).astype(np.float32)

            nearest = geometry.nearest_grid_indices(
                tree, latc, lat, lon
            )

            field, mask = grid_observations(
                nearest, innovation
            )
            obs_grids[k] = field
            obs_masks[k] = mask

        output = (
            destination
            / f"multivariate_sample_{date}_{hour:02d}.npz"
        )

        np.savez_compressed(
            output,
            background=background,
            target_increment=target,
            obs_innovation_grid=obs_grids,
            obs_mask=obs_masks,
            channels=np.asarray(VARIABLES),
            timestamp=np.asarray(timestamp),
        )

        completed += 1

        if args.compare_reference:
            compare_reference(output, date, hour)

        if completed % 24 == 0 or completed == len(requested_hours):
            elapsed = time.perf_counter() - start
            print(
                f"Completed {completed}/{len(requested_hours)} "
                f"hours; elapsed={elapsed:.2f}s; "
                f"average={elapsed/completed:.3f}s/sample",
                flush=True,
            )

    elapsed = time.perf_counter() - start
    print()
    print("MONTHLY GENERATION COMPLETE")
    print("Samples:", completed)
    print(f"Elapsed time: {elapsed:.2f} s")
    print(f"Average: {elapsed/completed:.3f} s/sample")


if __name__ == "__main__":
    main()

