
#!/usr/bin/env python3
"""Build one diagnostic five-variable Oklahoma ML-3DVAR sample."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path("/scratch3/NCEPDEV/da/Miodrag.Rancic/ML_DA_Oklahoma")
STATE = ROOT / "Multivariate_4DVAR/state_bank_v0"
OBS = ROOT / "Multivariate_3DVAR/prepared_data"
OUT = ROOT / "Multivariate_3DVAR/sample_tests_v0"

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


def load_temperature_geometry():
    spec = importlib.util.spec_from_file_location(
        "temperature_geometry", TEMP_SCRIPT
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def grid_observations(indices, innovations):
    """Average physical innovations at their nearest grid nodes."""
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
        int(len(indices)),
        int(mask.sum()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20230515")
    parser.add_argument("--hour", type=int, default=12)
    args = parser.parse_args()

    if not 0 <= args.hour <= 23:
        raise ValueError("Hour must be between 0 and 23.")

    year = args.date[:4]
    month = args.date[:6]
    day = int(args.date[6:8])

    # Observation-bank indices are hours within the month.
    hour_of_month = (day - 1) * 24 + args.hour

    state_file = (
        STATE / year / f"urma_fivevar_{args.date}.npz"
    )

    # May 2023 validation bank; other months may use v3.
    # Prefer the validated v4 archive where available;
    # otherwise use the existing v3 archive.
    obs_file_v4 = OBS / f"fivevar_obs_bank_{month}_v4.npz"
    obs_file_v3 = OBS / f"fivevar_obs_bank_{month}_v3.npz"

    if obs_file_v4.exists():
        obs_file = obs_file_v4
    elif obs_file_v3.exists():
        obs_file = obs_file_v3
    else:
        raise FileNotFoundError(
            f"No observation bank found for {month}"
        )

    if not state_file.exists():
        raise FileNotFoundError(state_file)
    if not obs_file.exists():
        raise FileNotFoundError(obs_file)
    if not STATIC.exists():
        raise FileNotFoundError(STATIC)

    geometry = load_temperature_geometry()

    lat1d, lon1d, lat2d, lon2d = geometry.build_grid()
    tree, latc = geometry.build_nearest_grid_tree(lat2d, lon2d)

    # Load static model terrain.
    with np.load(STATIC, allow_pickle=False) as d:
        terrain = d["terrain"].astype(np.float64)

    if terrain.shape != (NY, NX):
        raise RuntimeError("Unexpected terrain shape.")
    if not np.isfinite(terrain).all():
        raise RuntimeError("Nonfinite model terrain values.")

    # Load the atmospheric state at the requested hour.
    with np.load(state_file, allow_pickle=False) as d:
        channels = tuple(str(x) for x in d["channels"])

        if channels != VARIABLES:
            raise RuntimeError(
                f"Unexpected channel order: {channels}"
            )

        background = d["background"][args.hour].copy()
        analysis = d["analysis"][args.hour].copy()
        timestamp = str(d["timestamps"][args.hour])

    expected_timestamp = f"{args.date}{args.hour:02d}"

    if timestamp != expected_timestamp:
        raise RuntimeError(
            f"Timestamp mismatch: {timestamp} != "
            f"{expected_timestamp}"
        )

    if background.shape != (5, NY, NX):
        raise RuntimeError("Unexpected background shape.")
    if analysis.shape != background.shape:
        raise RuntimeError("Unexpected analysis shape.")

    if not np.isfinite(background).all():
        raise RuntimeError("Nonfinite background values.")
    if not np.isfinite(analysis).all():
        raise RuntimeError("Nonfinite analysis values.")

    target = analysis - background

    obs_grids = np.zeros((5, NY, NX), dtype=np.float32)
    obs_masks = np.zeros((5, NY, NX), dtype=np.float32)

    print(f"Sample: {args.date} {args.hour:02d} UTC")
    print(f"State timestamp: {timestamp}")
    print(f"Observation hour of month: {hour_of_month}")
    print()

    with np.load(obs_file, allow_pickle=False) as d:
        wind_selected = None

        if "wind_assimilation_raw_index" in d.files:
            wind_selected = np.asarray(
                d["wind_assimilation_raw_index"],
                dtype=np.int64,
            )

        for k, var in enumerate(VARIABLES):
            hour_indices = np.asarray(
                d[f"{var}_hour_index"]
            )

            selected = np.flatnonzero(
                hour_indices == hour_of_month
            )

            if var in ("u", "v") and wind_selected is not None:
                selected = np.intersect1d(
                    selected,
                    wind_selected,
                    assume_unique=True,
                )

            values = np.asarray(
                d[f"{var}_value"][selected],
                dtype=np.float64,
            )
            lat = np.asarray(
                d[f"{var}_lat"][selected],
                dtype=np.float64,
            )
            lon = np.asarray(
                d[f"{var}_lon"][selected],
                dtype=np.float64,
            )

            if len(values) == 0:
                raise RuntimeError(
                    f"No observations for {var} at "
                    f"hour index {hour_of_month}"
                )

            if not (
                np.isfinite(values).all()
                and np.isfinite(lat).all()
                and np.isfinite(lon).all()
            ):
                raise RuntimeError(
                    f"Nonfinite observations/coordinates for {var}"
                )

            if np.any(
                (lat < lat1d[0])
                | (lat > lat1d[-1])
                | (lon < lon1d[0])
                | (lon > lon1d[-1])
            ):
                raise RuntimeError(
                    f"Observation outside Oklahoma grid: {var}"
                )

            # Bilinear interpolation of the background
            # to observation locations.
            hxb = geometry.bilinear_sample(
                background[k].astype(np.float64),
                lat,
                lon,
                lat1d,
                lon1d,
            )

            # Elevation-aware pressure observation operator.
            # Other four variables are unchanged.
            if var == "ps":
                station_alt = np.asarray(
                    d["ps_alt"][selected],
                    dtype=np.float64,
                )

                if not np.isfinite(station_alt).all():
                    raise RuntimeError(
                        "Nonfinite pressure station elevations."
                    )

                z_model = geometry.bilinear_sample(
                    terrain,
                    lat,
                    lon,
                    lat1d,
                    lon1d,
                )

                t_model = geometry.bilinear_sample(
                    background[0].astype(np.float64),
                    lat,
                    lon,
                    lat1d,
                    lon1d,
                )

                if np.any(t_model <= 0):
                    raise RuntimeError(
                        "Nonphysical background temperature."
                    )

                dz = station_alt - z_model

                # Approximate hydrostatic adjustment.
                hxb = hxb * np.exp(
                    -G * dz / (RD * t_model)
                )

            innovation = (
                values - hxb
            ).astype(np.float32)

            # Observation/background diagnostics.
            print(
                f"    OBS: "
                f"min={values.min():12.6g} "
                f"max={values.max():12.6g} "
                f"mean={values.mean():12.6g}"
            )

            print(
                f"    HXB: "
                f"min={hxb.min():12.6g} "
                f"max={hxb.max():12.6g} "
                f"mean={hxb.mean():12.6g}"
            )

            # Map innovations to nearest grid nodes.
            nearest = geometry.nearest_grid_indices(
                tree,
                latc,
                lat,
                lon,
            )

            field, mask, nobs, nnodes = grid_observations(
                nearest,
                innovation,
            )

            obs_grids[k] = field
            obs_masks[k] = mask

            print(
                f"{var:2s}: observations={nobs:5d} "
                f"nodes={nnodes:5d} "
                f"innovation_mean={innovation.mean():12.6g} "
                f"innovation_std={innovation.std():12.6g} "
                f"target_rmse="
                f"{np.sqrt(np.mean(target[k]**2)):12.6g}"
            )

    OUT.mkdir(parents=True, exist_ok=True)

    output = (
        OUT
        / f"multivariate_sample_{args.date}_{args.hour:02d}.npz"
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

    print()
    print("Saved:", output)
    print("background:", background.shape)
    print("target_increment:", target.shape)
    print("obs_innovation_grid:", obs_grids.shape)
    print("obs_mask:", obs_masks.shape)


if __name__ == "__main__":
    main()

