
#!/usr/bin/env python3
"""
Direct-data adapter for Oklahoma multivariate GNN+ViT training.

Reads existing daily state files and monthly observation banks.
Does not require hourly intermediate NPZ files for 2022.

Reuses:
  build_multivariate_month_v0.py
  test_multivariate_gnn_vit_v0.py
  train_oklahoma_multivariate_gnn_vit_v0.py
"""

import calendar
from pathlib import Path

import numpy as np
import torch

import build_multivariate_month_v0 as builder
import train_oklahoma_multivariate_gnn_vit_v0 as trainer

from test_multivariate_gnn_vit_v0 import CHANNELS, NY, NX


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

STATE = ROOT / "Multivariate_4DVAR/state_bank_v0"

_cache = {
    "month": None,
    "date": None,
}


def read_month(month):
    """Load monthly observations and initialize grid geometry."""

    if _cache["month"] == month:
        return

    obs_file = builder.find_obs_bank(month)

    geom = builder.load_geometry()

    lat1d, lon1d, lat2d, lon2d = geom.build_grid()

    tree, latc = geom.build_nearest_grid_tree(
        lat2d, lon2d
    )

    with np.load(builder.STATIC, allow_pickle=False) as d:
        terrain = np.asarray(
            d["terrain"], dtype=np.float64
        )

    banks = {}

    with np.load(obs_file, allow_pickle=False) as d:

        wind = (
            np.asarray(
                d["wind_assimilation_raw_index"],
                dtype=np.int64,
            )
            if "wind_assimilation_raw_index" in d.files
            else None
        )

        for var in CHANNELS:

            hours = np.asarray(d[f"{var}_hour_index"])

            indices = np.arange(
                len(hours), dtype=np.int64
            )

            if var in ("u", "v") and wind is not None:
                indices = np.intersect1d(
                    indices,
                    wind,
                    assume_unique=True,
                )

            order = np.argsort(
                hours[indices],
                kind="stable",
            )

            indices = indices[order]

            banks[var] = {
                "hours": hours[indices],
                "values": np.asarray(
                    d[f"{var}_value"][indices]
                ),
                "lat": np.asarray(
                    d[f"{var}_lat"][indices]
                ),
                "lon": np.asarray(
                    d[f"{var}_lon"][indices]
                ),
                "alt": (
                    np.asarray(d["ps_alt"][indices])
                    if var == "ps"
                    else None
                ),
            }

    _cache.update(
        month=month,
        date=None,
        geom=geom,
        lat1d=lat1d,
        lon1d=lon1d,
        tree=tree,
        latc=latc,
        terrain=terrain,
        banks=banks,
    )


def raw_case(token):
    """Construct one hourly sample from original data."""

    stem = Path(token).stem

    date, hour = (
        stem.split("multivariate_sample_")[1]
        .split("_")
    )

    hour = int(hour)
    month = date[:6]

    read_month(month)

    if _cache["date"] != date:

        state_file = (
            STATE
            / date[:4]
            / f"urma_fivevar_{date}.npz"
        )

        with np.load(
            state_file, allow_pickle=False
        ) as d:

            channels = tuple(
                str(v) for v in d["channels"]
            )

            if channels != CHANNELS:
                raise ValueError(
                    "State channel mismatch"
                )

            _cache["background"] = (
                d["background"].copy()
            )

            _cache["analysis"] = (
                d["analysis"].copy()
            )

            _cache["timestamps"] = (
                d["timestamps"].copy()
            )

        _cache["date"] = date

    expected = f"{date}{hour:02d}"

    if str(_cache["timestamps"][hour]) != expected:
        raise ValueError(
            f"Timestamp mismatch: {expected}"
        )

    bg = np.asarray(
        _cache["background"][hour],
        dtype=np.float32,
    )

    anl = np.asarray(
        _cache["analysis"][hour],
        dtype=np.float32,
    )

    if bg.shape != (5, NY, NX):
        raise ValueError("Invalid background shape")

    if anl.shape != bg.shape:
        raise ValueError("Invalid analysis shape")

    if not (
        np.isfinite(bg).all()
        and np.isfinite(anl).all()
    ):
        raise ValueError("Nonfinite atmospheric state")

    innov = np.zeros_like(bg)
    mask = np.zeros_like(bg)

    geom = _cache["geom"]

    lat1d = _cache["lat1d"]
    lon1d = _cache["lon1d"]

    hour_of_month = (
        (int(date[-2:]) - 1) * 24 + hour
    )

    for k, var in enumerate(CHANNELS):

        bank = _cache["banks"][var]

        lo = np.searchsorted(
            bank["hours"],
            hour_of_month,
            side="left",
        )

        hi = np.searchsorted(
            bank["hours"],
            hour_of_month,
            side="right",
        )

        values = np.asarray(
            bank["values"][lo:hi],
            dtype=np.float64,
        )

        lat = np.asarray(
            bank["lat"][lo:hi],
            dtype=np.float64,
        )

        lon = np.asarray(
            bank["lon"][lo:hi],
            dtype=np.float64,
        )

        if len(values) == 0:
            # A variable may have no observations at a particular hour.
            # Retain the atmospheric state and represent the absence
            # of observations with zero innovation and zero mask.
            print(
                f"WARNING: No {var} observations at {expected}; "
                "using zero innovation and zero mask.",
                flush=True,
            )
            continue


        if not (
            np.isfinite(values).all()
            and np.isfinite(lat).all()
            and np.isfinite(lon).all()
        ):
            raise ValueError(
                f"Invalid {var} observations"
            )

        if np.any(
            (lat < lat1d[0])
            | (lat > lat1d[-1])
            | (lon < lon1d[0])
            | (lon > lon1d[-1])
        ):
            raise ValueError(
                f"Observation outside grid: {var}"
            )

        hxb = geom.bilinear_sample(
            bg[k].astype(np.float64),
            lat,
            lon,
            lat1d,
            lon1d,
        )

        if var == "ps":

            alt = np.asarray(
                bank["alt"][lo:hi],
                dtype=np.float64,
            )

            z_model = geom.bilinear_sample(
                _cache["terrain"],
                lat,
                lon,
                lat1d,
                lon1d,
            )

            t_model = geom.bilinear_sample(
                bg[0].astype(np.float64),
                lat,
                lon,
                lat1d,
                lon1d,
            )

            if not np.isfinite(alt).all():
                raise ValueError(
                    "Nonfinite station elevation"
                )

            if np.any(t_model <= 0):
                raise ValueError(
                    "Nonphysical background temperature"
                )

            hxb = hxb * np.exp(
                -builder.G * (alt - z_model)
                / (builder.RD * t_model)
            )

        nearest = geom.nearest_grid_indices(
            _cache["tree"],
            _cache["latc"],
            lat,
            lon,
        )

        field, obs_mask = builder.grid_observations(
            nearest,
            (values - hxb).astype(np.float32),
        )

        innov[k] = field
        mask[k] = obs_mask

    return {
        "background": bg,
        "target_increment": anl - bg,
        "obs_innovation_grid": innov,
        "obs_mask": mask,
    }


def virtual_discover(
    root,
    months,
    require_complete=True,
):
    """Build virtual hourly sample list from source files."""

    files = []
    missing = 0

    for ym in months:

        year = int(ym[:4])
        month = int(ym[4:])

        # Verify monthly observation bank.
        builder.find_obs_bank(ym)

        ndays = calendar.monthrange(
            year, month
        )[1]

        for day in range(1, ndays + 1):

            date = f"{ym}{day:02d}"

            state_file = (
                STATE
                / ym[:4]
                / f"urma_fivevar_{date}.npz"
            )

            if not state_file.is_file():
                missing += 24

                if require_complete:
                    raise FileNotFoundError(
                        state_file
                    )

                continue

            for hour in range(24):
                files.append(
                    Path(
                        f"multivariate_sample_"
                        f"{date}_{hour:02d}.npz"
                    )
                )

        print(
            f"{ym}: source-backed cases available",
            flush=True,
        )

    return files, missing


def direct_norm(files):
    """Compute normalization from training samples only."""

    sums = np.zeros((3, 5), dtype=np.float64)
    sq = np.zeros((3, 5), dtype=np.float64)
    counts = np.zeros((3, 5), dtype=np.float64)

    keys = (
        "background",
        "target_increment",
        "obs_innovation_grid",
    )

    for i, path in enumerate(files):

        a = raw_case(path)

        for j, key in enumerate(keys):

            values = (
                a[key]
                .astype(np.float64)
                .reshape(5, -1)
            )

            if j == 2:

                obs_mask = (
                    a["obs_mask"]
                    .reshape(5, -1)
                    .astype(bool)
                )

                selected = np.where(
                    obs_mask, values, 0.0
                )

                sums[j] += selected.sum(axis=1)

                sq[j] += (
                    selected * selected
                ).sum(axis=1)

                counts[j] += obs_mask.sum(axis=1)

            else:

                sums[j] += values.sum(axis=1)

                sq[j] += (
                    values * values
                ).sum(axis=1)

                counts[j] += values.shape[1]

        if (i + 1) % 744 == 0:
            print(
                f"Normalization: "
                f"{i+1}/{len(files)}",
                flush=True,
            )

    if np.any(counts == 0):
        raise ValueError(
            "Empty normalization count"
        )

    mean = sums / counts

    std = np.sqrt(
        np.maximum(
            sq / counts - mean**2,
            0.0,
        )
    )

    # Variable-aware numerical floors:
    # t, q, u, v, ps.
    floors = np.array(
        [1e-6, 1e-10, 1e-6, 1e-6, 1e-4]
    )

    std = np.maximum(
        std,
        floors[None, :],
    )

    return {
        "bg_mean": mean[0].astype(np.float32),
        "bg_std": std[0].astype(np.float32),
        "target_mean": mean[1].astype(np.float32),
        "target_std": std[1].astype(np.float32),
        "innov_mean": mean[2].astype(np.float32),
        "innov_std": std[2].astype(np.float32),
        "innov_count": counts[2],
    }


def direct_make_case(path, norm, static):
    """Normalize direct-data sample for the neural network."""

    a = raw_case(path)

    def expand(v):
        return v[:, None, None]

    bg = (
        a["background"] - expand(norm["bg_mean"])
    ) / expand(norm["bg_std"])

    innov = (
        (
            a["obs_innovation_grid"]
            - expand(norm["innov_mean"])
        )
        / expand(norm["innov_std"])
    ) * a["obs_mask"]

    target = (
        a["target_increment"]
        - expand(norm["target_mean"])
    ) / expand(norm["target_std"])

    x = np.concatenate(
        (
            bg,
            innov,
            a["obs_mask"],
            static,
        ),
        axis=0,
    ).astype(np.float32)

    y = target.astype(np.float32)

    if x.shape != (18, NY, NX):
        raise ValueError(
            f"Invalid input shape: {x.shape}"
        )

    if y.shape != (5, NY, NX):
        raise ValueError(
            f"Invalid target shape: {y.shape}"
        )

    if not (
        np.isfinite(x).all()
        and np.isfinite(y).all()
    ):
        raise ValueError(
            "Nonfinite normalized sample"
        )

    return (
        torch.from_numpy(x.copy()),
        torch.from_numpy(y.copy()),
    )


# Reuse the original trainer and validated architecture.
trainer.discover = virtual_discover
trainer.calculate_norm = direct_norm
trainer.make_case = direct_make_case


if __name__ == "__main__":
    trainer.main()

