#!/usr/bin/env python3
"""Plot validation RMSE by epoch for the corrected Oklahoma A1–A3 runs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

RUNS = (
    ("A1", "gnn_vit_direct_annette_final_v1", "#465468", "o"),
    ("A2", "gnn_vit_kan_q_annette_final_v1", "#0072B2", "s"),
    ("A3", "gnn_vit_kan_q_ps_annette_final_v1", "#D55E00", "^"),
)
PANELS = (
    ("Temperature", "val_rmse_t", "RMSE (K)", 1),
    ("Specific humidity", "val_rmse_q", r"RMSE (g kg$^{-1}$)", 1000),
    ("Surface pressure", "val_rmse_ps", "RMSE (Pa)", 1),
    ("Zonal wind", "val_rmse_u", r"RMSE (m s$^{-1}$)", 1),
    ("Meridional wind", "val_rmse_v", r"RMSE (m s$^{-1}$)", 1),
    ("Combined validation loss", "val_loss", "Normalized loss", 1),
)

def load_history(path):
    fields = ["epoch", *(key for _, key, _, _ in PANELS)]
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(fields) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        data = sorted(
            ([float(row[key]) for key in fields] for row in reader),
            key=lambda row: row[0],
        )
    if not data:
        raise ValueError(f"{path}: empty history")
    values = np.asarray(data)
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: nonfinite epoch or metric")
    if not np.array_equal(values[:, 0], np.arange(1, len(values) + 1)):
        raise ValueError(f"{path}: expected consecutive epochs starting at 1")
    return values

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(".."),
                        help="Multivariate_3DVAR directory (default: .. from scripts_3dvar)")
    parser.add_argument("--output", type=Path, default=Path("annette_validation_by_epoch"),
                        help="Output file stem (writes both PDF and PNG)")
    args = parser.parse_args()
    histories = [load_history(args.base / folder / "training_history.csv")
                 for _, folder, _, _ in RUNS]
    last = max(len(data) for data in histories)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True)
    fig.subplots_adjust(left=.083, right=.975, bottom=.11, top=.82,
                        wspace=.34, hspace=.40)
    for col, (ax, (title, _, ylabel, scale)) in enumerate(zip(axes.flat, PANELS), 1):
        for (name, _, color, marker), data in zip(RUNS, histories):
            ax.plot(data[:, 0], scale * data[:, col], color=color,
                    marker=marker, markersize=4, markevery=max(1, last // 10),
                    linewidth=2, label=f"{name} (epoch {len(data)})")
        ax.set_title(f"({chr(96 + col)}) {title}", loc="left", fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xlim(.75, max(2, last + .25))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.grid(axis="y", alpha=.22)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Oklahoma ML-3DVAR validation through training",
                 y=.975, fontsize=17, fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .925),
               ncol=3, frameon=False)
    fig.supxlabel("Training epoch", y=.035)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = args.output.with_suffix(f".{ext}")
        fig.savefig(path, dpi=300)
        print(f"Saved {path}")
    plt.close(fig)

if __name__ == "__main__":
    main()

