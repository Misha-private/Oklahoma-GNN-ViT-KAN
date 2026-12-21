
#!/usr/bin/env python3
"""
Oklahoma five-variable ML-3DVAR GNN+ViT Version 0.

Training:   January 2022 - February 2023
Validation: March 2023 - June 2023
Testing:    July 2023 - December 2023 (reserved)

Input:  5 backgrounds + 5 innovations + 5 masks + 3 static = 18
Output: 5 normalized analysis increments

Requires test_multivariate_gnn_vit_v0.py in the same directory.
"""

import argparse
import calendar
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from test_multivariate_gnn_vit_v0 import (
    CHANNELS,
    NY,
    NX,
    MultivariateGNNViT,
    load_static,
    make_case,
    calculate_norm,
)

TRAIN_MONTHS = (
    [f"2022{m:02d}" for m in range(1, 13)]
    + [f"2023{m:02d}" for m in range(1, 3)]
)
VAL_MONTHS = [f"2023{m:02d}" for m in range(3, 7)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument("--samples-root", required=True, type=Path)
    p.add_argument("--static-file", required=True, type=Path)
    p.add_argument("--output-root", required=True, type=Path)

    p.add_argument(
        "--mode",
        choices=["inventory", "prepare", "train"],
        default="inventory",
    )

    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)

    p.add_argument("--gnn-layers", type=int, default=4)
    p.add_argument("--hidden-dim", type=int, default=64)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--vit-dim", type=int, default=128)
    p.add_argument("--vit-depth", type=int, default=4)
    p.add_argument("--vit-heads", type=int, default=4)
    p.add_argument("--vit-mlp-ratio", type=float, default=4.0)
    p.add_argument("--vit-dropout", type=float, default=0.0)

    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--resume", action="store_true")
    p.add_argument("--recompute-norm", action="store_true")
    p.add_argument("--norm-file", type=Path, default=None)

    return p.parse_args()


def discover(root, months, require_complete=True):
    files = []
    missing_total = 0

    for ym in months:
        year = int(ym[:4])
        month = int(ym[4:])

        expected = [
            root / ym /
            f"multivariate_sample_{ym}{day:02d}_{hour:02d}.npz"
            for day in range(
                1, calendar.monthrange(year, month)[1] + 1
            )
            for hour in range(24)
        ]

        missing = [p for p in expected if not p.is_file()]
        available = len(expected) - len(missing)

        print(
            f"{ym}: {available}/{len(expected)} samples",
            flush=True,
        )

        missing_total += len(missing)
        files.extend(p for p in expected if p.is_file())

        if missing and require_complete:
            raise FileNotFoundError(
                f"{ym}: {len(missing)} missing samples. "
                f"First missing: {missing[0]}"
            )

    return files, missing_total


class HourlyDataset(Dataset):
    def __init__(self, files, norm, static):
        self.files = files
        self.norm = norm
        self.static = static

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        return make_case(
            self.files[idx],
            self.norm,
            self.static,
        )


def save_norm(path, norm):
    np.savez(
        path,
        **norm,
        channels=np.array(CHANNELS),
        source_period=np.array("202201-202302"),
        provenance=np.array("training samples only"),
    )


def read_norm(path):
    with np.load(path, allow_pickle=False) as d:
        if tuple(d["channels"].tolist()) != tuple(CHANNELS):
            raise ValueError("Normalization channel mismatch")

        if str(d["source_period"]) != "202201-202302":
            raise ValueError(
                "Normalization must use training period only"
            )

        keys = (
            "bg_mean",
            "bg_std",
            "target_mean",
            "target_std",
            "innov_mean",
            "innov_std",
            "innov_count",
        )

        return {k: d[k].copy() for k in keys}


def run_epoch(
    model,
    loader,
    optimizer,
    scaler,
    norm,
    device,
    train,
    grad_clip,
):
    model.train(train)

    # Columns: sum(error), sum(error^2),
    #          sum(background_error^2), number of points
    sums = np.zeros((5, 4), dtype=np.float64)

    loss_sum = 0.0
    n_batches = 0

    torch.cuda.synchronize()
    start = time.perf_counter()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
            ):
                pred = model(x)

            # Calculate loss in float32.
            loss = (
                pred.float() - y.float()
            ).square().mean()

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")

            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)

                if grad_clip > 0:
                    nn.utils.clip_grad_norm_(
                        model.parameters(),
                        grad_clip,
                    )

                scaler.step(optimizer)
                scaler.update()

        with torch.no_grad():
            std = torch.as_tensor(
                norm["target_std"],
                device=device,
                dtype=torch.float32,
            ).view(1, 5, 1, 1)

            mean = torch.as_tensor(
                norm["target_mean"],
                device=device,
                dtype=torch.float32,
            ).view(1, 5, 1, 1)

            # ML analysis error in physical units.
            err = (pred.float() - y.float()) * std

            # Reference increment in physical units.
            inc = y.float() * std + mean

            sums[:, 0] += (
                err.sum(dim=(0, 2, 3), dtype=torch.float64)
                .cpu().numpy()
            )
            sums[:, 1] += (
                err.square()
                .sum(dim=(0, 2, 3), dtype=torch.float64)
                .cpu().numpy()
            )
            sums[:, 2] += (
                inc.square()
                .sum(dim=(0, 2, 3), dtype=torch.float64)
                .cpu().numpy()
            )
            sums[:, 3] += x.shape[0] * NY * NX

        loss_sum += float(loss.detach())
        n_batches += 1

    torch.cuda.synchronize()

    if n_batches == 0:
        raise RuntimeError("Empty dataset")

    n = sums[:, 3]
    rmse = np.sqrt(sums[:, 1] / n)
    bg_rmse = np.sqrt(sums[:, 2] / n)

    return {
        "loss": loss_sum / n_batches,
        "rmse": rmse.tolist(),
        "bias": (sums[:, 0] / n).tolist(),
        "bg_rmse": bg_rmse.tolist(),
        "improvement_pct": (
            100.0 * (1.0 - rmse / bg_rmse)
        ).tolist(),
        "wall_s": time.perf_counter() - start,
    }


def main():
    a = parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    print("=" * 65)
    print("OKLAHOMA MULTIVARIATE GNN+ViT V0")
    print("=" * 65)
    print("Channels:", CHANNELS)
    print("Training: 202201-202302")
    print("Validation: 202303-202306")
    print("Independent test: 202307-202312 (reserved)")
    print("Mode:", a.mode)

    # Inventory must not create or modify experiment files.
    require_complete = a.mode != "inventory"

    print("\nTRAINING DATA")
    tr_files, tr_missing = discover(
        a.samples_root,
        TRAIN_MONTHS,
        require_complete=require_complete,
    )

    print("\nVALIDATION DATA")
    va_files, va_missing = discover(
        a.samples_root,
        VAL_MONTHS,
        require_complete=require_complete,
    )

    print("\nDATASET SUMMARY")
    print("Training available:", len(tr_files))
    print("Validation available:", len(va_files))
    print("Training missing:", tr_missing)
    print("Validation missing:", va_missing)

    if a.mode in ("inventory", "prepare"):
        print("\nNo training performed.")
        print("DATASET INVENTORY COMPLETE")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA GPU")

    if a.resume and a.recompute_norm:
        raise ValueError(
            "Cannot recompute normalization when resuming"
        )

    a.output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    norm_path = (
        a.norm_file
        or a.output_root /
        "normalization_training_202201_202302.npz"
    )

    if a.resume and not norm_path.exists():
        raise FileNotFoundError(
            "Resume requires existing normalization"
        )

    if norm_path.exists() and not a.recompute_norm:
        norm = read_norm(norm_path)
        print("Loaded normalization:", norm_path)
    else:
        print("\nCalculating training-only normalization...")
        norm = calculate_norm(tr_files)
        save_norm(norm_path, norm)
        print("Saved normalization:", norm_path)

    static = load_static(a.static_file)

    train_ds = HourlyDataset(tr_files, norm, static)
    val_ds = HourlyDataset(va_files, norm, static)

    def make_loader(ds, shuffle):
        return DataLoader(
            ds,
            batch_size=a.batch_size,
            shuffle=shuffle,
            num_workers=a.num_workers,
            pin_memory=True,
            persistent_workers=(a.num_workers > 0),
        )

    tr_loader = make_loader(train_ds, True)
    va_loader = make_loader(val_ds, False)

    device = torch.device("cuda")
    model = MultivariateGNNViT(a).to(device)

    nparams = sum(
        p.numel() for p in model.parameters()
    )

    print("\nGPU:", torch.cuda.get_device_name(0))
    print("Parameters:", nparams)
    print("GNN layers:", a.gnn_layers)
    print("ViT depth:", a.vit_depth)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=a.lr,
        weight_decay=a.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
    )

    scaler = torch.amp.GradScaler("cuda")

    last = a.output_root / "last_checkpoint.pt"
    best_path = a.output_root / "best_checkpoint.pt"

    best = float("inf")
    stale = 0
    start_epoch = 1

    if a.resume:
        ck = torch.load(
            last,
            map_location="cpu",
            weights_only=False,
        )

        old_args = ck["args"]

        for key in (
            "gnn_layers",
            "hidden_dim",
            "patch_size",
            "vit_dim",
            "vit_depth",
            "vit_heads",
            "batch_size",
        ):
            if old_args[key] != getattr(a, key):
                raise ValueError(
                    f"Resume configuration mismatch: {key}"
                )

        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])

        best = ck["best"]
        stale = ck["stale"]
        start_epoch = ck["epoch"] + 1

        print("Resumed at epoch:", start_epoch)

    hist = a.output_root / "training_history.csv"

    columns = [
        "epoch",
        "train_loss",
        "val_loss",
        "train_wall_s",
        "val_wall_s",
        "lr",
        "alpha",
    ]

    for name in CHANNELS:
        columns += [
            f"val_rmse_{name}",
            f"val_bias_{name}",
            f"val_background_rmse_{name}",
            f"val_improvement_pct_{name}",
        ]

    if not a.resume or not hist.exists():
        with open(hist, "w", newline="") as f:
            csv.writer(f).writerow(columns)

    torch.cuda.synchronize()
    total_start = time.perf_counter()

    for epoch in range(start_epoch, a.epochs + 1):
        tm = run_epoch(
            model,
            tr_loader,
            optimizer,
            scaler,
            norm,
            device,
            True,
            a.grad_clip,
        )

        vm = run_epoch(
            model,
            va_loader,
            optimizer,
            scaler,
            norm,
            device,
            False,
            a.grad_clip,
        )

        scheduler.step(vm["loss"])

        improved = vm["loss"] < best

        if improved:
            best = vm["loss"]
            stale = 0
        else:
            stale += 1

        alpha = float(
            model.vit.fusion_scale.detach().cpu()
        )

        print(
            f"Epoch {epoch:03d}: "
            f"train={tm['loss']:.6f} "
            f"val={vm['loss']:.6f} "
            f"train_s={tm['wall_s']:.1f} "
            f"val_s={vm['wall_s']:.1f} "
            f"alpha={alpha:.4f}",
            flush=True,
        )

        for i, name in enumerate(CHANNELS):
            print(
                f"  {name:>2}: "
                f"RMSE={vm['rmse'][i]:.6g} "
                f"BG={vm['bg_rmse'][i]:.6g} "
                f"bias={vm['bias'][i]:+.6g} "
                f"improvement="
                f"{vm['improvement_pct'][i]:+.2f}%",
                flush=True,
            )

        row = [
            epoch,
            tm["loss"],
            vm["loss"],
            tm["wall_s"],
            vm["wall_s"],
            optimizer.param_groups[0]["lr"],
            alpha,
        ]

        for i in range(5):
            row.extend([
                vm["rmse"][i],
                vm["bias"][i],
                vm["bg_rmse"][i],
                vm["improvement_pct"][i],
            ])

        with open(hist, "a", newline="") as f:
            csv.writer(f).writerow(row)

        ck = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best": best,
            "stale": stale,
            "args": vars(a),
            "val_metrics": vm,
            "channels": CHANNELS,
            "normalization_path": str(norm_path),
            "parameter_count": nparams,
        }

        torch.save(ck, last)

        if improved:
            torch.save(ck, best_path)

        if stale >= a.patience:
            print("Early stopping", flush=True)
            break

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - total_start

    print("\nTraining wall seconds:", f"{elapsed:.2f}")
    print("Saved:", hist)
    print("Saved:", last)
    print("Saved:", best_path)
    print("FINAL STATUS: PASS")


if __name__ == "__main__":
    main()

