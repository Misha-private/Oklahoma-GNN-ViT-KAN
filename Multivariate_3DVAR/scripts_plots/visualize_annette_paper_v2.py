#!/usr/bin/env python3
"""Read-only Oklahoma ML-3DVAR hourly diagnostics and geographic maps.

Place in scripts_3dvar beside the validated training/evaluation modules.
Requires numpy, torch, matplotlib and the existing project modules.
"""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts_3dvar"))

# Import first: installs the validated direct-data adapter in trainer.
import train_direct_gnn_vit_v1 as direct
import train_oklahoma_multivariate_gnn_vit_v0 as trainer
from test_multivariate_gnn_vit_v0 import CHANNELS, NY, NX, load_static, MultivariateGNNViT
from oklahoma_gnn_vit_kan_q_v1 import MultivariateGNNViTKANQ
from oklahoma_gnn_vit_kan_q_ps_v1 import MultivariateGNNViTKANQPS

TEST_MONTHS = [f'2023{m:02d}' for m in range(7, 13)]
UNITS = {'t': ('K', 1.), 'q': ('g kg$^{-1}$', 1000.),
         'u': ('m s$^{-1}$', 1.), 'v': ('m s$^{-1}$', 1.),
         'ps': ('hPa', .01)}


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['scan', 'maps'], required=True)
    p.add_argument('--obs-root', type=Path, required=True)
    p.add_argument('--samples-root', type=Path, required=True)
    p.add_argument('--static-file', type=Path, required=True)
    p.add_argument('--norm-file', type=Path, required=True)
    p.add_argument('--baseline-checkpoint', type=Path, required=True)
    p.add_argument('--kan-checkpoint', type=Path, required=True)
    p.add_argument('--a3-checkpoint', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--case', help='YYYYMMDDHH for maps; use --selection-csv for auto-selection')
    p.add_argument('--selection-csv', type=Path, help='Output from scan, to plot selected cases')
    p.add_argument('--variable', choices=['all', *CHANNELS], default='q')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--max-cases', type=int, default=0, help='Smoke test only: scan first N cases')
    p.add_argument('--dpi', type=int, default=180)
    return p.parse_args()


def load_model(path, cls, device):
    # Load ONLY checkpoints produced by your trusted training jobs.
    ck = torch.load(path, map_location='cpu', weights_only=False)
    for key in ('epoch', 'model', 'args', 'channels'):
        if key not in ck:
            raise ValueError(f'{path}: missing checkpoint key {key}')
    if tuple(ck['channels']) != tuple(CHANNELS):
        raise ValueError(f'{path}: channel mismatch')
    from argparse import Namespace
    model = cls(Namespace(**ck['args'])).to(device)
    model.load_state_dict(ck['model'], strict=True)
    model.eval()
    return model, int(ck['epoch'])


def timestamp(token):
    m = re.fullmatch(r'multivariate_sample_(\d{8})_(\d{2})', Path(token).stem)
    if not m:
        raise ValueError(f'Unexpected case token: {token}')
    return m.group(1) + m.group(2)


def models(args, device):
    result = {}
    for name, path, cls in [
        ('A1', args.baseline_checkpoint, MultivariateGNNViT),
        ('A2', args.kan_checkpoint, MultivariateGNNViTKANQ),
        ('A3', args.a3_checkpoint, MultivariateGNNViTKANQPS)]:
        model, epoch = load_model(path, cls, device)
        expected = {'A1':96, 'A2':89, 'A3':75}[name]
        if epoch != expected:
            raise ValueError(f'{name}: expected epoch {expected}, got {epoch}')
        print(f'{name}: checkpoint epoch {epoch}, {sum(p.numel() for p in model.parameters())} parameters', flush=True)
        result[name] = model
    return result


def predict(model, x, norm, device):
    with torch.inference_mode():
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
            pred = model(x.to(device, non_blocking=True))
        if not torch.isfinite(pred).all():
            raise ValueError('Nonfinite prediction')
        mean = torch.as_tensor(norm['target_mean'], device=device, dtype=torch.float32).view(1, 5, 1, 1)
        std = torch.as_tensor(norm['target_std'], device=device, dtype=torch.float32).view(1, 5, 1, 1)
        inc = pred.float() * std + mean
        return inc.cpu().numpy()


def metrics(err):
    err = np.asarray(err, dtype=np.float64)
    return {'rmse': float(np.sqrt(np.mean(err**2))),
            'bias': float(np.mean(err)),
            'mae': float(np.mean(np.abs(err))),
            'max_abs': float(np.max(np.abs(err))),
            'std_error': float(np.std(err))}


def run_scan(args, norm, static, device, model_dict):
    files, missing = trainer.discover(args.samples_root, TEST_MONTHS, require_complete=True)
    if missing or len(files) != 4416:
        raise RuntimeError(f'Expected 4416 complete independent-test hours; got {len(files)}, missing={missing}')
    if args.max_cases:
        files = files[:args.max_cases]
        print('SMOKE TEST: only', len(files), 'hours', flush=True)
    ds = trainer.HourlyDataset(files, norm, static)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                         num_workers=0, pin_memory=(device.type == 'cuda'))
    rows = []
    offset = 0
    for ib, (x, y) in enumerate(loader):
        # y is normalized reference increment; the background error is -reference increment.
        target_mean = np.asarray(norm['target_mean'], dtype=np.float32).reshape(1, 5, 1, 1)
        target_std = np.asarray(norm['target_std'], dtype=np.float32).reshape(1, 5, 1, 1)
        true_inc = y.numpy() * target_std + target_mean
        pred_inc = {name: predict(model, x, norm, device) for name, model in model_dict.items()}
        for j in range(len(x)):
            stamp = timestamp(files[offset + j])
            for k, var in enumerate(CHANNELS):
                bg = metrics(-true_inc[j, k])
                a1 = metrics(pred_inc['A1'][j, k] - true_inc[j, k])
                a2 = metrics(pred_inc['A2'][j, k] - true_inc[j, k])
                a3 = metrics(pred_inc['A3'][j, k] - true_inc[j, k])
                rows.append({'timestamp': stamp, 'month': stamp[:6], 'variable': var,
                             'background_rmse': bg['rmse'], 'background_bias': bg['bias'],
                             'A1_rmse': a1['rmse'], 'A1_bias': a1['bias'],
                             'A2_rmse': a2['rmse'], 'A2_bias': a2['bias'],
                             'A3_rmse': a3['rmse'], 'A3_bias': a3['bias'],
                             'A3_vs_A2_reduction_pct': 100*(1-a3['rmse']/a2['rmse']) if a2['rmse'] else np.nan,
                             'A1_improvement_bg_pct': 100*(1-a1['rmse']/bg['rmse']) if bg['rmse'] else np.nan,
                             'A2_improvement_bg_pct': 100*(1-a2['rmse']/bg['rmse']) if bg['rmse'] else np.nan,
                             'A2_vs_A1_reduction_pct': 100*(1-a2['rmse']/a1['rmse']) if a1['rmse'] else np.nan})
        offset += len(x)
        if (ib+1) % 100 == 0:
            print(f'Processed {offset}/{len(files)} hours', flush=True)
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root/'hourly_metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    selected = []
    for comparison in ('A2_vs_A1', 'A3_vs_A2'):
        key = comparison + '_reduction_pct'
        for var in CHANNELS:
            group = [r for r in rows if r['variable'] == var and np.isfinite(r[key])]
            if not group:
                raise ValueError(f'No finite ranking metrics: {var}, {comparison}')
            group.sort(key=lambda r: (r[key], r['timestamp']))
            for category, index in [('worst', 0), ('median', len(group)//2), ('best', -1)]:
                r = group[index]
                selected.append({'variable':var, 'category':comparison+'_'+category,
                                 'timestamp':r['timestamp'], 'comparison':comparison,
                                 'relative_rmse_reduction_pct':r[key]})
    with (args.output_root/'selected_cases.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(selected[0])); writer.writeheader(); writer.writerows(selected)
    print('Saved:', args.output_root/'hourly_metrics.csv', flush=True)
    print('Saved:', args.output_root/'selected_cases.csv', flush=True)
    print('Note: Cases ranked separately by A2 vs A1 and A3 vs A2 relative RMSE reduction; median is the upper middle ranked hour.', flush=True)


def geo_grid(static_file):
    with np.load(static_file, allow_pickle=False) as d:
        lat = np.asarray(d['grid_lat'], dtype=np.float64)
        lon = np.asarray(d['grid_lon'], dtype=np.float64)
    if lat.shape != (NY, NX) or lon.shape != (NY, NX):
        raise ValueError('Geographic grid shape mismatch')
    if not np.isfinite(lat).all() or not np.isfinite(lon).all():
        raise ValueError('Nonfinite geographic coordinates')
    # Convert 0..360 longitudes to western hemisphere for familiar map labels.
    lon = (lon + 180.) % 360. - 180.
    return lon, lat


def map_case(args, stamp, norm, static, device, model_dict, lon, lat, category='manual', selected_variable=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    token = Path(f'multivariate_sample_{stamp[:8]}_{stamp[8:]}.npz')
    raw = direct.raw_case(token)
    x, _ = trainer.make_case(token, norm, static)
    # Reproduce each case's position in the chronological scan batch.
    from datetime import datetime, timedelta
    origin = datetime(2023, 7, 1)
    instant = datetime.strptime(stamp, '%Y%m%d%H')
    hour = int((instant-origin).total_seconds()//3600)
    first = hour - hour % args.batch_size
    stamps = [(origin+timedelta(hours=h)).strftime('%Y%m%d%H')
              for h in range(first, min(first+args.batch_size, 4416))]
    batch = []
    for st in stamps:
        tok = Path(f'multivariate_sample_{st[:8]}_{st[8:]}.npz')
        batch.append(trainer.make_case(tok, norm, static)[0])
    x = torch.stack(batch)
    batch_index = hour-first
    bg = np.asarray(raw['background'], dtype=np.float64)
    ref = bg + np.asarray(raw['target_increment'], dtype=np.float64)
    analyses = {name: bg + predict(model, x, norm, device)[batch_index].astype(np.float64)
                for name, model in model_dict.items()}
    vars_to_plot = [selected_variable] if selected_variable else (CHANNELS if args.variable == 'all' else [args.variable])
    for var in vars_to_plot:
        k = CHANNELS.index(var)
        unit, factor = UNITS[var]
        labels = ('A1', 'A2', 'A3')
        reference = ref[k] * factor
        background_error = (bg[k] - ref[k]) * factor
        errors = {name: (analyses[name][k] - ref[k]) * factor for name in labels}
        scores = {name: metrics(error) for name, error in errors.items()}
        out = args.output_root/'maps'
        out.mkdir(parents=True, exist_ok=True)
        stem = f'{stamp}_{var}_{category}'
        # Export native-unit arrays for exact local replotting and figure assembly.
        np.savez_compressed(out/f'{stem}_fields.npz',
            lon=lon, lat=lat, background=bg[k], reference=ref[k],
            A1=analyses['A1'][k], A2=analyses['A2'][k], A3=analyses['A3'][k],
            obs_mask=raw['obs_mask'][k], variable=np.array(var),
            timestamp=np.array(stamp), category=np.array(category))
        fields = {'Background':bg[k]*factor, 'URMA':reference,
                  **{name:analyses[name][k]*factor for name in labels}}
        vmin=min(float(v.min()) for v in fields.values())
        vmax=max(float(v.max()) for v in fields.values())
        if vmax <= vmin: vmax=vmin+1e-6
        fig_fields, axs = plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
        for ax, (name, field) in zip(axs.flat, fields.items()):
            image=ax.pcolormesh(lon,lat,field,shading='auto',cmap='viridis',
                               vmin=vmin,vmax=vmax,rasterized=True)
            ax.set_title(name);ax.set_xlabel('Longitude (degrees)')
            ax.set_ylabel('Latitude (degrees)')
        axs.flat[-1].axis('off')
        fig_fields.colorbar(image,ax=list(axs.flat[:5]),label=unit)
        fig_fields.suptitle(f'{var} | {stamp} UTC | actual fields; shared colour scale')
        for ext in ('png','pdf'):
            fig_fields.savefig(out/f'{stem}_actual_fields.{ext}',dpi=args.dpi)
        plt.close(fig_fields)


        def reduction(old, new):
            return 100 * (1 - new / old) if old else float('nan')

        a2_vs_a1 = reduction(scores['A1']['rmse'], scores['A2']['rmse'])
        a3_vs_a2 = reduction(scores['A2']['rmse'], scores['A3']['rmse'])

        # Use one symmetric color scale shared by all three residual panels.
        err_max = max(1e-12, 0.0,
                      *(float(np.max(np.abs(error))) for error in errors.values()))
        color_norm = TwoSlopeNorm(vmin=-err_max, vcenter=0, vmax=err_max)
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
        for name, ax in zip(labels, axes):
            im = ax.pcolormesh(lon, lat, errors[name], shading='auto',
                               cmap='RdBu_r', norm=color_norm, rasterized=True)
            score = scores[name]
            ax.set_title(f'{name} − URMA\n'
                         f'RMSE {score["rmse"]:.4g} | bias {score["bias"]:+.4g} {unit}')
            ax.set_xlabel('Longitude (°)')
            ax.set_ylabel('Latitude (°)')
            ax.grid(alpha=.15)
        fig.colorbar(im, ax=axes.tolist(), label=f'Residual ({unit})')
        fig.suptitle(f'{var} | {stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[8:]} UTC'
                     f' | A2 vs A1: {a2_vs_a1:+.2f}% | A3 vs A2: {a3_vs_a2:+.2f}%')
        stem = f'{stamp}_{var}_{category}'
        out = args.output_root/'maps'
        out.mkdir(parents=True, exist_ok=True)
        for suffix in ('png', 'pdf'):
            fig.savefig(out/f'{stem}.{suffix}', dpi=args.dpi)
        plt.close(fig)
        diag = {
            'timestamp': stamp, 'variable': var, 'category': category,
            'units': unit, 'residual_color_limit': err_max,
            'reference_min': float(reference.min()),
            'reference_max': float(reference.max()),
            'reference_mean': float(reference.mean()),
            'observation_grid_cells': int(np.count_nonzero(raw['obs_mask'][k])),
            'A2_vs_A1_rmse_reduction_pct': a2_vs_a1,
            'A3_vs_A2_rmse_reduction_pct': a3_vs_a2,
        }
        for label, score in {'background': metrics(background_error), **scores}.items():
            for key, value in score.items():
                diag[f'{label}_{key}'] = value
        with (out/f'{stem}_diagnostics.json').open('w') as f:
            json.dump(diag, f, indent=2)
        print('Saved map and diagnostics:', out/stem, flush=True)


def main():
    args = cli()
    if args.batch_size < 1 or args.max_cases < 0:
        raise ValueError('Invalid batch-size or max-cases')
    if args.mode == 'maps' and not (args.case or args.selection_csv):
        raise ValueError('maps mode needs --case or --selection-csv')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, flush=True)
    direct.builder.OBS = args.obs_root.resolve()
    def corrected_bank(month):
        path = direct.builder.OBS / f'fivevar_obs_bank_{month}_v4.npz'
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    direct.builder.find_obs_bank = corrected_bank
    for month in TEST_MONTHS:
        print('Corrected bank:', corrected_bank(month), flush=True)
    norm = trainer.read_norm(args.norm_file)
    static = load_static(args.static_file)
    model_dict = models(args, device)
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / ('scan_metadata.json' if args.mode == 'scan' else 'maps_metadata.json')).open('w') as f:
        json.dump({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}, f, indent=2)
    if args.mode == 'scan':
        run_scan(args, norm, static, device, model_dict)
    else:
        lon, lat = geo_grid(args.static_file)
        requests = []
        if args.case:
            requests.append((args.case, 'manual', None))
        if args.selection_csv:
            with args.selection_csv.open(newline='') as f:
                for r in csv.DictReader(f):
                    if (args.variable == 'all' or args.variable == r['variable']) and r['comparison'] == 'A2_vs_A1' and (r['variable'] == 'q' or r['category'].endswith('_median')):
                        requests.append((r['timestamp'], r['category'], r['variable']))
        seen = set()
        for stamp, category, selected_variable in requests:
            if not re.fullmatch(r'2023(?:07|08|09|10|11|12)\d{2}(?:0\d|1\d|2[0-3])', stamp):
                raise ValueError(f'Invalid independent-test timestamp: {stamp}')
            if (stamp, category, selected_variable) not in seen:
                map_case(args, stamp, norm, static, device, model_dict, lon, lat, category, selected_variable)
                seen.add((stamp, category, selected_variable))
    print('VISUALIZATION: PASS', flush=True)


if __name__ == '__main__':
    main()

