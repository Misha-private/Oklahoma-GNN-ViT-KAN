#!/usr/bin/env python3
"""Independent, read-only July--December 2023 evaluation of GNN-ViT and moisture-KAN.
Run from scripts_3dvar, or keep this file in that directory.
"""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch

# Import applies the validated direct-data adapter's monkey patches.
import train_direct_gnn_vit_v1 as direct
import train_oklahoma_multivariate_gnn_vit_v0 as trainer
from test_multivariate_gnn_vit_v0 import CHANNELS, load_static, MultivariateGNNViT
from oklahoma_gnn_vit_kan_q_v1 import MultivariateGNNViTKANQ
from oklahoma_gnn_vit_kan_q_ps_v1 import MultivariateGNNViTKANQPS

TEST_MONTHS = [f'2023{m:02d}' for m in range(7, 13)]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples-root', type=Path, required=True, help='Virtual sample root (used only by discover)')
    p.add_argument('--static-file', type=Path, required=True)
    p.add_argument('--norm-file', type=Path, required=True)
    p.add_argument('--baseline-checkpoint', type=Path, required=True)
    p.add_argument('--kan-checkpoint', type=Path, required=True)
    p.add_argument('--kan-q-ps-checkpoint', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--warmup-batches', type=int, default=2)
    p.add_argument('--max-cases', type=int, default=0, help='0 means all; nonzero for smoke tests only')
    return p.parse_args()


def load_model(path, cls, device):
    # Only load checkpoints produced by your own trusted training runs.
    ck = torch.load(path, map_location='cpu', weights_only=False)
    for key in ('epoch', 'model', 'args', 'channels'):
        if key not in ck:
            raise ValueError(f'{path}: missing checkpoint key {key}')
    if tuple(ck['channels']) != tuple(CHANNELS):
        raise ValueError(f'{path}: channel mismatch')
    from argparse import Namespace
    cfg = Namespace(**ck['args'])
    model = cls(cfg).to(device)
    model.load_state_dict(ck['model'], strict=True)
    model.eval()
    return model, ck


def evaluate(model, loader, norm, device, warmup):
    std = torch.as_tensor(norm['target_std'], dtype=torch.float32, device=device).view(1,5,1,1)
    mean = torch.as_tensor(norm['target_mean'], dtype=torch.float32, device=device).view(1,5,1,1)
    # sum(error), sum(error^2), sum(bg error^2), number of grid cells
    total = np.zeros((5,4), dtype=np.float64)
    monthly = {}
    timings = []
    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for ib, (x,y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if ib < warmup:
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    _ = model(x)
                torch.cuda.synchronize(device)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                pred = model(x)
            torch.cuda.synchronize(device)
            timings.append((time.perf_counter()-start, x.shape[0]))
            if not torch.isfinite(pred).all():
                raise ValueError('Nonfinite prediction')
            err = (pred.float()-y.float())*std
            inc = y.float()*std+mean
            batch = np.empty((5,4), dtype=np.float64)
            batch[:,0] = err.sum(dim=(0,2,3),dtype=torch.float64).cpu().numpy()
            batch[:,1] = err.square().sum(dim=(0,2,3),dtype=torch.float64).cpu().numpy()
            batch[:,2] = inc.square().sum(dim=(0,2,3),dtype=torch.float64).cpu().numpy()
            batch[:,3] = x.shape[0]*x.shape[2]*x.shape[3]
            total += batch
    return total, timings, torch.cuda.max_memory_allocated(device)/1024**2


def rows_for(label, sums):
    n=sums[:,3]
    if np.any(n<=0):
        raise ValueError('Empty test set')
    rmse=np.sqrt(sums[:,1]/n)
    bg=np.sqrt(sums[:,2]/n)
    bias=sums[:,0]/n
    return [{'model':label,'variable':v,'rmse':float(rmse[i]),'bias':float(bias[i]),
             'background_rmse':float(bg[i]),'improvement_pct':float(100*(1-rmse[i]/bg[i])),
             'gridpoint_count':int(n[i])} for i,v in enumerate(CHANNELS)]


def main():
    a=arguments()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for matched GPU timings')
    if a.batch_size < 1 or a.num_workers < 0:
        raise ValueError('Invalid loader settings')
    device=torch.device('cuda')
    norm=trainer.read_norm(a.norm_file)
    static=load_static(a.static_file)
    files, missing=trainer.discover(a.samples_root,TEST_MONTHS,require_complete=True)
    if missing or len(files)!=4416:
        raise RuntimeError(f'Expected 4416 test cases, got {len(files)}, missing={missing}')
    if a.max_cases:
        files=files[:a.max_cases]
        print('SMOKE TEST ONLY: limited to',len(files),'cases',flush=True)
    dataset=trainer.HourlyDataset(files,norm,static)
    loader=torch.utils.data.DataLoader(dataset,batch_size=a.batch_size,shuffle=False,
        num_workers=a.num_workers,pin_memory=True,persistent_workers=(a.num_workers>0))
    results=[]
    metadata={'period':'202307-202312','cases':len(files),'gpu':torch.cuda.get_device_name(0),
              'batch_size':a.batch_size,'normalization':str(a.norm_file),'checkpoints':{}}
    for label,checkpoint,cls in [('gnn_vit',a.baseline_checkpoint,MultivariateGNNViT),
                                  ('gnn_vit_kan_q',a.kan_checkpoint,MultivariateGNNViTKANQ),
                                  ('gnn_vit_kan_q_ps',a.kan_q_ps_checkpoint,MultivariateGNNViTKANQPS)]:
        model,ck=load_model(checkpoint,cls,device)
        print(f'\n{label}: checkpoint epoch {ck["epoch"]}, parameters {sum(p.numel() for p in model.parameters())}',flush=True)
        sums,times,peak=evaluate(model,loader,norm,device,a.warmup_batches)
        results+=rows_for(label,sums)
        metadata['checkpoints'][label]={'path':str(checkpoint),'epoch':int(ck['epoch']),
            'best_val_loss':float(ck['best']),
            'fusion_scale':float(model.vit.fusion_scale.detach().cpu()),
            'parameters':sum(p.numel() for p in model.parameters()),
            'forward_seconds_total':sum(t for t,n in times),
            'forward_ms_per_case':1000*sum(t for t,n in times)/sum(n for t,n in times),
            'peak_allocated_gpu_mib':peak}
        for row in results[-5:]:
            print(f'{row["variable"]:>2}: RMSE={row["rmse"]:.8g} bias={row["bias"]:+.6g} '
                  f'BG={row["background_rmse"]:.8g} improve={row["improvement_pct"]:.2f}%',flush=True)
        del model
        torch.cuda.empty_cache()
    a.output_root.mkdir(parents=True,exist_ok=True)
    with open(a.output_root/'independent_test_metrics.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader();writer.writerows(results)
    with open(a.output_root/'independent_test_metadata.json','w') as f:
        json.dump(metadata,f,indent=2)
    print('\nSaved:',a.output_root/'independent_test_metrics.csv')
    print('Saved:',a.output_root/'independent_test_metadata.json')
    print('INDEPENDENT TEST: PASS')

if __name__=='__main__':
    main()

