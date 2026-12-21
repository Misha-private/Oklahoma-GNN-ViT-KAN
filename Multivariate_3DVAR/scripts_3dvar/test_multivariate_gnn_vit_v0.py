#!/usr/bin/env python3
"""Oklahoma five-variable GNN+ViT v0: single-step CUDA smoke test.

Reads existing hourly NPZ samples; never modifies them. The normalization
computed here is PROVISIONAL and must not be reused for scientific training.
"""
import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CHANNELS = ('t', 'q', 'u', 'v', 'ps')
NY, NX = 171, 331
G = 9.80665


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples-root', required=True, type=Path)
    p.add_argument('--static-file', required=True, type=Path)
    p.add_argument('--norm-samples', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--gnn-layers', type=int, default=4)
    p.add_argument('--hidden-dim', type=int, default=64)
    p.add_argument('--patch-size', type=int, default=16)
    p.add_argument('--vit-dim', type=int, default=128)
    p.add_argument('--vit-depth', type=int, default=4)
    p.add_argument('--vit-heads', type=int, default=4)
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def load_sample(path):
    with np.load(path, allow_pickle=False) as d:
        if tuple(d['channels'].tolist()) != CHANNELS:
            raise ValueError(f'{path}: unexpected channel order {d["channels"].tolist()}')
        arrays = {}
        for key in ('background', 'target_increment', 'obs_innovation_grid', 'obs_mask'):
            arr = np.asarray(d[key], dtype=np.float32)
            if arr.shape != (5, NY, NX) or not np.isfinite(arr).all():
                raise ValueError(f'{path}: invalid {key}: {arr.shape}')
            arrays[key] = arr
        if not np.isin(arrays['obs_mask'], [0., 1.]).all():
            raise ValueError(f'{path}: observation mask is not binary')
        return arrays


def calculate_norm(files):
    # Accumulate in float64 to prevent cancellation. Innovation statistics
    # use observed cells ONLY; zero-filled missing cells are not observations.
    bg_sum = np.zeros(5, np.float64)
    bg_sq = np.zeros(5, np.float64)
    target_sum = np.zeros(5, np.float64)
    target_sq = np.zeros(5, np.float64)
    innov_sum = np.zeros(5, np.float64)
    innov_sq = np.zeros(5, np.float64)
    innov_count = np.zeros(5, np.float64)
    n = 0
    for path in files:
        a = load_sample(path)
        bg = a['background'].astype(np.float64).reshape(5, -1)
        target = a['target_increment'].astype(np.float64).reshape(5, -1)
        obs = a['obs_innovation_grid'].astype(np.float64).reshape(5, -1)
        mask = a['obs_mask'].astype(np.float64).reshape(5, -1)
        bg_sum += bg.sum(axis=1)
        bg_sq += (bg * bg).sum(axis=1)
        target_sum += target.sum(axis=1)
        target_sq += (target * target).sum(axis=1)
        innov_sum += (obs * mask).sum(axis=1)
        innov_sq += (obs * obs * mask).sum(axis=1)
        innov_count += mask.sum(axis=1)
        n += bg.shape[1]
    if np.any(innov_count == 0):
        raise RuntimeError('At least one variable has no observations in normalization samples')

    def moments(s, ss, count):
        mean = s / count
        std = np.sqrt(np.maximum(ss / count - mean * mean, 0.))
        return mean.astype(np.float32), np.maximum(std, 1e-6).astype(np.float32)

    bg_mean, bg_std = moments(bg_sum, bg_sq, n)
    target_mean, target_std = moments(target_sum, target_sq, n)
    innov_mean, innov_std = moments(innov_sum, innov_sq, innov_count)
    return dict(bg_mean=bg_mean, bg_std=bg_std,
                target_mean=target_mean, target_std=target_std,
                innov_mean=innov_mean, innov_std=innov_std,
                innov_count=innov_count)


def load_static(path):
    with np.load(path, allow_pickle=False) as d:
        fields = [np.asarray(d[k], dtype=np.float32) for k in ('terrain', 'grid_lat', 'grid_lon')]
    for field in fields:
        if field.shape != (NY, NX) or not np.isfinite(field).all():
            raise ValueError(f'Invalid static field shape/values: {field.shape}')
    stack = np.stack(fields)
    means = stack.mean(axis=(1, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    stds = stack.std(axis=(1, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    return ((stack - means) / np.maximum(stds, 1e-6)).astype(np.float32)


def make_case(path, norm, static):
    a = load_sample(path)
    bg = (a['background'] - norm['bg_mean'][:, None, None]) / norm['bg_std'][:, None, None]
    # Missing observations remain zero after normalization.
    mask = a['obs_mask']
    innov = ((a['obs_innovation_grid'] - norm['innov_mean'][:, None, None]) /
             norm['innov_std'][:, None, None]) * mask
    target = ((a['target_increment'] - norm['target_mean'][:, None, None]) /
              norm['target_std'][:, None, None])
    x = np.concatenate((bg, innov, mask, static), axis=0).astype(np.float32)
    y = target.astype(np.float32)
    if x.shape != (18, NY, NX) or y.shape != (5, NY, NX):
        raise RuntimeError(f'Unexpected case shapes {x.shape}, {y.shape}')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise RuntimeError('Nonfinite normalized case')
    return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


class NeighborMean8(nn.Module):
    def __init__(self):
        super().__init__()
        kernel = torch.ones(1, 1, 3, 3)
        kernel[0, 0, 1, 1] = 0.
        self.register_buffer('kernel', kernel)

    def forward(self, x):
        b, c, h, w = x.shape
        k = self.kernel.to(dtype=x.dtype)
        sums = F.conv2d(x, k.repeat(c, 1, 1, 1), padding=1, groups=c)
        counts = F.conv2d(torch.ones((b, 1, h, w), dtype=x.dtype, device=x.device),
                          k, padding=1)
        return sums / counts.clamp_min(1.)


class GraphBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.agg = NeighborMean8()
        self.self_map = nn.Conv2d(width, width, 1)
        self.neighbor_map = nn.Conv2d(width, width, 1)
        self.norm = nn.GroupNorm(min(8, width), width)

    def forward(self, x):
        return x + F.gelu(self.norm(self.self_map(x) + self.neighbor_map(self.agg(x))))


class GlobalViTBranch(nn.Module):
    def __init__(self, width, patch, dim, depth, heads):
        super().__init__()
        if dim % heads:
            raise ValueError('ViT embedding dimension must be divisible by heads')
        self.patch = patch
        self.hp = math.ceil(NY / patch) * patch
        self.wp = math.ceil(NX / patch) * patch
        self.token_rows = self.hp // patch
        self.token_cols = self.wp // patch
        self.n_tokens = self.token_rows * self.token_cols
        self.patch_embed = nn.Conv2d(width, dim, patch, stride=patch)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_tokens, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads,
                                           dim_feedforward=4*dim,
                                           dropout=0., activation='gelu',
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth,
                                                 norm=nn.LayerNorm(dim),
                                                 enable_nested_tensor=False)
        self.unpatch = nn.ConvTranspose2d(dim, width, patch, stride=patch)
        self.out_norm = nn.GroupNorm(min(8, width), width)
        self.fusion_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, h):
        dy, dx = self.hp - h.shape[-2], self.wp - h.shape[-1]
        top, bottom = dy//2, dy-dy//2
        left, right = dx//2, dx-dx//2
        hp = F.pad(h, (left, right, top, bottom), mode='reflect')
        z = self.patch_embed(hp)
        b, dim, ty, tx = z.shape
        tokens = z.flatten(2).transpose(1, 2) + self.pos_embed.to(dtype=z.dtype)
        tokens = self.transformer(tokens)
        z = tokens.transpose(1, 2).reshape(b, dim, ty, tx)
        g = self.unpatch(z)
        g = g[..., top:top+NY, left:left+NX]
        return h + self.fusion_scale * F.gelu(self.out_norm(g))


class MultivariateGNNViT(nn.Module):
    def __init__(self, a):
        super().__init__()
        h = a.hidden_dim
        self.enc = nn.Sequential(nn.Conv2d(18, h, 1), nn.GELU())
        self.blocks = nn.ModuleList([GraphBlock(h) for _ in range(a.gnn_layers)])
        self.vit = GlobalViTBranch(h, a.patch_size, a.vit_dim,
                                   a.vit_depth, a.vit_heads)
        self.dec = nn.Sequential(nn.Conv2d(h, h, 1), nn.GELU(), nn.Conv2d(h, 5, 1))

    def forward(self, x):
        h = self.enc(x)
        for block in self.blocks:
            h = block(h)
        return self.dec(self.vit(h))


def main():
    a = parse_args()
    if a.norm_samples < 2 or a.batch_size < 1:
        raise ValueError('Require norm-samples >= 2 and batch-size >= 1')
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if not torch.cuda.is_available():
        raise RuntimeError('This smoke test requires an H100/CUDA GPU')
    torch.cuda.manual_seed_all(a.seed)
    device = torch.device('cuda')
    files = sorted(a.samples_root.glob('multivariate_sample_*.npz'))
    needed = max(a.norm_samples, a.batch_size)
    if len(files) < needed:
        raise RuntimeError(f'Found {len(files)} samples, need at least {needed}')
    print('Dataset directory:', a.samples_root, flush=True)
    print('Available samples:', len(files), flush=True)
    print('Normalization: PROVISIONAL, software test ONLY', flush=True)
    norm = calculate_norm(files[:a.norm_samples])
    static = load_static(a.static_file)
    print('Channels:', CHANNELS, flush=True)
    for i, var in enumerate(CHANNELS):
        print(f'  {var:>2}: background std={norm["bg_std"][i]:.6g}, '
              f'innovation std={norm["innov_std"][i]:.6g}, '
              f'increment std={norm["target_std"][i]:.6g}, '
              f'obs cells={int(norm["innov_count"][i])}', flush=True)
    cases = [make_case(p, norm, static) for p in files[:a.batch_size]]
    x = torch.stack([case[0] for case in cases]).to(device)
    y = torch.stack([case[1] for case in cases]).to(device)
    print('Input shape:', tuple(x.shape), 'Target shape:', tuple(y.shape), flush=True)
    model = MultivariateGNNViT(a).to(device)
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    print('Parameters:', sum(p.numel() for p in model.parameters()), flush=True)
    print('ViT tokens:', model.vit.n_tokens, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    # Full FP32 for the first numerical test. Mixed precision can follow.
    pred = model(x)
    if pred.shape != y.shape or not torch.isfinite(pred).all():
        raise RuntimeError('Output shape or finiteness test failed')
    losses = ((pred-y)**2).mean(dim=(0, 2, 3))
    loss = losses.mean()
    if not torch.isfinite(loss):
        raise RuntimeError('Nonfinite loss')
    torch.cuda.synchronize()
    forward_s = time.perf_counter()-t0
    t1 = time.perf_counter()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    if any(g is None for g in grads) or any(not torch.isfinite(g).all() for g in grads):
        raise RuntimeError('Missing or nonfinite gradient')
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not torch.isfinite(grad_norm):
        raise RuntimeError('Nonfinite gradient norm')
    opt.step()
    torch.cuda.synchronize()
    backward_step_s = time.perf_counter()-t1
    print('Per-variable normalized MSE:', flush=True)
    for name, value in zip(CHANNELS, losses.detach().cpu().tolist()):
        print(f'  {name:>2}: {value:.8f}', flush=True)
    print(f'Combined loss: {loss.item():.8f}', flush=True)
    print(f'Gradient norm before clipping: {grad_norm.item():.6g}', flush=True)
    print(f'Forward wall time: {forward_s:.3f} s', flush=True)
    print(f'Backward + optimizer wall time: {backward_step_s:.3f} s', flush=True)
    print(f'Peak allocated GPU memory: {torch.cuda.max_memory_allocated()/1024**2:.1f} MiB', flush=True)
    print('OUTPUT SHAPE: PASS', flush=True)
    print('FINITE LOSS AND GRADIENTS: PASS', flush=True)
    print('OPTIMIZER STEP: PASS', flush=True)
    print('MULTIVARIATE GNN+ViT SMOKE TEST: PASS', flush=True)


if __name__ == '__main__':
    main()

