"""Dual-head spline-KAN extension: q and surface pressure (ps).
Keeps the original GNN-ViT backbone and t/u/v standard head.
Channel order: t, q, u, v, ps.
"""
import torch
from torch import nn
from test_multivariate_gnn_vit_v0 import MultivariateGNNViT
from oklahoma_gnn_vit_kan_q_v1 import MoistureSplineKAN


class MultivariateGNNViTKANQPS(MultivariateGNNViT):
    def __init__(self, a):
        super().__init__(a)
        h = a.hidden_dim
        self.dec = nn.Sequential(nn.Conv2d(h, h, 1), nn.GELU())
        self.standard_head = nn.Conv2d(h, 3, 1)  # t, u, v
        self.q_head = MoistureSplineKAN(h)
        self.ps_head = MoistureSplineKAN(h)

    def forward(self, x):
        h = self.enc(x)
        for block in self.blocks:
            h = block(h)
        z = self.dec(self.vit(h))
        standard = self.standard_head(z)
        q = self.q_head(z).to(standard.dtype)
        ps = self.ps_head(z).to(standard.dtype)
        return torch.cat((standard[:, 0:1], q, standard[:, 1:3], ps), dim=1)

