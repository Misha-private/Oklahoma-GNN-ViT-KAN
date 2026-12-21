"""Moisture-only spline KAN extension for Oklahoma GNN+ViT.
Place beside test_multivariate_gnn_vit_v0.py.
"""
import torch
from torch import nn
from torch.nn import functional as F
from test_multivariate_gnn_vit_v0 import MultivariateGNNViT

class MoistureSplineKAN(nn.Module):
    """Pointwise piecewise-linear spline KAN with learned univariate functions."""
    def __init__(self, width=64, features=8, knots=9, bound=3.0):
        super().__init__()
        self.project = nn.Conv2d(width, features, 1)
        self.register_buffer('centers', torch.linspace(-bound, bound, knots))
        self.spacing = 2.0 * bound / (knots - 1)
        self.coeff = nn.Parameter(torch.zeros(features, knots))
        self.linear = nn.Conv2d(features, 1, 1)
        self.bias = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.coeff, std=0.01)

    def forward(self, h):
        # float32 spline arithmetic under AMP, to avoid narrow half precision knots.
        z = torch.tanh(self.project(h).float()) * 3.0
        basis = (1.0 - (z.unsqueeze(2) - self.centers[None, None, :, None, None]).abs() / self.spacing).clamp_min(0.0)
        spline = (basis * self.coeff[None, :, :, None, None]).sum(dim=(1, 2), keepdim=False).unsqueeze(1)
        return self.linear(z) + spline + self.bias

class MultivariateGNNViTKANQ(MultivariateGNNViT):
    def __init__(self, a):
        super().__init__(a)
        h = a.hidden_dim
        self.dec = nn.Sequential(nn.Conv2d(h, h, 1), nn.GELU())
        self.standard_head = nn.Conv2d(h, 4, 1)
        self.q_head = MoistureSplineKAN(h)

    def forward(self, x):
        h = self.enc(x)
        for block in self.blocks:
            h = block(h)
        z = self.dec(self.vit(h))
        standard = self.standard_head(z)
        moisture = self.q_head(z)
        return torch.cat((standard[:, 0:1], moisture.to(standard.dtype), standard[:, 1:]), dim=1)

