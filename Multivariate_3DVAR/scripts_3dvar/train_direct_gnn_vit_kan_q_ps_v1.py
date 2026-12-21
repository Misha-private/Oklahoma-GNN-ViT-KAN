#!/usr/bin/env python3
"""Train GNN-ViT with separate spline-KAN q and ps heads on direct data."""
import train_direct_gnn_vit_v1  # activate validated direct-data patches
import train_oklahoma_multivariate_gnn_vit_v0 as trainer
from oklahoma_gnn_vit_kan_q_ps_v1 import MultivariateGNNViTKANQPS

trainer.MultivariateGNNViT = MultivariateGNNViTKANQPS

if __name__ == '__main__':
    trainer.main()
