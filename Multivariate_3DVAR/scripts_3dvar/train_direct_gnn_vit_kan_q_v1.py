#!/usr/bin/env python3
"""Direct-data trainer, moisture-only KAN. All original data functions retained."""
import train_direct_gnn_vit_v1  # applies validated direct-data patches to trainer
import train_oklahoma_multivariate_gnn_vit_v0 as trainer
from oklahoma_gnn_vit_kan_q_v1 import MultivariateGNNViTKANQ

trainer.MultivariateGNNViT = MultivariateGNNViTKANQ

if __name__ == '__main__':
    trainer.main()

