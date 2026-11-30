"""Transport map T: R^k -> R^2, the network from Kovachki's board:
    Linear(k, d) -> SELU -> Linear(d, d') -> SELU -> Linear(d', 2),  d, d' ~ 1e3
"""
import torch
import torch.nn as nn

ACTIVATIONS = {"selu": nn.SELU, "tanh": nn.Tanh, "silu": nn.SiLU, "relu": nn.ReLU}


def make_T(k=2, width=1000, activation="selu", out_dim=2):
    act = ACTIVATIONS[activation]
    return nn.Sequential(
        nn.Linear(k, width), act(),
        nn.Linear(width, width), act(),
        nn.Linear(width, out_dim),
    )


if __name__ == "__main__":
    # Self-checks: run `python model.py`.
    for k in [1, 2, 8]:
        T = make_T(k)
        n_params = sum(p.numel() for p in T.parameters())
        y = T(torch.randn(500, k))
        print(f"k={k}: params {n_params:,}, output shape {tuple(y.shape)}, "
              f"output mean {y.mean(0).tolist()}, std {y.std(0).tolist()}")