import torch
import torch.nn as nn

def build_mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    # TODO: return a Sequential of Linear -> ReLU -> Linear
    linear1 = nn.Linear(in_dim, hidden_dim)
    relu = nn.ReLU()
    linear2 = nn.Linear(hidden_dim, out_dim)

    model = nn.Sequential(
        linear1,
        relu,
        linear2,
    )

    return model
