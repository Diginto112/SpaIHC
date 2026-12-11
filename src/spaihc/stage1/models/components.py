import torch
from torch import nn


def create_mlp(
    in_dim: int | None = None,
    hid_dims: list[int] | None = None,
    act: nn.Module | None = None,
    dropout: float = 0.0,
    out_dim: int | None = None,
    batch_norm: bool = False,
    end_with_fc: bool = True,
) -> nn.Sequential:
    hidden_dimensions = hid_dims or []
    activation = act or nn.ReLU()
    layers: list[nn.Module] = []
    for hidden_dimension in hidden_dimensions:
        layers.append(nn.Linear(in_dim, hidden_dimension))
        if batch_norm:
            layers.append(nn.BatchNorm1d(hidden_dimension))
        layers.extend([activation, nn.Dropout(dropout)])
        in_dim = hidden_dimension
    layers.append(nn.Linear(in_dim, out_dim))
    if not end_with_fc:
        layers.extend([activation, nn.Dropout(dropout)])
    return nn.Sequential(*layers)
