import torch

def dropout(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    # TODO: implement inverted dropout
    if p == 0 or not training:
        return x
    mask = torch.bernoulli(torch.full_like(x, 1 - p)).bool()
    x *= mask
    x /= (1 - p)
    return x
