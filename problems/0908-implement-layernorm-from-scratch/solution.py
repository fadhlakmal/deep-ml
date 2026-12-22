import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    # TODO: normalize over the last dim, then affine-transform with gamma and beta
    mu = x.mean(dim=-1, keepdim=True)
    s = x.var(dim=-1, correction=0, keepdim=True)
    y = gamma * (x - mu) / torch.sqrt(s + eps) + beta
    return y