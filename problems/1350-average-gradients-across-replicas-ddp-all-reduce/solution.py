import torch
import torch.nn as nn


def all_reduce_grads(replicas):
    # TODO: walk matching parameters across all replicas together
    # TODO: average the gradients that exist at each position
    # TODO: write the average back into every replica, in place
    for p in zip(*[list(m.parameters()) for m in replicas]):
        grads = [w.grad for w in p if w.grad is not None]
        if all(g is None for g in grads):
            continue
        avg = torch.stack(grads).mean(dim=0)
        with torch.no_grad():
            for w in p:
                if w.grad is None:
                    w.grad = avg.clone()
                else:
                    w.grad.copy_(avg)
