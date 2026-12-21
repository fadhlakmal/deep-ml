import torch

def clip_grad_norm(parameters, max_norm: float) -> float:
    # TODO: compute total grad norm, scale in-place if it exceeds max_norm, return original norm
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return 0.0

    local_norm = torch.stack([g.detach().norm() for g in grads])
    global_norm = local_norm.norm().item()

    if global_norm > max_norm and global_norm > 0:
        scale = max_norm / global_norm
        with torch.no_grad():
            for g in grads:
                g.mul_(scale)

    return global_norm