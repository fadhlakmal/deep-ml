import torch

def cross_entropy(logits, targets):
    # TODO: numerically stable mean cross-entropy
    log_prob = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    ce = torch.gather(-log_prob, dim=1, index=targets.unsqueeze(1)).squeeze(1)
    return ce.mean()