import numpy as np


def activation_health(acts, threshold=0.97):
    """One dict per layer: mean, std, saturated (% of values with |t| > threshold) and dead (neuron indices)."""
    health = []
    for act in acts:
        mean = float(np.mean(act))
        std = float(np.std(act))
        saturated = float(np.mean(np.abs(act) > threshold) * 100)
        dead = np.flatnonzero(np.all(np.abs(act) > threshold, axis=0))
        health.append({
            'mean': round(mean, 4), 
            'std': round(std, 4), 
            'saturated': round(saturated, 2), 
            'dead': dead.tolist()
        })
    return health