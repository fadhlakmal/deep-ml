import numpy as np


def update_ratios(params, grads, lr, low=-4.0, high=-2.0):
    """For every 2-D parameter: {"index", "ratio" = log10(std(lr * grad) / std(param)), "status"}."""
    health = []
    for index, (param, grad) in enumerate(zip(params, grads)):
        if param.ndim != 2:
            continue
        std_p = np.std(param)
        ratio = None if std_p == 0 else np.log10(np.std(lr * grad) / std_p)
        status = "undefined" if std_p == 0 else "slow" if ratio < low else "fast" if ratio > high else "ok"
        health.append({
            "index": index, 
            "ratio": round(float(ratio), 3) if ratio is not None else None, 
            "status": status
        })
    return health

def lr_multiplier(ratios, target=-3.0):
    """The factor to multiply the learning rate by so the median ratio lands on target."""
    ratios_clean = [r for r in ratios if r is not None]
    med = np.median(ratios_clean)
    factor = 10**(target - med)
    return round(float(factor), 3)
