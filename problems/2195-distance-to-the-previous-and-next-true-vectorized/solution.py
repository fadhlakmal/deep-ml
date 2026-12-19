import numpy as np

def true_distances(mask):
    """Distance to the previous and next True along the last axis, -1 where none exists."""
    mask = np.asarray(mask, dtype=bool)
    n = mask.shape[-1]
    idx = np.arange(n)
    l_idx = np.where(mask, idx, -1)
    ml = np.maximum.accumulate(l_idx, axis=-1)
    r_idx = np.where(mask, idx, n)
    mr = np.flip(np.minimum.accumulate(np.flip(r_idx, axis=-1), axis=-1), axis=-1)
    
    return {
        'prev': np.where(ml == -1, -1, idx - ml).tolist(),
        'next': np.where(mr == n, -1, mr - idx).tolist()
    }
