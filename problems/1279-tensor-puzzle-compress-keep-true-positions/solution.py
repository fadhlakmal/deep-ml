import numpy as np

def compress(g: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Pack v[g] into the front of a zero vector of length len(v)."""
    # Your code here
    pack = np.zeros(len(v))
    mask = v[g]
    pack[:len(mask)] = mask
    return pack