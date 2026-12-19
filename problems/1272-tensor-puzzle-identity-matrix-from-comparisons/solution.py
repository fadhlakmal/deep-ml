import numpy as np

def eye(n: int) -> np.ndarray:
    """n x n identity matrix without np.eye."""
    # Your code here
    a = np.arange(n)
    b = np.arange(n)
    return (a == b.reshape(-1, 1)).astype(float) 
