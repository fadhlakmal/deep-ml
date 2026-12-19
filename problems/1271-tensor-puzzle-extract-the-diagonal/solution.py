import numpy as np

def diag(A: np.ndarray) -> np.ndarray:
    """Return the main diagonal of square matrix A."""
    # Your code here
    ind = [i * A.shape[0]  + i for i in range(A.shape[1])]
    print(ind)
    return A.flatten()[ind]
