import numpy as np

def sequence_mask(values: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Zero out positions j >= lengths[i] in each row i."""
    # Your code here
    cols = np.arange(len(values[0])) 
    return np.where(cols < lengths.reshape(-1, 1), values, 0)
