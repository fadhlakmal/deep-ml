import numpy as np

def normalize(batch):
    # batch: a list of examples, each a list of one layer's outputs
    # return the batch rescaled to a standard size, same shape
    batch = np.array(batch)
    m = batch.mean(axis=1, keepdims=True)
    v = batch.var(axis=1, keepdims=True)
    eps = 1e-5
    return (batch - m) / np.sqrt(v + eps)