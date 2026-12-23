import numpy as np

def smooth_labels(y_true, num_classes, epsilon):
    """
    Create smoothed one-hot target vectors.

    Args:
        y_true: Iterable[int] of shape (N,) with values in [0, K-1]
        num_classes: int, total number of classes (K)
        epsilon: float in [0, 1]

    Returns:
        np.ndarray of shape (N, K) with smoothed probabilities.
    """
    # Your implementation here
    if epsilon > 1 or epsilon < 0:
        raise ValueError()
    y_true = np.array(y_true)
    tk = epsilon / num_classes
    ty = 1 - epsilon + epsilon / num_classes
    prob = np.full((y_true.shape[0], num_classes), tk)
    prob[np.arange(y_true.shape[0]), y_true] = ty
    return prob

def logsumexp(x):
    x_max = np.max(x, axis=1, keepdims=True)
    x_max = np.where(np.isfinite(x_max), x_max, 0.0)
    lse = x_max + np.log(np.sum(np.exp(x - x_max), axis=1, keepdims=True))
    return lse 

def label_smoothing_cross_entropy(logits, y_true, num_classes, epsilon=0.1, round_decimals=None):
    """
    Compute mean cross-entropy between logits and smoothed targets using stable log-softmax.

    Args:
        logits: Array-like of shape (N, K), model output scores.
        y_true: Array-like of shape (N,), integer class indices.
        num_classes: int, number of classes (K).
        epsilon: float in [0, 1].
        round_decimals: int | None, round the loss to this many decimals if given.

    Returns:
        float: Mean cross-entropy loss.
    """
    # Your implementation here
    logits = np.array(logits)
    y_true = np.array(y_true)
    if logits.ndim < 2 or logits.shape[1] != num_classes:
        raise ValueError()
    tik = smooth_labels(y_true, num_classes, epsilon)
    log_softmax = logits - logsumexp(logits)
    l = np.mean(-(np.sum(tik * log_softmax, axis=1)))
    return round((l), round_decimals) if round_decimals else l