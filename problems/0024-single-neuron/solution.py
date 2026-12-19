import math
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def mse(y_hat, y):
    return np.sum((y - y_hat)**2) / len(y)

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    # Your code here
    features = np.array(features)
    weights = np.array(weights)
    bias = np.array(bias)
    labels = np.array(labels)
    z = features @ weights + bias
    y_hat = sigmoid(z)
    l = mse(y_hat, labels)
    return y_hat, l