import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def mse(y_hat, y):
    return (np.sum((y - y_hat)**2)) / len(y)

def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    # Your code here
    updated_weights = initial_weights
    updated_bias = initial_bias

    mse_values = []

    for _ in range(epochs):
        z = features @ updated_weights + updated_bias
        y_hat = sigmoid(z)

        mse_values.append(mse(y_hat, labels))
        
        dl = 2 * (y_hat - labels) / len(labels)
        ds = dl * y_hat * (1 - y_hat)

        dw = ds @ features
        db = ds.sum()

        updated_weights -= learning_rate * dw
        updated_bias -= learning_rate * db
    
    return updated_weights.tolist(), updated_bias.tolist(), mse_values