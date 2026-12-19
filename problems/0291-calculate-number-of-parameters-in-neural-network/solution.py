import math

def count_parameters(layers: list) -> int:
    """
    Count the total number of trainable parameters in a neural network.
    
    Args:
        layers: A list of dictionaries describing each layer.
                Each dict contains 'type' and layer-specific parameters.
    
    Returns:
        Total number of trainable parameters as an integer.
    """
    # Your code here
    total = 0
    for layer in layers:
        if layer["type"] == "dense":
            total += layer["input_size"] * layer["output_size"]
        if layer["type"] == "conv2d":
            total += layer["in_channels"] * layer["out_channels"] * (math.prod(layer["kernel_size"]) if isinstance(layer["kernel_size"], tuple) else layer["kernel_size"]**2)
        if layer["type"] == "embedding":
            total += layer["num_embeddings"] * layer["embedding_dim"]
        if layer.get("use_bias"):
            total += layer["output_size"] if layer["type"] == "dense" else layer["out_channels"]

    return total