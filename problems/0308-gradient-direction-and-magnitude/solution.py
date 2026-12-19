import numpy as np

def gradient_direction_magnitude(gradient: list) -> dict:
    """
    Calculate the magnitude and direction of a gradient vector.
    
    Args:
        gradient: A list representing the gradient vector
    
    Returns:
        Dictionary containing:
        - magnitude: The L2 norm of the gradient
        - direction: Unit vector in direction of steepest ascent
        - descent_direction: Unit vector in direction of steepest descent
    """
    # Your code here
    g = np.array(gradient)
    l2 = np.linalg.norm(g)
    grad = g / l2 if l2 > 0 else np.zeros_like(g)
    return {
        'magnitude':l2, 
        'direction':grad, 
        'descent_direction':-grad
        }