# --- cell 1 ---
import torch
import math

class MyTransform:
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (1, 28, 28) float tensor in [0,1]
        Return: transformed tensor, same shape/dtype.
        Must be non-identity and deterministic.
        """
        # TODO: implement your custom transformation logic here
        g = torch.Generator(device=x.device)
        g.manual_seed(0)
        alpha = 0.9975
        noise = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=g)
        x = 2 * x - 1
        x = math.sqrt(alpha) * x + math.sqrt(1 - alpha) * noise
        return x