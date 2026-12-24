import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def preflight(model, x, y, num_classes, steps=100, lr=0.01, init_tol=0.3, overfit_target=0.05):
    """Run the shape, init-loss and overfit-one-batch checks; return the report dict.""" 
    init_loss = None
    expected_init_loss = math.log(num_classes)
    init_loss_ok = False
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    overfit_ok = False
    
    state = model.training

    model.eval()
    with torch.no_grad():
        z = model(x)
    shape_ok = (z.shape == (y.shape[0], num_classes))

    if shape_ok:
        loss = F.cross_entropy(z, y)
        init_loss = loss.item()
        init_loss_ok = (abs(init_loss - expected_init_loss) <= init_tol)

        if trainable_params > 0:
            model_copy = copy.deepcopy(model)
            opt = torch.optim.Adam(model_copy.parameters(), lr=lr)
            
            model_copy.eval()
            for step in range(steps):
                opt.zero_grad()
                z_copy = model_copy(x)
                loss_copy = F.cross_entropy(z_copy, y)
                loss_copy.backward()
                opt.step()
            
            with torch.no_grad():
                logits = model_copy(x)
            final_loss = F.cross_entropy(logits, y)
            overfit_ok = bool(final_loss < overfit_target)
    
    model.train(state)
    
    return {
        "shape_ok": shape_ok,
        "init_loss": round(init_loss, 3) if init_loss is not None else init_loss,
        "expected_init_loss": round(expected_init_loss, 3),
        "init_loss_ok": init_loss_ok,
        "trainable_params": trainable_params,
        "overfit_ok": overfit_ok,
    }