import torch
import torch.nn as nn


class EMA:
    def __init__(self, model, decay):
        # TODO: store decay and a detached clone of every named parameter
        self.shadow = {
            n: p.detach().clone() for n,p in model.named_parameters() 
        }
        self.decay = decay

    def update(self, model):
        # TODO: shadow = decay * shadow + (1 - decay) * param, in place,
        #       without touching the live model
        current = dict(model.named_parameters())
        for n, p in self.shadow.items():
            with torch.no_grad():
                p.mul_(self.decay) 
                p.add_((1 - self.decay) * current[n].detach())

    def copy_to(self, model):
        # TODO: write the shadow values into the model's parameters in place
        for n, p in model.named_parameters():
            with torch.no_grad():
                p.copy_(self.shadow[n].detach())

