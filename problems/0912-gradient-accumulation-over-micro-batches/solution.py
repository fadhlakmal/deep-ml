import torch
import numpy as np

def accumulated_step(model, micro_batches, optimizer, criterion):
    # TODO: zero grads, accumulate over micro-batches with proper scaling, step once, return mean loss
    optimizer.zero_grad()
    losses = []
    n = len(micro_batches)
    for x, y in micro_batches:
        logits = model(x)
        loss = criterion(logits, y)
        scaled = loss / n
        scaled.backward()
        losses.append(loss.item())
    optimizer.step()
    m_loss = np.mean(losses)
    return m_loss
    