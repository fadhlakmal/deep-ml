import torch
import torch.nn as nn


def pad_collate(batch, pad_value=0):
    # TODO: split the batch into sequences and labels
    # TODO: compute lengths and the batch's max length
    # TODO: build the padded (B, T_max) tensor filled with pad_value
    # TODO: build the (B, T_max) bool mask, True at real tokens
    # TODO: return (padded, lengths, mask, labels)
    seqs, labels = zip(*batch)
    labels = torch.tensor(labels, dtype=torch.long)    
    lengths = torch.tensor([seq.size(0) for seq in seqs], dtype=torch.long)
    T_max = torch.max(lengths).item()
    B = len(labels)
    
    padded = torch.full((B, T_max), pad_value, dtype=torch.long)
    for i, seq in enumerate(seqs):
        padded[i, :seq.size(0)] = seq
        
    mask = torch.arange(T_max)[None, :] < lengths[:, None]

    return padded, lengths, mask, labels