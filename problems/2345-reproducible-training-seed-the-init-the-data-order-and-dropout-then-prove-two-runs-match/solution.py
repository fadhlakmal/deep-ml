import hashlib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---- provided
def make_model(in_dim, n_classes, p_drop=0.2):
    return nn.Sequential(nn.Linear(in_dim, 16), nn.ReLU(), nn.Dropout(p_drop), nn.Linear(16, n_classes))
# ---- end provided


def fingerprint(model):
    """Return the SHA-256 hex digest of every tensor in model.state_dict()."""
    h = hashlib.sha256()
    for t in model.state_dict().values():
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def train_run(X, y, n_classes, init_seed, data_seed, epochs=3, batch_size=4, lr=0.1):
    """Train make_model on (X, y) so the result depends only on the arguments; return it in eval mode."""
    torch.manual_seed(init_seed)
    model = make_model(X.shape[1], n_classes)
    
    g = torch.Generator().manual_seed(data_seed)
    dataset = TensorDataset(X, y)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
    )

    opt = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(epochs):
        for Xb, yb in loader:
            opt.zero_grad()
            logits = model(Xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
    model.eval()

    return model
