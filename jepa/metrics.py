"""Collapse monitors and frozen-feature evaluation (k-NN and linear probe)."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def extract_features(encoder, loader, device, max_batches=None):
    encoder.eval()
    feats, labels = [], []
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        feats.append(encoder(x.to(device)).mean(dim=1).float().cpu())  # average-pool patch tokens
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


@torch.no_grad()
def embedding_stats(z: torch.Tensor) -> dict:
    """z: (N, D) features.

    std_norm  per-dimension std of L2-normalised features, times sqrt(D).
              About 1 when features spread over many directions, falls to 0 on
              collapse (all samples map to the same point). Scale-free.
    erank     effective rank = exp(entropy of normalised singular values) of the
              centred feature matrix. Ranges 1..D. A steady fall means
              dimensional collapse (features squeezed onto a few directions).
    """
    zn = F.normalize(z, dim=1)
    std_norm = zn.std(dim=0).mean().item() * z.size(1) ** 0.5
    s = torch.linalg.svdvals(z - z.mean(dim=0))
    p = s / s.sum().clamp_min(1e-12)
    erank = torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()).item()
    return {"std_norm": std_norm, "erank": erank, "raw_std": z.std(dim=0).mean().item()}


@torch.no_grad()
def knn_accuracy(train_f, train_y, test_f, test_y, k=20, temperature=0.07, num_classes=None):
    """Weighted k-NN on cosine similarity (the DINO-style protocol)."""
    num_classes = num_classes or int(train_y.max()) + 1
    train_f, test_f = F.normalize(train_f, dim=1), F.normalize(test_f, dim=1)
    correct = 0
    for i in range(0, len(test_f), 1024):
        sim = test_f[i:i + 1024] @ train_f.T
        w, idx = sim.topk(k, dim=1)
        votes = torch.zeros(len(idx), num_classes)
        votes.scatter_add_(1, train_y[idx], (w / temperature).exp())
        correct += (votes.argmax(1) == test_y[i:i + 1024]).sum().item()
    return correct / len(test_f)


def linear_probe(train_f, train_y, test_f, test_y, epochs=100, lr=1e-3, wd=1e-4, batch_size=256, seed=0):
    """Logistic regression on frozen, standardised features."""
    g = torch.Generator().manual_seed(seed)
    mean, std = train_f.mean(0), train_f.std(0) + 1e-6
    xtr, xte = (train_f - mean) / std, (test_f - mean) / std
    num_classes = int(train_y.max()) + 1
    clf = torch.nn.Linear(xtr.size(1), num_classes)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(0, len(xtr), batch_size):
            b = perm[i:i + batch_size]
            loss = F.cross_entropy(clf(xtr[b]), train_y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        return (clf(xte).argmax(1) == test_y).float().mean().item()
