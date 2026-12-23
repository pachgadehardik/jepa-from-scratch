"""Frozen-feature evaluation of a checkpoint: k-NN + linear probe on the full splits.

    python eval.py --ckpt runs/cifar10_vit_tiny/ckpt.pt
    python eval.py --ckpt runs/x/ckpt.pt --random-init   # same architecture, untrained
    python eval.py --ckpt runs/x/ckpt.pt --pixels        # raw-pixel baseline
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from jepa.data import build_dataset
from jepa.metrics import embedding_stats, extract_features, knn_accuracy, linear_probe
from train import build_models


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--which", default="target_encoder", choices=["target_encoder", "encoder"])
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--pixels", action="store_true")
    ap.add_argument("--probe-epochs", type=int, default=100)
    args = ap.parse_args(argv)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    d = cfg["data"]
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tr = DataLoader(build_dataset(d["name"], d["root"], "train", d["img_size"]), batch_size=512)
    te = DataLoader(build_dataset(d["name"], d["root"], "test", d["img_size"]), batch_size=512)

    if args.pixels:
        name = "raw_pixels"
        get = lambda loader: (torch.cat([x.flatten(1) for x, _ in loader]), torch.cat([y for _, y in loader]))
        (ftr, ytr), (fte, yte) = get(tr), get(te)
    else:
        enc, _ = build_models(cfg)
        name = "random_init" if args.random_init else args.which
        if not args.random_init:
            enc.load_state_dict(ck[args.which])
        enc = enc.to(device)
        ftr, ytr = extract_features(enc, tr, device)
        fte, yte = extract_features(enc, te, device)

    res = {"features": name, "dim": ftr.size(1), **embedding_stats(fte),
           "knn": knn_accuracy(ftr, ytr, fte, yte),
           "linear_probe": linear_probe(ftr, ytr, fte, yte, epochs=args.probe_epochs)}
    print(json.dumps(res, indent=2))
    with open(os.path.join(os.path.dirname(args.ckpt), f"eval_{name}.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
