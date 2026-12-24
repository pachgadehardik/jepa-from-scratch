"""Train a small I-JEPA.

    python train.py --config configs/cifar10_vit_tiny.yaml
    python train.py --config configs/digits_cpu.yaml --set optim.epochs=50 out_dir=runs/quick
    python train.py --config configs/cifar10_vit_tiny.yaml --resume runs/cifar10_resume   # run it again to continue

Every `eval.every` epochs it prints how the *target* (EMA) encoder is doing: k-NN accuracy, and two numbers that warn
of collapse, the spread (std_norm) and the effective rank (erank). The same numbers go into <out_dir>/log.jsonl, and
`python plot.py <out_dir>` draws them.
"""
import argparse
import copy
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from jepa.data import build_dataset
from jepa.masks import sample_masks
from jepa.metrics import embedding_stats, extract_features, knn_accuracy
from jepa.resume import load_state, restore_random_state, save_state
from jepa.vit import Predictor, ViTEncoder, gather_tokens


def parse_value(text):
    value = yaml.safe_load(text)
    if isinstance(value, str):  # YAML reads 5e-4 as text; only 5.0e-4 is a number to it
        try:
            return float(value)
        except ValueError:
            pass
    return value


def load_config(path, overrides):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = parse_value(value)
    return cfg


def cosine(start, end, step, total):
    return end + 0.5 * (start - end) * (1 + math.cos(math.pi * min(step, total) / total))


def build_models(cfg):
    m, d = cfg["model"], cfg["data"]
    enc = ViTEncoder(d["img_size"], m["patch_size"], 3, m["dim"], m["depth"], m["heads"])
    pred = Predictor(enc.grid, m["dim"], m["pred_dim"], m["pred_depth"], m["pred_heads"])
    return enc, pred


def best_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides like optim.lr=5e-4")
    ap.add_argument("--resume", metavar="FOLDER", default=os.environ.get("RESOURCE_MESH_CHECKPOINT"),
                    help="save the run's full state here after every epoch, and continue from it if it is there "
                         "(default: the folder Resource Mesh gives a job)")
    ap.add_argument("--replan", action="store_true",
                    help="with --resume: continue the saved run with another optim.epochs. The learning rate, weight decay "
                         "and EMA schedules follow the new length from the next step on; replanned.json records the change")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    with open(os.path.join(cfg["out_dir"], "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)

    seed = cfg.get("seed", 0)
    random.seed(seed)
    torch.manual_seed(seed)
    device = cfg.get("device") or best_device()
    amp = device == "cuda" and cfg.get("amp", True)

    d, o, mk, ev = cfg["data"], cfg["optim"], cfg["mask"], cfg["eval"]
    nw = cfg.get("num_workers", 4)
    pre_ds = build_dataset(d["name"], d["root"], "pretrain", d["img_size"], d.get("crop_scale", (0.3, 1.0)))
    tr_ds = build_dataset(d["name"], d["root"], "train", d["img_size"])
    te_ds = build_dataset(d["name"], d["root"], "test", d["img_size"])
    # Workers that live on between epochs carry random state no file can restore, so a resumable run starts new ones.
    loader = DataLoader(pre_ds, batch_size=o["batch_size"], shuffle=True, drop_last=True,
                        num_workers=nw, pin_memory=device == "cuda", persistent_workers=nw > 0 and not args.resume)
    tr_loader = DataLoader(tr_ds, batch_size=512, num_workers=nw)
    te_loader = DataLoader(te_ds, batch_size=512, num_workers=nw)

    encoder, predictor = build_models(cfg)
    encoder, predictor = encoder.to(device), predictor.to(device)
    target_mode = cfg.get("target_mode", "ema")  # "ema" (I-JEPA) or "online_grad" (collapse ablation)
    target_encoder = copy.deepcopy(encoder).requires_grad_(False)
    n_params = sum(p.numel() for p in encoder.parameters()) / 1e6
    n_pred = sum(p.numel() for p in predictor.parameters()) / 1e6
    print(f"encoder {n_params:.2f}M params, predictor {n_pred:.2f}M, grid {encoder.grid}x{encoder.grid}, device {device}")

    params = list(encoder.parameters()) + list(predictor.parameters())
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "wd": True}, {"params": no_decay, "wd": False, "weight_decay": 0.0}],
                            lr=o["lr"], betas=(0.9, 0.95))
    steps_per_epoch = len(loader)
    total = o["epochs"] * steps_per_epoch
    warmup = int(o["warmup_epochs"] * steps_per_epoch)
    ema0, ema1 = o["ema"]

    def evaluate(epoch, step, loss_avg, t0):
        eval_enc = encoder if target_mode == "online_grad" else target_encoder
        mb = ev.get("max_batches")
        ftr, ytr = extract_features(eval_enc, tr_loader, device, mb)
        fte, yte = extract_features(eval_enc, te_loader, device, mb)
        rec = {"epoch": epoch, "step": step, "loss": loss_avg, **embedding_stats(fte),
               "knn": knn_accuracy(ftr, ytr, fte, yte, k=ev.get("knn_k", 20)),
               "lr": opt.param_groups[0]["lr"], "minutes": (time.time() - t0) / 60}
        name = "untrained" if epoch == 0 else f"epoch {epoch}/{o['epochs']}"
        print(f"{name:<13} k-NN {rec['knn']:.1%}   spread {rec['std_norm']:.4f}   effective rank {rec['erank']:.1f} "
              f"of {encoder.dim}   {rec['minutes']:.1f} min", flush=True)
        history.append(rec)
        with open(os.path.join(cfg["out_dir"], "log.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        encoder.train()

    def save_checkpoint(epoch):
        torch.save({"encoder": encoder.state_dict(), "target_encoder": target_encoder.state_dict(),
                    "predictor": predictor.state_dict(), "config": cfg, "epoch": epoch},
                   os.path.join(cfg["out_dir"], "ckpt.pt"))

    t0, step, done, history, replanned = time.time(), 0, 0, [], []
    saved = load_state(args.resume, cfg, args.replan) if args.resume else None
    if saved:
        encoder.load_state_dict(saved["encoder"])
        target_encoder.load_state_dict(saved["target_encoder"])
        predictor.load_state_dict(saved["predictor"])
        opt.load_state_dict(saved["optimizer"])
        step, done, history = saved["step"], saved["epoch"], saved["history"]
        t0 -= saved["seconds"]
        replanned = saved.get("replanned", [])
        planned = saved["config"]["optim"]["epochs"]
        if planned != o["epochs"]:
            replanned = replanned + [{"after_epoch": done, "from_epochs": planned, "to_epochs": o["epochs"]}]
            print(f"the plan changes from {planned} to {o['epochs']} epochs", flush=True)
        if replanned:
            with open(os.path.join(cfg["out_dir"], "replanned.json"), "w") as f:
                json.dump(replanned, f, indent=2)
        with open(os.path.join(cfg["out_dir"], "log.jsonl"), "w") as f:
            f.writelines(json.dumps(rec) + "\n" for rec in history)
        save_checkpoint(done)
        restore_random_state(saved["random"])
        print(f"continuing after epoch {done}", flush=True)
    else:
        evaluate(0, 0, None, t0)  # random-init baseline
    for epoch in range(done + 1, o["epochs"] + 1):
        encoder.train()
        predictor.train()
        running = []
        for x, _ in loader:
            x = x.to(device, non_blocking=True)
            B = x.size(0)
            # schedules
            lr0 = o.get("start_lr", 0.0)
            lr = lr0 + (o["lr"] - lr0) * step / max(1, warmup) if step < warmup else cosine(o["lr"], o["final_lr"], step - warmup, total - warmup)
            wd = cosine(o["weight_decay"], o["final_weight_decay"], step, total)
            for g in opt.param_groups:
                g["lr"] = lr
                if g["wd"]:
                    g["weight_decay"] = wd
            momentum = ema0 + (ema1 - ema0) * step / total

            # 1) hide: four target blocks, and a context block without them
            ctx_idx, tgt_list = sample_masks(B, encoder.grid, mk["num_targets"], tuple(mk["target_scale"]),
                                             tuple(mk["target_aspect"]), tuple(mk["context_scale"]), mk["min_keep"])
            ctx_idx = ctx_idx.to(device)
            tgt_idx = torch.cat([t.to(device) for t in tgt_list])  # (M*B, Kt)
            M = len(tgt_list)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                # 2) answer key: the full image through the target encoder, then layer-norm
                if target_mode == "online_grad":
                    h = encoder(x)  # gradients flow into the targets: expected to collapse
                else:
                    with torch.no_grad():
                        h = target_encoder(x)
                h = F.layer_norm(h, (h.size(-1),))
                h = gather_tokens(h.repeat(M, 1, 1), tgt_idx)
                # 3) guess: only the visible patches go through the context encoder, and the predictor
                # says what each hidden block is, given where it is
                z = encoder(x, ctx_idx)
                p = predictor(z.repeat(M, 1, 1), ctx_idx.repeat(M, 1), tgt_idx)
                if o.get("loss", "smooth_l1") == "l2":
                    loss = F.mse_loss(p.float(), h.float())
                else:
                    loss = F.smooth_l1_loss(p.float(), h.float())

            # 4) learn: the context encoder and predictor by gradients, the target encoder by following along (EMA)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if o.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(params, o["grad_clip"])
            opt.step()
            with torch.no_grad():
                for pt, po in zip(target_encoder.parameters(), encoder.parameters()):
                    pt.mul_(momentum).add_(po.detach(), alpha=1 - momentum)
            running.append(loss.item())
            if not math.isfinite(running[-1]):
                raise RuntimeError(f"loss became {running[-1]} at step {step}")
            step += 1

        loss_avg = sum(running) / len(running)
        print(f"epoch {epoch}/{o['epochs']}: loss {loss_avg:.4f}, {(time.time() - t0) / 60:.1f} min so far", flush=True)
        if epoch % ev["every"] == 0 or epoch == o["epochs"]:
            evaluate(epoch, step, loss_avg, t0)
        save_checkpoint(epoch)
        if args.resume:
            save_state(args.resume, encoder=encoder.state_dict(), target_encoder=target_encoder.state_dict(),
                       predictor=predictor.state_dict(), optimizer=opt.state_dict(), config=cfg, epoch=epoch, step=step,
                       history=history, seconds=time.time() - t0, replanned=replanned)


if __name__ == "__main__":
    main()
