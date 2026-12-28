"""Train the network. The best epoch is chosen on validation mines, never on test mines."""
from pathlib import Path
import csv
import math
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from .data import BalancedSampler, evaluation_rows
from .metrics import run_model
from .model import SiameseUNet
from .preprocess import to_input_torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def seed_worker(_):
    np.random.seed(torch.initial_seed() % 2 ** 32)   # different random flips in every worker


def eval_loader(ds, cfg, batch=64):
    rows = evaluation_rows(ds, cfg.max_eval_patches, cfg.seed)
    loader = DataLoader(Subset(ds, rows), batch_size=batch, num_workers=cfg.workers,
                        multiprocessing_context="fork" if cfg.workers else None)
    loader.dataset_sites = ds.sites
    return loader


def loss_fn(logits, mask, dice_weight):
    """Cross-entropy judges each pixel; Dice judges the overlap of the whole batch.

    Dice is close to F1, and it keeps the rare change pixels from being drowned out.
    """
    y = mask.float()
    bce = nn.functional.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return bce + dice_weight * dice


def predictor(model, device):
    """Wrap the network as predict(before_u8, after_u8) -> score, like the baselines."""
    model.eval()

    @torch.no_grad()
    def predict(before, after):
        with torch.autocast(device, enabled=device == "cuda"):
            logits = model(to_input_torch(before), to_input_torch(after))
        return torch.sigmoid(logits.float())[:, 0]
    return predict


def train(cfg, train_ds, val_ds, changed_fraction, device):
    set_seed(cfg.seed)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg.save(out / "config.json")

    model = SiameseUNet(cfg.encoder, cfg.pretrained).to(device)
    sampler = BalancedSampler(changed_fraction, cfg.blank_per_change, cfg.seed, cfg.max_train_patches)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler, drop_last=True,
                        num_workers=cfg.workers, worker_init_fn=seed_worker, pin_memory=device == "cuda",
                        multiprocessing_context="fork" if cfg.workers else None)
    val = eval_loader(val_ds, cfg)
    opt = torch.optim.AdamW(model.parameters(), cfg.learning_rate, weight_decay=cfg.weight_decay)
    plan = dict(epochs=cfg.epochs)

    def rate(step):   # rise for the first steps, then fall along a cosine to near zero
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        done = step / max(1, plan["epochs"] * len(loader))
        return 0.5 * (1 + math.cos(math.pi * min(1, done))) + 1e-3

    schedule = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    start, first, best = time.time(), 0, -1.0

    last = out / "last.pt"
    if last.exists():   # carry on after a stopped session
        ck = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        schedule.load_state_dict(ck["schedule"]); scaler.load_state_dict(ck["scaler"])
        first, best = ck["epoch"] + 1, ck["best"]
        sampler.epoch = first
        print(f"resuming at epoch {first + 1}, best validation F1 so far {best:.4f}")

    log_path = out / "training_log.csv"
    epoch = first
    while epoch < plan["epochs"]:
        model.train()
        t0, losses = time.time(), []
        for before, after, mask, _, _ in loader:
            before, after, mask = (x.to(device, non_blocking=True) for x in (before, after, mask))
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(to_input_torch(before, cfg.colour_jitter),
                               to_input_torch(after, cfg.colour_jitter))
            loss = loss_fn(logits.float()[:, 0], mask, cfg.dice_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); schedule.step()
            losses.append(loss.item())

        threshold, score = run_model(predictor(model, device), val, device=device).best_threshold()
        row = dict(epoch=epoch + 1, train_loss=round(float(np.mean(losses)), 4),
                   val_f1=round(score, 4), val_threshold=threshold,
                   minutes=round((time.time() - t0) / 60, 1))
        print(row, flush=True)
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, row)
            if f.tell() == 0:
                w.writeheader()
            w.writerow(row)
        if score > best:
            best = score
            torch.save(dict(model=model.state_dict(), encoder=cfg.encoder, threshold=threshold,
                            val_f1=score, epoch=epoch + 1), out / "best.pt")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), schedule=schedule.state_dict(),
                        scaler=scaler.state_dict(), epoch=epoch, best=best), last)
        epoch += 1
        # Too slow for the session? Plan fewer epochs, so that the learning rate still gets to its end.
        epoch_hours = (time.time() - t0) / 3600
        room = epoch + int(max(0, cfg.max_hours - (time.time() - start) / 3600) / epoch_hours)
        if room < plan["epochs"]:
            print(f"one epoch takes {60 * epoch_hours:.0f} min, so this run does {room} epochs, not {plan['epochs']}")
            plan["epochs"] = room
    return load_best(out, device)


def load_best(out_dir, device):
    ck = torch.load(Path(out_dir) / "best.pt", map_location=device, weights_only=True)
    model = SiameseUNet(ck["encoder"], pretrained=False).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck["threshold"]
