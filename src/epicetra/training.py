"""Fixed G4 refitting and E003-to-unseen-EID transfer training."""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from .data import EIDS, MARKS
from .models import EpiCETRA


class PearsonHuberLoss(nn.Module):
    def __init__(self, corr_weight=0.1):
        super().__init__()
        self.huber = nn.SmoothL1Loss()
        self.corr_weight = corr_weight

    def forward(self, pred, target):
        huber = self.huber(pred, target)
        pred_centered = pred - pred.mean()
        target_centered = target - target.mean()
        denom = pred_centered.norm() * target_centered.norm()
        if denom.detach().item() == 0:
            return huber
        corr = torch.sum(pred_centered * target_centered) / denom.clamp_min(1e-8)
        return huber + self.corr_weight * (1.0 - corr)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FeatureDataset(Dataset):
    def __init__(self, features, rows, y=None, mean=0.0, std=1.0, conditioning_eid=None):
        if tuple(features.shape) != (len(rows), 9, 408):
            raise ValueError("Features must have shape [N,9,408] aligned with sample rows")
        self.x = features
        self.eids = [EIDS.index(conditioning_eid or row["eid"]) for row in rows]
        self.y = np.zeros(len(rows), dtype=np.float32) if y is None else (np.asarray(y)-mean)/std

    def __len__(self):
        return len(self.eids)

    def __getitem__(self, i):
        return (torch.from_numpy(np.array(self.x[i], copy=True)), self.eids[i],
                torch.tensor([self.y[i]], dtype=torch.float32))


def metrics(y, prediction, rows):
    def compute(a, b):
        mse = float(np.mean((a-b)**2))
        return {
            "n": len(a), "mse": mse, "rmse": float(np.sqrt(mse)),
            "mae": float(np.mean(np.abs(a-b))),
            "pearson": float(np.corrcoef(a, b)[0, 1]) if len(a)>1 and np.ptp(a)>0 and np.ptp(b)>0 else None,
            "r2": float(1-np.sum((a-b)**2)/np.sum((a-a.mean())**2)) if np.ptp(a)>0 else None,
        }
    y, prediction = np.asarray(y, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    if len(y) == 0 or len(y) != len(rows) or y.shape != prediction.shape or not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError("Metrics require nonempty, aligned, finite arrays")
    eids = np.asarray([r["eid"] for r in rows])
    by_eid = {e: compute(y[eids==e], prediction[eids==e]) for e in EIDS if e in eids}
    macro = {k: float(np.mean([v[k] for v in by_eid.values()])) if all(v[k] is not None for v in by_eid.values()) else None
             for k in ("mse", "rmse", "mae", "pearson", "r2")}
    return {"by_eid": by_eid, "macro": macro, "pooled": compute(y, prediction)}


def predict(model, loader, device, mean, std):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for x, eid, _ in loader:
            p = model(x.to(device), eid.to(device)).cpu().numpy().reshape(-1)
            predictions.append(p*std+mean)
    result = np.concatenate(predictions)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite predictions")
    return result


def fit(features, rows, y, output, stats, protocol, seed=42, epochs=None,
        validation=None, device="cpu", batch_size=128):
    if batch_size < 1 or seed < 0 or seed >= 2**32:
        raise ValueError("Invalid batch size or seed")
    if protocol not in ("g4", "transfer") or (protocol == "transfer" and validation is None):
        raise ValueError("Transfer training requires the E118 validation partition")
    epochs = epochs if epochs is not None else (13 if protocol == "g4" else 100)
    if epochs < 1 or len(rows) == 0 or not np.isfinite(y).all():
        raise ValueError("Training requires positive epochs and finite nonempty targets")
    conditioning = "E003" if protocol == "transfer" else None
    set_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    mean, std = float(np.mean(y)), float(np.std(y)+1e-6)
    data = FeatureDataset(features, rows, y, mean, std, conditioning)
    loader = DataLoader(data, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model_config = dict(input_channels=9, sequence_length=408, d_model=128,
                        num_layers=2, num_cell_types=len(EIDS), cell_conditioning="film")
    model = EpiCETRA(**model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.2)
    loss_fn = PearsonHuberLoss(corr_weight=0.1)
    val_loader = None
    if validation is not None:
        vx, vr, vy = validation
        val_loader = DataLoader(FeatureDataset(vx, vr, conditioning_eid=conditioning), batch_size=batch_size)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output/"model.pt"
    if checkpoint.exists() or (output/"epochs.jsonl").exists():
        raise FileExistsError("Use a new run output directory")
    best, bad = -float("inf"), 0
    for epoch in range(1, epochs+1):
        model.train()
        total, count = 0., 0
        for x, eid, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x.to(device), eid.to(device)), target.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())*len(x)
            count += len(x)
        record = {"epoch": epoch, "loss": total/count, "lr": optimizer.param_groups[0]["lr"]}
        scheduler.step()
        save_model = val_loader is None and epoch == epochs
        if val_loader is not None:
            record["validation"] = metrics(vy, predict(model, val_loader, device, mean, std), vr)
            score = record["validation"]["macro"]["pearson"]
            if score is None:
                raise ValueError("Undefined validation Pearson correlation")
            save_model = score > best
            best, bad = (score, 0) if save_model else (best, bad+1)
        if save_model:
            torch.save({"state_dict": model.state_dict(), "model_config": model_config,
                        "eids": list(EIDS), "marks": list(MARKS), "signal_stats": stats,
                        "target_mean": mean, "target_std": std, "conditioning_eid": conditioning,
                        "protocol": protocol, "seed": seed, "epoch": epoch}, checkpoint)
        with (output/"epochs.jsonl").open("a") as handle:
            handle.write(json.dumps(record, allow_nan=False)+"\n")
        print(json.dumps(record, allow_nan=False), flush=True)
        if val_loader is not None and bad >= 12:
            break
    return checkpoint


def load_model(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state["eids"] != list(EIDS) or state["marks"] != list(MARKS):
        raise ValueError("Checkpoint EID/mark ordering does not match this release")
    model = EpiCETRA(**state["model_config"])
    model.load_state_dict(state["state_dict"], strict=True)
    return model.to(device), state


def write_predictions(path, rows, values):
    if len(rows) != len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid prediction output")
    with Path(path).open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["gene_id", "eid", "prediction_log2_rpkm_plus1"])
        writer.writerows((r["gene_id"], r["eid"], float(p)) for r, p in zip(rows, values))
