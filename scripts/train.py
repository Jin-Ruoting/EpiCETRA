#!/usr/bin/env python3
"""Train one seed using frozen G4 settings or E003/E118 transfer selection."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.utils.data import DataLoader

from epicetra.data import EIDS, load_samples, split_samples, targets, fit_signal_stats, cache_features
from epicetra.training import FeatureDataset, fit, load_model, metrics, predict, write_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", choices=("g4", "transfer"), default="g4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, help="Default: 13 for G4; up to 100 for transfer")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    sample_file = args.data_root/"prepared/samples.csv"
    train, val, test = split_samples(load_samples(sample_file), args.protocol)
    args.output.mkdir(parents=True, exist_ok=False)
    stats = fit_signal_stats(args.data_root, train, "E003" if args.protocol == "transfer" else None)
    (args.output/"signal_stats.json").write_text(json.dumps(stats, indent=2, allow_nan=False)+"\n")
    membership = {name: [r["gene_id"]+":"+r["eid"] for r in rows]
                  for name, rows in (("train", train), ("validation", val), ("test", test))}
    membership["sample_file_sha256"] = hashlib.sha256(sample_file.read_bytes()).hexdigest()
    (args.output/"split.json").write_text(json.dumps(membership, indent=2)+"\n")
    x = cache_features(args.data_root, train, stats, args.output/"train.npy")
    validation = None
    if val:
        validation = (cache_features(args.data_root, val, stats, args.output/"validation.npy"), val, targets(val))
    checkpoint = fit(x, train, targets(train), args.output, stats, args.protocol,
                     args.seed, args.epochs, validation, args.device, args.batch_size)
    # Test targets are converted only after the trained model is frozen.
    model, state = load_model(checkpoint, args.device)
    tx = cache_features(args.data_root, test, stats, args.output/"test.npy")
    loader = DataLoader(FeatureDataset(tx, test, conditioning_eid=state["conditioning_eid"]), batch_size=args.batch_size)
    p = predict(model, loader, args.device, state["target_mean"], state["target_std"])
    write_predictions(args.output/"predictions.csv", test, p)
    y = targets(test)
    valid = np.isfinite(y)
    scored = [row for row, keep in zip(test, valid) if keep]
    expected_eids = set(EIDS) if args.protocol == "g4" else set(EIDS)-{"E003", "E118"}
    if {row["eid"] for row in scored} != expected_eids:
        raise ValueError("One or more test EIDs have no valid expression targets")
    report = metrics(y[valid], p[valid], scored)
    report.update(protocol=args.protocol, seed=args.seed, epoch=state["epoch"], excluded_invalid_targets=int((~valid).sum()))
    (args.output/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report["macro"], indent=2))


if __name__ == "__main__":
    main()
