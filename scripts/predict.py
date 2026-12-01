#!/usr/bin/env python3
"""Predict from a saved model using its training-fitted normalization."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from epicetra.data import load_samples, cache_features
from epicetra.training import FeatureDataset, load_model, predict, write_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True, help="CSV with gene_id,eid,chrom,tss,strand,neighbors,scores; rpkm is optional")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    model, state = load_model(args.checkpoint, args.device)
    rows = load_samples(args.samples)
    args.output.mkdir(parents=True, exist_ok=False)
    x = cache_features(args.data_root, rows, state["signal_stats"], args.output/"features.npy")
    data = FeatureDataset(x, rows, conditioning_eid=state["conditioning_eid"])
    values = predict(model, DataLoader(data, batch_size=128), args.device, state["target_mean"], state["target_std"])
    write_predictions(args.output/"predictions.csv", rows, values)


if __name__ == "__main__":
    main()
