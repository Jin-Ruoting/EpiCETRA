"""The fixed 40 kb + eight distal-token feature representation."""
import csv
import random
from pathlib import Path

import numpy as np
import pyBigWig

EIDS = ("E003", "E004", "E005", "E006", "E007", "E016", "E066", "E114", "E116", "E118")
MARKS = ("H3K4me3", "H3K27ac", "H3K4me1", "H3K36me3", "H3K27me3", "H3K9me3", "H3K9ac")
GROUPS = {
    1: ("chr1", "chr5", "chr6", "chr8", "chr14", "chrY"),
    2: ("chr7", "chr10", "chr11", "chr12", "chr15", "chr21"),
    3: ("chr2", "chr3", "chr4", "chr16", "chr18", "chr20"),
    4: ("chr9", "chr13", "chr17", "chr19", "chr22", "chrX"),
}
CHROM_GROUP = {chrom: group for group, chroms in GROUPS.items() for chrom in chroms}


def load_samples(path):
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    seen = set()
    for row in rows:
        key = (row["gene_id"], row["eid"])
        if key in seen or row["eid"] not in EIDS or row["chrom"] not in CHROM_GROUP:
            raise ValueError(f"Invalid or duplicate sample: {key}")
        seen.add(key)
        row["tss"] = int(row["tss"])
        if row["strand"] not in ("+", "-") or row["tss"] < 0:
            raise ValueError(f"Invalid promoter: {key}")
    if not rows:
        raise ValueError("Empty sample table")
    return rows


def targets(rows):
    values = []
    for row in rows:
        try:
            value = float(row["rpkm"])
        except (KeyError, ValueError, TypeError):
            value = np.nan
        values.append(np.log2(value + 1) if np.isfinite(value) and value >= 0 else np.nan)
    return np.asarray(values, dtype=np.float32)


def split_samples(rows, protocol):
    if protocol == "g4":
        train = [r for r in rows if CHROM_GROUP[r["chrom"]] != 4]
        validation = []
        test = [r for r in rows if CHROM_GROUP[r["chrom"]] == 4]
    elif protocol == "transfer":
        train = [r for r in rows if r["eid"] == "E003"]
        validation = [r for r in rows if r["eid"] == "E118"]
        test = [r for r in rows if r["eid"] not in ("E003", "E118")]
    else:
        raise ValueError("protocol must be g4 or transfer")
    train = [r for r, y in zip(train, targets(train)) if np.isfinite(y)]
    validation = [r for r, y in zip(validation, targets(validation)) if np.isfinite(y)]
    if not train or not test or (protocol == "transfer" and not validation):
        raise ValueError("The requested split contains an empty partition")
    return train, validation, test


def read_signal(bw, chrom, start, end):
    """Return values and an observed-base mask; absent coverage is raw zero."""
    size = bw.chroms(chrom)
    if size is None or end <= start or end <= 0 or start >= size:
        raise ValueError(f"Invalid genomic window: {chrom}:{start}-{end}")
    left, right = max(0, start), min(size, end)
    values = np.asarray(bw.values(chrom, left, right, numpy=True), dtype=np.float32)
    observed = np.isfinite(values)
    if np.isinf(values).any():
        raise ValueError("Infinite bigWig signal")
    if not observed.all():
        covered = np.zeros(right-left, dtype=bool)
        for a, b, value in bw.intervals(chrom, left, right) or ():
            if not np.isfinite(value):
                raise ValueError("Nonfinite stored bigWig value")
            covered[max(a, left)-left:min(b, right)-left] = True
        if np.any(np.isnan(values) & covered) or np.any(observed & ~covered):
            raise ValueError("bigWig values and interval coverage disagree")
        values[~observed] = 0
    padding = (left-start, end-right)
    return np.pad(values, padding), np.pad(observed, padding)


def fit_signal_stats(root, rows, conditioning_eid=None):
    """Fit q1/q99 using training promoters only, with the research sampling rule."""
    stats = {}
    fit_eids = (conditioning_eid,) if conditioning_eid else EIDS
    for eid in fit_eids:
        pool = [r for r in rows if r["eid"] == eid]
        if not pool:
            raise ValueError(f"No training samples for {eid}")
        selected = random.Random(42).sample(pool, min(len(pool), 2000))
        for mark in MARKS:
            arrays, count = [], 0
            with pyBigWig.open(str(Path(root)/"hist"/f"{eid}-{mark}.bw")) as bw:
                for row in selected:
                    # Clipping before striding matches the research normalizer.
                    left = max(0, row["tss"]-20000)
                    right = min(bw.chroms(row["chrom"]), row["tss"]+20000)
                    signal, observed = read_signal(bw, row["chrom"], left, right)
                    array = signal[::20][observed[::20]]
                    array = np.clip(array, 0, None)[:max(0, 2000000-count)]
                    if len(array):
                        arrays.append(array)
                        count += len(array)
                    if count >= 2000000:
                        break
            if not arrays:
                raise ValueError(f"No observed training signal: {eid}:{mark}")
            q1, q99 = np.quantile(np.concatenate(arrays), [0.01, 0.99])
            if not np.isfinite([q1, q99]).all() or q99 <= q1:
                raise ValueError(f"Degenerate training signal: {eid}:{mark}")
            stats[f"{eid}:{mark}"] = {"q1": float(q1), "q99": float(q99)}
    if conditioning_eid:
        stats = {f"{eid}:{mark}": dict(stats[f"{conditioning_eid}:{mark}"])
                 for eid in EIDS for mark in MARKS}
    return stats


def neighbors(row):
    regions = row.get("neighbors", "").split(";") if row.get("neighbors") else []
    scores = row.get("scores", "").split(";") if row.get("scores") else []
    if len(regions) != len(scores):
        raise ValueError("Distal region and score counts differ")
    parsed = []
    for region, score in zip(regions, scores):
        chrom, span = region.split(":")
        start, end = map(int, span.split("-"))
        score = float(score)
        if start < 0 or end <= start or not np.isfinite(score):
            raise ValueError("Invalid distal interval or score")
        if chrom == row["chrom"]:
            parsed.append((chrom, start, end, score))
    return sorted(parsed, key=lambda value: value[3], reverse=True)[:8]


def cache_features(root, rows, stats, path):
    """Write a memory-mapped [N,9,408] array without reading expression labels."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=(len(rows), 9, 408))
    handles = {}
    try:
        for index, row in enumerate(rows):
            output = np.zeros((9, 408), dtype=np.float32)
            distal = neighbors(row)
            for channel, mark in enumerate(MARKS):
                key = (row["eid"], mark)
                if key not in handles:
                    handles[key] = pyBigWig.open(str(Path(root)/"hist"/f"{key[0]}-{mark}.bw"))
                bw = handles[key]
                q = stats[f"{row['eid']}:{mark}"]
                if not np.isfinite([q["q1"], q["q99"]]).all() or q["q99"] <= q["q1"]:
                    raise ValueError("Invalid training signal statistics")
                def normalized(chrom, start, end):
                    values, _ = read_signal(bw, chrom, start, end)
                    return (np.clip(values, q["q1"], q["q99"])-q["q1"])/(q["q99"]-q["q1"]+1e-6)
                values = normalized(row["chrom"], row["tss"]-20000, row["tss"]+20000)
                if row["strand"] == "-":
                    values = values[::-1]
                output[channel, :400] = values.reshape(400, 100).mean(axis=1)
                for j, (chrom, start, end, score) in enumerate(distal):
                    center = (start+end)//2
                    values = normalized(chrom, center-500, center+500)
                    if row["strand"] == "-":
                        values = values[::-1].copy()
                    output[channel, 400+j] = values.mean()
                    output[7, 400+j] = np.clip(score/3.0, 0, 1)
                    output[8, 400+j] = 1/(1+abs(center-row["tss"])/100000)
            if not np.isfinite(output).all():
                raise ValueError("Nonfinite model input")
            result[index] = output
            if (index+1) % 1000 == 0:
                print(f"features {index+1}/{len(rows)}", flush=True)
        result.flush()
    except BaseException:
        del result
        path.unlink(missing_ok=True)
        raise
    finally:
        for handle in handles.values():
            handle.close()
    return result
