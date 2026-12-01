#!/usr/bin/env python3
"""Join Roadmap RPKM, GENCODE v49 TSSs and lifted Chromoformer/3DIV contacts."""
import argparse
import csv
import gzip
import json
import math
import re
from pathlib import Path

from epicetra.coordinates import ChainLiftOver

EIDS = ("E003", "E004", "E005", "E006", "E007", "E016", "E066", "E114", "E116", "E118")
CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}


def gene_id(value):
    return str(value).strip().split(".")[0]


def load_expression(path):
    result = {}
    with gzip.open(path, "rt") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {"gene_id", *EIDS}.issubset(reader.fieldnames or []):
            raise ValueError("Roadmap expression table lacks the required ten EIDs")
        for row in reader:
            gene = gene_id(row["gene_id"])
            if gene in result:
                raise ValueError(f"Duplicate expression gene: {gene}")
            result[gene] = {eid: row[eid].strip() for eid in EIDS}
    return result


def load_promoters(path, sizes):
    promoters = {}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "gene" or fields[0] not in CHROMS:
                continue
            attributes = dict(re.findall(r'(\w+) "([^"]*)"', fields[8]))
            if attributes.get("gene_type") != "protein_coding":
                continue
            raw_id = attributes["gene_id"]
            if "_PAR_Y" in raw_id:
                continue  # Keep the X annotation for duplicated pseudoautosomal genes.
            gene = gene_id(raw_id)
            if gene in promoters:
                raise ValueError(f"Duplicate GENCODE gene: {gene}")
            chrom, strand = fields[0], fields[6]
            tss = int(fields[3])-1 if strand == "+" else int(fields[4])-1
            if strand not in ("+", "-") or not 0 <= tss < sizes[chrom]:
                raise ValueError(f"Invalid TSS: {gene}")
            promoters[gene] = {"chrom": chrom, "tss": tss, "strand": strand}
    return promoters


def load_contacts(path, lifter, promoters, sizes):
    contacts, seen, cache = {}, set(), {}
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"gene_id", "eid", "neighbors", "scores"}.issubset(reader.fieldnames or []):
            raise ValueError("Contact table lacks gene_id/eid/neighbors/scores")
        for row in reader:
            key = (gene_id(row["gene_id"]), row["eid"])
            if key[0] not in promoters or key[1] not in EIDS:
                continue
            if key in seen:
                raise ValueError(f"Duplicate gene/EID contact row: {key}")
            seen.add(key)
            regions = row["neighbors"].split(";") if row["neighbors"] else []
            scores = row["scores"].split(";") if row["scores"] else []
            if len(regions) != len(scores):
                raise ValueError(f"Distal score count mismatch: {key}")
            mapped = []
            for text, raw_score in zip(regions, scores):
                chrom, span = text.split(":")
                start, end = map(int, span.split("-"))
                score = float(raw_score)
                if start < 0 or end <= start or not math.isfinite(score):
                    raise ValueError(f"Invalid distal candidate: {key}")
                region = (chrom, start, end)
                if region not in cache:
                    cache[region] = lifter.liftover_interval(*region, min_match=0.8)
                target = cache[region]
                if (target and target["chrom"] == promoters[key[0]]["chrom"]
                        and 0 <= target["start"] < target["end"] <= sizes[target["chrom"]]):
                    mapped.append((score, target["chrom"], target["start"], target["end"]))
            mapped.sort(key=lambda item: item[0], reverse=True)
            contacts[key] = (";".join(f"{c}:{s}-{e}" for score, c, s, e in mapped[:8]),
                             ";".join(str(score) for score, c, s, e in mapped[:8]))
    return contacts


def prepare(root):
    root = Path(root)
    raw = root/"downloads"
    with (raw/"hg38.chrom.sizes").open() as handle:
        sizes = {chrom: int(size) for chrom, size in (line.split() for line in handle if line.strip())}
    if sizes.get("chr1") != 248956422 or sizes.get("chrX") != 156040895:
        raise ValueError("Chromosome sizes are not GRCh38")
    expression = load_expression(raw/"57epigenomes.RPKM.pc.gz")
    promoters = load_promoters(raw/"gencode.v49.primary_assembly.annotation.gtf.gz", sizes)
    genes = sorted(set(expression) & set(promoters))
    if not genes:
        raise ValueError("Expression and promoter annotations do not overlap")
    promoters = {gene: promoters[gene] for gene in genes}
    lifter = ChainLiftOver(raw/"hg19ToHg38.over.chain.gz")
    contacts = load_contacts(raw/"chromoformer.train.hg19.csv", lifter, promoters, sizes)
    output = root/"prepared"
    output.mkdir(parents=True, exist_ok=False)
    with (output/"samples.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("gene_id", "eid", "chrom", "tss", "strand", "neighbors", "scores", "rpkm"))
        writer.writeheader()
        for gene in genes:
            for eid in EIDS:
                neighbors, scores = contacts.get((gene, eid), ("", ""))
                writer.writerow({"gene_id": gene, "eid": eid, **promoters[gene],
                                 "neighbors": neighbors, "scores": scores, "rpkm": expression[gene][eid]})
    print(json.dumps({"genes": len(genes), "samples": len(genes)*len(EIDS),
                      "contact_rows": len(contacts), "sample_file": str(output/"samples.csv")}))
    return output/"samples.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    prepare(parser.parse_args().data_root)
