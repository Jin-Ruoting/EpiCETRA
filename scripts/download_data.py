#!/usr/bin/env python3
"""Resolve ENCODE accessions and download pinned reference data or histone tracks."""
import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

EIDS = ("E003", "E004", "E005", "E006", "E007", "E016", "E066", "E114", "E116", "E118")
MARKS = ("H3K4me3", "H3K27ac", "H3K4me1", "H3K36me3", "H3K27me3", "H3K9me3", "H3K9ac")
ENCODE = "https://www.encodeproject.org"
CHROMOFORMER_REVISION = "309bf79b4d11e8d27380f914489e701485720951"
REFERENCES = {
    "57epigenomes.RPKM.pc.gz": "https://egg2.wustl.edu/roadmap/data/byDataType/rna/expression/57epigenomes.RPKM.pc.gz",
    "hg38.chrom.sizes": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes",
    "hg19ToHg38.over.chain.gz": "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz",
    "gencode.v49.primary_assembly.annotation.gtf.gz": "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_49/gencode.v49.primary_assembly.annotation.gtf.gz",
    "chromoformer.train.hg19.csv": f"https://api.github.com/repos/dohlee/chromoformer/contents/preprocessing/train.csv?ref={CHROMOFORMER_REVISION}",
}
# Explicitly permitted proxy: a related ESC-derived lineage; never labelled native E004.
SUBSTITUTIONS = {
    ("E004", "H3K9me3"): {
        "experiment": "ENCSR887ZPC",
        "reason": "HUES64-derived mesoderm proxy for H1-derived mesendoderm; different lineage/cell origin",
    },
}
FILE_FIELDS = ("accession", "href", "md5sum", "file_size", "assembly", "file_format",
               "output_type", "status", "target.label", "assay_title", "dataset",
               "biosample_ontology.term_name", "biosample_summary", "preferred_default",
               "biological_replicates", "date_created")


def json_request(url, cache=None):
    cached = Path(cache)/(hashlib.sha256(url.encode()).hexdigest()+".json") if cache else None
    if cached and cached.exists():
        return json.loads(cached.read_text())
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "EpiCETRA/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                result = json.load(response)
            if cached:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_text(json.dumps(result))
            return result
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def search(params, cache):
    pairs = [("format", "json"), ("limit", "all")]
    for key, value in params.items():
        pairs.extend((key, item) for item in value) if isinstance(value, (list, tuple)) else pairs.append((key, value))
    return json_request(ENCODE+"/search/?"+urllib.parse.urlencode(pairs), cache).get("@graph", [])


def acceptable(record):
    return (record.get("assembly") == "GRCh38" and record.get("status") == "released"
            and record.get("file_format") == "bigWig" and record.get("output_type") == "signal p-value")


def choose(records):
    candidates = [r for r in records if acceptable(r)]
    return max(candidates, key=lambda r: (bool(r.get("preferred_default")),
               len(r.get("biological_replicates", [])), r.get("date_created", ""), r["accession"])) if candidates else None


def resolve_manifest(path, cache, allow_substitutions=True, eids=EIDS):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    records, missing = [], []
    for eid in eids:
        references = search({"type": "ReferenceEpigenome", "aliases": f"roadmap-epigenomics:{eid}"}, cache)
        if len(references) != 1:
            raise ValueError(f"Expected one ENCODE reference epigenome for {eid}, got {len(references)}")
        reference = references[0]
        datasets = [d["@id"] if isinstance(d, dict) else d for d in reference["related_datasets"]]
        files = search({"type": "File", "dataset": datasets, "assembly": "GRCh38", "file_format": "bigWig",
                        "status": "released", "output_type": "signal p-value", "assay_title": "Histone ChIP-seq",
                        "field": FILE_FIELDS}, cache)
        for mark in MARKS:
            selected = choose([f for f in files if f.get("target", {}).get("label") == mark])
            substitute = False
            rule = SUBSTITUTIONS.get((eid, mark))
            experiment = None
            if selected is None and rule and allow_substitutions:
                experiment = json_request(f"{ENCODE}/experiments/{rule['experiment']}/?format=json", cache)
                if experiment.get("target", {}).get("label") != mark or experiment.get("assay_title") != "Histone ChIP-seq" or experiment.get("status") != "released":
                    raise ValueError("Substitution experiment does not satisfy the declared assay/mark/status criteria")
                selected = choose([f for f in experiment.get("files", []) if isinstance(f, dict)])
                substitute = selected is not None
            if selected is None:
                missing.append(f"{eid}:{mark}")
                continue
            accession = selected["accession"]
            record = {
                "eid": eid, "mark": mark, "accession": accession,
                "url": f"{ENCODE}/files/{accession}/@@download/{accession}.bigWig",
                "md5": selected["md5sum"], "size": int(selected["file_size"]),
                "assembly": selected["assembly"], "output_type": selected["output_type"],
                "biosample": (experiment.get("biosample_summary") if substitute else selected.get("biosample_summary"))
                             or selected.get("biosample_ontology", {}).get("term_name", ""),
                "experiment": rule["experiment"] if substitute else selected["dataset"].strip("/").split("/")[-1],
                "reference_epigenome": reference["accession"], "substitution": substitute,
                "substitution_reason": rule["reason"] if substitute else "",
            }
            records.append(record)
            print(f"{eid} {mark} {accession}"+(" [proxy]" if substitute else ""), flush=True)
    if missing:
        raise ValueError("No qualifying track; manifest was not written: "+", ".join(missing))
    payload = {"schema_version": 1, "assembly": "GRCh38", "marks": list(MARKS), "eids": list(eids), "tracks": records}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2)+"\n")
    return payload


def digest(path, algorithm="sha256"):
    value = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def download(url, path, md5=None, size=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = path.with_name(path.name+".sha256")
    if path.exists():
        good = digest(path, "md5") == md5 if md5 else receipt.exists() and digest(path) == receipt.read_text().strip()
        if not good or (size is not None and path.stat().st_size != size):
            raise ValueError(f"Existing file failed checksum/size validation: {path}")
        print(f"verified {path}", flush=True)
        return
    partial = path.with_name(path.name+".part")
    for attempt in range(3):
        try:
            headers = {"User-Agent": "EpiCETRA/1.0"}
            if urllib.parse.urlparse(url).hostname == "api.github.com":
                headers["Accept"] = "application/vnd.github.raw+json"
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
                if "text/html" in response.headers.get("Content-Type", "").lower():
                    raise ValueError(f"Received HTML instead of data: {url}")
                for block in iter(lambda: response.read(1024*1024), b""):
                    output.write(block)
            if (size is not None and partial.stat().st_size != size) or (md5 and digest(partial, "md5") != md5):
                raise ValueError(f"Downloaded file failed checksum/size validation: {url}")
            checksum = digest(partial)
            os.replace(partial, path)
            receipt.write_text(checksum+"\n")
            print(f"downloaded {path}", flush=True)
            return
        except (OSError, ValueError):
            partial.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def validate_manifest(manifest):
    expected = {(eid, mark) for eid in EIDS for mark in MARKS}
    tracks = manifest["tracks"]
    identities = [(r["eid"], r["mark"]) for r in tracks]
    if len(set(identities)) != len(identities) or set(identities) != expected:
        raise ValueError("Manifest must contain exactly 70 unique EID/mark tracks")
    for row in tracks:
        if row["assembly"] != "GRCh38" or row["output_type"] != "signal p-value":
            raise ValueError("Track assembly or signal type is incompatible")
        accession = row["accession"]
        if not accession.startswith("ENCFF") or not accession.isalnum() or row["url"] != f"{ENCODE}/files/{accession}/@@download/{accession}.bigWig":
            raise ValueError("Invalid ENCODE accession or URL")
        if len(row["md5"]) != 32 or any(c not in "0123456789abcdef" for c in row["md5"]) or int(row["size"]) <= 0:
            raise ValueError("Track checksum/size metadata is missing")
        if row.get("substitution") and not row.get("substitution_reason"):
            raise ValueError("Substitute tracks require an explicit reason")
    return tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    resolve = sub.add_parser("resolve", help="Resolve and freeze accession/MD5 metadata; no bigWig downloads")
    resolve.add_argument("--manifest", type=Path, required=True)
    resolve.add_argument("--cache", type=Path)
    resolve.add_argument("--native-only", action="store_true", help="Disable explicitly listed similar-lineage proxies")
    fetch = sub.add_parser("download")
    fetch.add_argument("--data-root", type=Path, required=True)
    fetch.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[1]/"configs/histone_tracks.json")
    fetch.add_argument("--part", choices=("references", "histone", "all"), default="references")
    fetch.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "resolve":
        resolve_manifest(args.manifest, args.cache, not args.native_only)
        return
    jobs = []
    tracks = []
    if args.part in ("references", "all"):
        jobs += [(url, args.data_root/"downloads"/name, None, None) for name, url in REFERENCES.items()]
    if args.part in ("histone", "all"):
        manifest = json.loads(args.manifest.read_text())
        tracks = validate_manifest(manifest)
        jobs += [(r["url"], args.data_root/"hist"/f"{r['eid']}-{r['mark']}.bw", r["md5"], r["size"]) for r in tracks]
    for url, path, md5, size in jobs:
        if args.dry_run:
            print(json.dumps({"url": url, "path": str(path), "md5": md5, "size": size}))
        else:
            download(url, path, md5, size)
    if tracks and not args.dry_run:
        import pyBigWig
        for row in tracks:
            with pyBigWig.open(str(args.data_root/"hist"/f"{row['eid']}-{row['mark']}.bw")) as bw:
                if bw.chroms("chr1") != 248956422 or bw.chroms("chrX") != 156040895:
                    raise ValueError("Downloaded bigWig header is not GRCh38")
        target = args.data_root/"hist/manifest.json"
        target.write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    main()
