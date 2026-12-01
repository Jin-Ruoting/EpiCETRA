"""UCSC chain coordinate mapping used by the EpiCETRA preprocessing pipeline."""
import bisect
import gzip
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class ChainBlock:
    src_start: int
    src_end: int
    dst_chrom: str
    dst_start: int
    dst_end: int
    dst_strand: str


class ChainLiftOver:
    """Minimal UCSC chain liftover for source target-side hg19 -> query-side hg38 intervals."""

    def __init__(self, chain_path):
        self.blocks = defaultdict(list)
        self.ends = {}
        self._load(chain_path)
        for chrom, items in self.blocks.items():
            items.sort(key=lambda block: (block.src_start, block.src_end))
            self.ends[chrom] = [block.src_end for block in items]

    def _open(self, chain_path):
        path = str(chain_path)
        if path.endswith(".gz"):
            return gzip.open(path, "rt")
        return open(path, "r")

    def _load(self, chain_path):
        with self._open(chain_path) as handle:
            header = None
            src_pos = None
            dst_pos = None
            for raw in handle:
                line = raw.strip()
                if not line:
                    header = None
                    src_pos = None
                    dst_pos = None
                    continue
                parts = line.split()
                if parts[0] == "chain":
                    if len(parts) < 13:
                        raise ValueError("Malformed chain header: %s" % line)
                    header = {
                        "src_chrom": parts[2],
                        "src_size": int(parts[3]),
                        "src_strand": parts[4],
                        "src_start": int(parts[5]),
                        "src_end": int(parts[6]),
                        "dst_chrom": parts[7],
                        "dst_size": int(parts[8]),
                        "dst_strand": parts[9],
                        "dst_start": int(parts[10]),
                        "dst_end": int(parts[11]),
                    }
                    if header["src_strand"] != "+":
                        raise ValueError("Unsupported non-plus source strand in chain: %s" % line)
                    src_pos = header["src_start"]
                    dst_pos = header["dst_start"]
                    continue
                if header is None:
                    continue
                size = int(parts[0])
                src_start = int(src_pos)
                src_end = src_start + size
                if header["dst_strand"] == "+":
                    dst_start = int(dst_pos)
                    dst_end = dst_start + size
                else:
                    dst_start = header["dst_size"] - (int(dst_pos) + size)
                    dst_end = header["dst_size"] - int(dst_pos)
                self.blocks[header["src_chrom"]].append(
                    ChainBlock(
                        src_start=src_start,
                        src_end=src_end,
                        dst_chrom=header["dst_chrom"],
                        dst_start=dst_start,
                        dst_end=dst_end,
                        dst_strand=header["dst_strand"],
                    )
                )
                if len(parts) == 3:
                    src_pos = src_end + int(parts[1])
                    dst_pos = int(dst_pos) + size + int(parts[2])
                else:
                    header = None
                    src_pos = None
                    dst_pos = None

    def liftover_interval(self, chrom, start, end, min_match=0.95):
        chrom = str(chrom)
        start = int(start)
        end = int(end)
        if end <= start or chrom not in self.blocks:
            return None
        blocks = self.blocks[chrom]
        ends = self.ends[chrom]
        idx = bisect.bisect_right(ends, start)
        original_bp = end - start
        mapped_bp = 0
        segments = []
        while idx < len(blocks):
            block = blocks[idx]
            if block.src_start >= end:
                break
            overlap_start = max(start, block.src_start)
            overlap_end = min(end, block.src_end)
            if overlap_end > overlap_start:
                offset_start = overlap_start - block.src_start
                offset_end = overlap_end - block.src_start
                if block.dst_strand == "+":
                    dst_start = block.dst_start + offset_start
                    dst_end = block.dst_start + offset_end
                else:
                    dst_start = block.dst_end - offset_end
                    dst_end = block.dst_end - offset_start
                mapped_bp += overlap_end - overlap_start
                segments.append((block.dst_chrom, int(dst_start), int(dst_end), block.dst_strand))
            idx += 1
        if not segments:
            return None
        coverage = mapped_bp / float(original_bp)
        if coverage < float(min_match):
            return None
        dst_chroms = {seg[0] for seg in segments}
        dst_strands = {seg[3] for seg in segments}
        if len(dst_chroms) != 1 or len(dst_strands) != 1:
            return None
        dst_start = min(seg[1] for seg in segments)
        dst_end = max(seg[2] for seg in segments)
        if dst_end <= dst_start:
            return None
        return {
            "chrom": segments[0][0],
            "start": int(dst_start),
            "end": int(dst_end),
            "strand": segments[0][3],
            "coverage": float(coverage),
            "mapped_bp": int(mapped_bp),
            "segments": len(segments),
        }
