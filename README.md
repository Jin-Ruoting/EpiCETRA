# EpiCETRA

**Epigenomic Context-Encoded Transcriptional Regulatory Architecture**

Official code repository for **EpiCETRA: A Local-Global Epigenomic Model for Gene Expression Prediction from Histone Profiles**.

## Overview

EpiCETRA is a local–global CNN–Transformer framework for predicting continuous gene expression (`log2(RPKM + 1)`) from multi-mark histone modification profiles. For each gene and epigenome, it combines seven histone ChIP-seq signals (`H3K4me3`, `H3K27ac`, `H3K4me1`, `H3K36me3`, `H3K27me3`, `H3K9me3`, `H3K9ac`) across a 40 kb TSS-centered window with up to eight chromatin-contact-linked distal regions (along with contact score and distance features). Local chromatin patterns are extracted via channel reweighting and dilated residual convolutions, modulated by epigenome identity through feature-wise linear modulation (FiLM), and integrated across proximal and distal positions using Transformer encoder layers.

Evaluated across ten human Roadmap/ENCODE epigenomes (`E003`, `E004`, `E005`, `E006`, `E007`, `E016`, `E066`, `E114`, `E116`, `E118`; 18,612 protein-coding genes), EpiCETRA supports both **held-out chromosome** and **cross-cell-type transfer** evaluation protocols.

## Repository Contents

```text
.
├── configs/
│   └── histone_tracks.json     # Pinned GRCh38 ENCODE manifest (70 histone tracks with MD5 & size)
├── scripts/
│   ├── download_data.py        # Download and verify reference files and ENCODE bigWig tracks
│   ├── prepare_data.py         # Build GRCh38 sample table from Roadmap RPKM, GENCODE v49, and 3DIV contacts
│   ├── train.py                # Train and evaluate EpiCETRA
│   └── predict.py              # Run inference from a saved checkpoint
├── src/epicetra/
│   ├── __init__.py             # Package metadata
│   ├── coordinates.py          # UCSC chain coordinate mapping
│   ├── data.py                 # Data splits, training-only signal normalization, and feature caching
│   ├── models.py               # Core EpiCETRA architecture
│   └── training.py             # Pearson–Huber loss, training loop, metrics, and checkpoint I/O
├── pyproject.toml              # Package configuration and dependencies
└── requirements.txt            # Editable install shortcut (-e .)
```

## Installation

Requires **Python ≥ 3.10** (`torch`, `numpy`, `pyBigWig`).

```bash
git clone https://github.com/Jin-Ruoting/EpiCETRA.git
cd EpiCETRA
pip install -e .
```

## Quick Start

```bash
python scripts/train.py --data-root data --output runs/epicetra
```

## Citation

If you use EpiCETRA in your research, please cite:

> Ruoting Jin, Xiaorui Kang, Ximei Luo, and Xuechao Lv. *EpiCETRA: A Local-Global Epigenomic Model for Gene Expression Prediction from Histone Profiles.*
