# ELPIS-features

Extract 716 cfDNA fragment features per input. The output contains 322 endpoint DNA shape features, 322 local background features, 36 paired-end P90 features, and 36 fragment-length harmonic features.

## Install

Use Python 3.10 or later and a C++17 compiler available as `c++`. To read BAM directly, install `.[bam]` in place of `.`. Preparing the DNA shape lookup table requires R and the Bioconductor package [DNAshapeR](https://bioconductor.org/packages/DNAshapeR/).

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

## Run the synthetic example

The example generates its own FASTA, callable intervals, artificial geometry table and two fragment inputs. It exercises BED conversion, compiled counting, P90 calibration and feature export without downloading data or using R. It checks that the output contains one row of 716 finite features. The artificial geometry is for exercising the code.

```sh
python examples/synthetic.py --out demo-output
```

## Extract features from sequencing data

### 1. Compile and prepare the reference

Use a FASTA containing autosomes 1–22 and a callable BED with non-overlapping zero-based, half-open intervals in the same assembly. `--out` for the reference must be a new directory.

```sh
elpis-features build
elpis-features geometry --out geometry.tsv
elpis-features reference --fasta genome.fa --mask callable.bed \
  --geometry geometry.tsv --assembly hg19 --out reference
```

### 2. Convert and count fragments

Fragment BED has five tab-separated columns without a header (`chrom`, `start`, `end`, `MAPQ`, `strand`), using zero-based half-open coordinates. For paired-end BAM, use `--kind bam`. Conversion keeps autosomal fragments 100–220 bp and defaults to MAPQ ≥30. A prebuilt fragment Parquet may be used directly. It needs integer `chrom_idx` (0–21), `start`, `end`, a `ref_gc` fraction, and `assembly` and `coordinate_system` schema metadata.

```sh
elpis-features fragments --kind bed --input fragments.bed \
  --reference reference --out fragments.parquet
elpis-features count --fragments fragments.parquet --reference reference --out counts.npz
```

### 3. Calibrate P90 and export

Run the same conversion and counting steps on your healthy control inputs to obtain their count archives. Supply those archives to `calibrate-p90`. It pools fragment histograms by length and endpoint dinucleotide pair, estimates the upper 10% boundary, and computes a tie fraction for the boundary bin. The default minimum is 1,000 control fragments per stratum. The calibration written locally contains the boundary bins, tie fractions, support mask and geometry fingerprint.

```sh
elpis-features calibrate-p90 --controls control-a.npz control-b.npz --out p90.npz
elpis-features features --counts counts.npz --calibration p90.npz --out features.tsv
```

The TSV has exactly 716 named columns and one numeric row per count archive, in the order passed to `--counts`. Unsupported features are written as `nan`. Generate the control and input count archives with the same reference and extraction settings.
