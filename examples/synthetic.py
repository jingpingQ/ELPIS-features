"""Run the extraction pipeline on generated inputs without a reference genome or R."""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np

from elpis_features.cli import main as elpis


def write_reference(root, rng):
    sequence_length = 100_000
    with (root / "reference.fa").open("w") as fasta, (root / "callable.bed").open("w") as mask:
        for chrom in range(1, 23):
            # The extractor expects 22 autosomes; the example fragments all use chr1.
            length = sequence_length if chrom == 1 else 300
            sequence = "".join(rng.choice(list("ACGT"), size=length))
            fasta.write(f">chr{chrom}\n")
            for start in range(0, length, 80):
                fasta.write(sequence[start:start + 80] + "\n")
            mask.write(f"chr{chrom}\t0\t{length}\n")
    return sequence_length


def write_geometry(path):
    fields = (
        "sequence", "mgw_m3", "mgw_m2", "mgw_m1", "mgw_p1", "roll_cut", "roll_next",
        "helt_cut", "prot_near", "delta_roll_cut", "delta_roll_all", "delta_mgw_cut", "delta_mgw_all",
    )
    digits = dict(zip("ACGT", range(4)))
    with path.open("w") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        for bases in product("ACGT", repeat=8):
            widths = [f"{width + digits[base] / 100:.2f}" for width, base in zip((3.4, 3.6, 4.6, 4.8), bases[2:6])]
            writer.writerow(("".join(bases), *widths, *(0,) * 8))


def write_fragments(path, sequence_length, rng):
    with path.open("w") as stream:
        for length in (*range(100, 150), 175):
            n = 10_000 if length < 150 else 40_000
            starts = rng.integers(30, sequence_length - length - 30, size=n)
            stream.writelines(f"chr1\t{start}\t{start + length}\t60\t+\n" for start in starts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("demo-output"))
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(716)
    sequence_length = write_reference(root, rng)
    write_geometry(root / "geometry.tsv")

    def run(command, *arguments):
        elpis([command, *map(str, arguments)])

    run("build")
    run("reference", "--fasta", root / "reference.fa", "--mask", root / "callable.bed",
        "--geometry", root / "geometry.tsv", "--assembly", "synthetic", "--out", root / "reference")
    for name in ("control", "input"):
        bed, parquet, counts = (root / f"{name}.{suffix}" for suffix in ("bed", "parquet", "npz"))
        write_fragments(bed, sequence_length, rng)
        run("fragments", "--kind", "bed", "--reference", root / "reference", "--input", bed, "--out", parquet)
        run("count", "--fragments", parquet, "--reference", root / "reference", "--out", counts)
    calibration = root / "p90.npz"
    run("calibrate-p90", "--controls", root / "control.npz", "--minimum", 1, "--out", calibration)
    output = root / "features.tsv"
    run("features", "--counts", root / "input.npz", "--calibration", calibration, "--out", output)
    with output.open() as stream:
        columns, row = csv.reader(stream, delimiter="\t")
    if len(columns) != 716 or len(set(columns)) != 716 or len(row) != 716:
        sys.exit("Expected one row of 716 uniquely named features")
    if not np.isfinite(np.asarray(row, dtype=np.float32)).all():
        sys.exit("Expected the synthetic inputs to cover all 716 features")
    print(f"Wrote one row of 716 finite features to {output}")


if __name__ == "__main__":
    main()
