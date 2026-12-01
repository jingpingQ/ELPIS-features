import argparse
import csv
from pathlib import Path
import subprocess

import numpy as np

from . import extract, fragments, io, reference


def parser():
    root = argparse.ArgumentParser(prog="elpis-features", description="Extract the 716 ELPIS fragment features")
    commands = root.add_subparsers(dest="command", required=True)

    commands.add_parser("build", help="Compile the C++ counting kernels")
    geometry = commands.add_parser("geometry", help="Generate the DNAshapeR lookup table")
    geometry.add_argument("--out", required=True)

    ref = commands.add_parser("reference", help="Prepare a reference from FASTA, callable BED and geometry")
    for option in ("fasta", "mask", "geometry", "out", "assembly"):
        ref.add_argument(f"--{option}", required=True)

    convert = commands.add_parser("fragments", help="Convert paired-end BAM or fragment BED to Parquet")
    for option in ("input", "out", "reference"):
        convert.add_argument(f"--{option}", required=True)
    convert.add_argument("--kind", choices=("bed", "bam"), required=True)
    convert.add_argument("--minimum-mapq", type=int, default=30)

    count = commands.add_parser("count", help="Count endpoint and paired-end features in fragment Parquet")
    for option in ("fragments", "reference", "out"):
        count.add_argument(f"--{option}", required=True)
    count.add_argument("--pair-reference")
    count.add_argument("--widths")
    count.add_argument("--batch-size", type=int, default=2_097_152)

    calibrate = commands.add_parser("calibrate-p90", help="Compute P90 reference from control count archives")
    calibrate.add_argument("--controls", nargs="+", required=True)
    calibrate.add_argument("--minimum", type=int, default=1000, help="Minimum control fragments per stratum")
    calibrate.add_argument("--out", required=True)

    features = commands.add_parser("features", help="Write the 716 features for each count archive to TSV")
    features.add_argument("--counts", nargs="+", required=True)
    features.add_argument("--calibration", required=True)
    features.add_argument("--out", required=True)
    return root


def main(argv=None):
    command_parser = parser()
    args = command_parser.parse_args(argv)
    if args.command == "build":
        extract.build_kernels()
    elif args.command == "geometry":
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["Rscript", str(Path(__file__).with_name("geometry.R")), str(output)], check=True)
    elif args.command == "reference":
        reference.build(args.fasta, args.mask, args.geometry, args.out, args.assembly)
    elif args.command == "fragments":
        if args.minimum_mapq < 0:
            command_parser.error("--minimum-mapq must be nonnegative")
        fragments.convert(args.input, args.out, args.reference, args.kind, args.minimum_mapq)
    elif args.command == "count":
        if args.batch_size < 1:
            command_parser.error("--batch-size must be positive")
        counter = extract.Counter(args.reference, args.pair_reference, args.widths)
        io.save(args.out, **counter.count(args.fragments, args.batch_size))
    elif args.command == "calibrate-p90":
        if args.minimum < 1:
            command_parser.error("--minimum must be positive")
        io.save(args.out, **extract.calibrate(args.controls, args.minimum))
    elif args.command == "features":
        with np.load(args.calibration, allow_pickle=False) as calibration, io.atomic_file(args.out, mode="w") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(extract.column_names())
            for path in args.counts:
                writer.writerow(extract.features_for_archive(path, calibration))
