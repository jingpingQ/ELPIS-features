import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import os
import tempfile

import numpy as np

from . import io, paired, reference, single


def build_kernels():
    folder = Path(__file__).resolve().parent
    for name in ("single", "pair"):
        with tempfile.TemporaryDirectory(dir=folder) as pending:
            compiled = Path(pending) / f"_{name}.so"
            subprocess.run(["c++", "-O3", "-std=c++17", "-shared", "-fPIC", str(folder / f"{name}.cc"),
                            "-o", str(compiled)], check=True)
            os.replace(compiled,folder / f"_{name}.so")


class Counter:
    def __init__(self, folder, pair_reference=None, widths=None):
        folder = Path(folder)
        self.metadata = json.loads((folder / "manifest.json").read_text())
        if self.metadata.get("near_offsets") != [0, -20, -10, 10, 20] or self.metadata.get("length") != ["100-149", "150-220"]:
            raise ValueError("Reference offset mismatch")
        if hashlib.sha256((folder / "lookup.npy").read_bytes()).hexdigest() != self.metadata.get("lookup_sha"):
            raise ValueError("Reference lookup mismatch")
        self.lookup = np.load(folder / "lookup.npy", allow_pickle=False)
        if self.lookup.shape != (65536, 17) or self.lookup.dtype != np.int32:
            raise ValueError("Invalid fixed-point geometry lookup")
        self.lookup = np.ascontiguousarray(self.lookup)
        self.widths = np.ascontiguousarray(np.load(widths or folder / "widths.npy", allow_pickle=False), dtype=np.float64)
        if self.widths.shape != (65536, 4) or not np.isfinite(self.widths).all() or np.ptp(self.widths) >= 4:
            raise ValueError("Invalid paired geometry lookup")
        if not np.array_equal(np.rint(self.widths*100).astype(np.int32),self.lookup[:,3:7]):
            raise ValueError("Single-end and paired-end geometry differ")
        self.refs = reference.load(folder)
        primary_digest = reference.fingerprint(folder, self.refs, self.metadata)
        pair_digest = primary_digest
        self.pair_refs = self.refs
        if pair_reference:
            pair_folder = Path(pair_reference)
            pair_metadata = json.loads((pair_folder / "manifest.json").read_text())
            self.pair_refs = reference.load(pair_folder)
            if (pair_metadata["assembly"] != self.metadata["assembly"]
                    or [len(r) for r in self.refs] != [len(r) for r in self.pair_refs]):
                raise ValueError("Reference assemblies differ")
            pair_digest = reference.fingerprint(pair_folder, self.pair_refs, pair_metadata)
        native = Path(__file__).resolve().parent
        digest = hashlib.sha256(self.lookup.astype("<i4").tobytes() + self.widths.astype("<f8").tobytes())
        for value in (primary_digest, pair_digest):
            digest.update(value.encode())
        for name in ("single.cc", "pair.cc", "single.py", "paired.py"):
            digest.update(hashlib.sha256((native / name).read_bytes()).digest())
        self.geometry_digest = digest.hexdigest()
        self.libs = [ctypes.CDLL(str(native / f"_{n}.so")) for n in ("single", "pair")]
        p, i = ctypes.c_void_p, ctypes.c_int
        self.single = self.libs[0].mgw644_count
        self.single.argtypes = [p, i, p, p, i, p, p]
        self.single.restype = None
        self.pair = self.libs[1].pair_count
        self.pair.argtypes = [p, i, p, p, i, i, p, p, p]
        self.pair.restype = None

    def count(self, filename, batch_size=2_097_152):
        moments = np.zeros((2, 2, 64, 17), dtype=np.int64)
        raw = np.zeros((2, 50, 256), dtype=np.uint64)
        hist = np.zeros((2, 50, 256, 256), dtype=np.uint64)
        for chrom, start, end in io.batches(filename, self.metadata["assembly"], batch_size):
            for c in np.unique(chrom):
                take = chrom == c
                a, b = np.ascontiguousarray(start[take]), np.ascontiguousarray(end[take])
                ref, pair_ref = self.refs[c], self.pair_refs[c]
                self.single(ref.ctypes.data, len(ref), a.ctypes.data, b.ctypes.data, len(a), self.lookup.ctypes.data, moments.ctypes.data)
                self.pair(pair_ref.ctypes.data, len(pair_ref), a.ctypes.data, b.ctypes.data, len(a), int(c), self.widths.ctypes.data, raw.ctypes.data, hist.ctypes.data)
        totals = moments[..., 0].sum(2)
        if not np.array_equal(totals[:, 1], 4 * totals[:, 0]) or not np.array_equal(hist.sum(-1), raw):
            raise RuntimeError("Counts do not reconcile")
        return dict(moments=moments, raw=raw, histogram=hist,
                    geometry_digest=np.array(self.geometry_digest), count_schema=np.array(1))


def features(counts, calibration):
    return np.r_[single.features(counts["moments"]), paired.p90(counts["histogram"], calibration),
                 paired.harmonic(counts["raw"])].astype(np.float32)


def column_names():
    return single.column_names() + paired.column_names()


def count_geometry(archive):
    geometry = str(archive["geometry_digest"].item())
    if archive["count_schema"].item() != 1 or len(geometry) != 64:
        raise ValueError("Invalid count archive provenance")
    return geometry


def calibrate(controls, minimum=1000):
    """Pool user-provided control counts by length and endpoint class."""
    paths = [Path(filename).resolve() for filename in controls]
    if not paths or len(set(paths)) != len(paths):
        raise ValueError("Provide at least one control count archive and list each once")

    combined = np.zeros((50, 256, 256), dtype=np.uint64)
    geometry = None
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            current = count_geometry(archive)
            if geometry is not None and current != geometry:
                raise ValueError("Control count archives use different geometry")
            geometry = current
            histogram = archive["histogram"]
            if histogram.shape != (2, 50, 256, 256) or histogram.dtype.kind != "u":
                raise ValueError(f"Invalid count histogram in {path}")
            combined += histogram.sum(axis=0, dtype=np.uint64)

    calibration = paired.calibrate(combined, minimum)
    if not calibration["supported"].any():
        raise ValueError("No P90 stratum has enough control fragments")
    return {**calibration, "geometry_digest": np.array(geometry)}


def features_for_archive(filename, calibration):
    with np.load(filename, allow_pickle=False) as archive:
        if count_geometry(archive) != str(calibration["geometry_digest"].item()):
            raise ValueError(f"Count geometry differs from P90 calibration for {filename}")
        return features(archive, calibration)
