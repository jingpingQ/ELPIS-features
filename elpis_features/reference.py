from pathlib import Path
import gzip
import hashlib
import json
import tempfile

import numpy as np
import pandas as pd


def lookup(filename):
    frame = pd.read_csv(filename, sep="\t")
    words = np.arange(65536)
    expected = np.array(["".join("ACGT"[(w >> s) & 3] for s in range(14, -1, -2)) for w in words])
    if len(frame) != 65536 or not np.array_equal(frame.sequence.to_numpy(), expected):
        raise ValueError("Geometry rows must contain all eight-base words in ACGT order")
    width = frame[["mgw_m3", "mgw_m2", "mgw_m1", "mgw_p1"]].to_numpy()
    if not np.isfinite(width).all() or np.ptp(width) >= 4:
        raise ValueError("Invalid geometry widths")
    w = np.rint(width * 100).astype(np.int32)
    s = np.maximum(w[:, 0], w[:, 1]) < np.minimum(w[:, 2], w[:, 3])
    q = s & (w[:, 3] > w[:, 2])
    cp = ((words >> 2) & 15) == 6
    values = np.column_stack((np.ones(65536), s, q, w,
        (w[:, 2] + w[:, 3]).astype(np.int64)**2, np.minimum(w[:, 0], w[:, 1]),
        100 * frame.roll_cut, 100 * frame.roll_next, 100 * frame.helt_cut,
        200 * frame.prot_near, 100 * frame.delta_roll_cut.where(cp, 0),
        100 * frame.delta_roll_all.where(cp, 0), 100 * frame.delta_mgw_cut.where(cp, 0),
        100 * frame.delta_mgw_all.where(cp, 0)))
    if not np.isfinite(values).all() or np.max(abs(values - np.rint(values))) > 1e-5:
        raise ValueError("Geometry values must match fixed-point precision")
    return np.rint(values).astype(np.int32), np.ascontiguousarray(width, dtype=np.float64)


def fasta_records(filename):
    opener = gzip.open if str(filename).endswith(".gz") else open
    name, parts = None, []
    with opener(filename, "rt") as stream:
        for line in stream:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(parts)
                name, parts = line[1:].split()[0].removeprefix("chr"), []
            else:
                parts.append(line.strip().upper())
    if name is not None:
        yield name, "".join(parts)


def build(fasta, mask, geometry, output, assembly):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        pending = Path(directory) / "reference"
        pending.mkdir()
        write_reference(fasta, mask, geometry, pending, assembly)
        pending.rename(output)


def write_reference(fasta, mask, geometry, output, assembly):
    moments, widths = lookup(geometry)
    intervals = {str(i): [] for i in range(1, 23)}
    with open(mask) as stream:
        for line in stream:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            chrom, left, right, *_ = line.split()
            chrom = chrom.removeprefix("chr")
            if chrom in intervals:
                intervals[chrom].append((int(left), int(right)))
    translation = np.full(256, 4, dtype=np.uint8)
    translation[np.frombuffer(b"ACGT", dtype=np.uint8)] = np.arange(4)
    found = set()
    references = {}
    for chrom, sequence in fasta_records(fasta):
        if chrom not in intervals:
            continue
        if chrom in found:
            raise ValueError("Duplicate autosome")
        found.add(chrom)
        ref = translation[np.frombuffer(sequence.encode(), dtype=np.uint8)]
        merged = []
        for left, right in sorted(intervals[chrom]):
            if not 0 <= left < right <= len(ref):
                raise ValueError("Callable interval outside reference")
            if merged and left < merged[-1][1]:
                raise ValueError("Callable intervals must not overlap")
            merged.append((left, right))
        for left, right in merged:
            if right - left >= 50:
                ref[left + 25:right - 24] |= 8
        path = output / f"chr{chrom}.npy"
        np.save(path, ref, allow_pickle=False)
        stat = path.stat()
        references[path.name] = dict(sha256=hashlib.sha256(ref).hexdigest(),
                                     size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if len(found) != 22:
        raise ValueError("Reference requires all 22 autosomes")
    np.save(output / "lookup.npy", moments, allow_pickle=False)
    np.save(output / "widths.npy", widths, allow_pickle=False)
    metadata = dict(assembly=assembly, near_offsets=[0, -20, -10, 10, 20], length=["100-149", "150-220"],
                    lookup_sha=hashlib.sha256((output / "lookup.npy").read_bytes()).hexdigest(),
                    references=references)
    (output / "manifest.json").write_text(json.dumps(metadata))


def load(folder):
    folder = Path(folder)
    if (folder / "reference.npy").exists():
        ref = np.load(folder / "reference.npy", mmap_mode="r", allow_pickle=False)
        edges = np.asarray(json.loads((folder / "edges.json").read_text()))
        if edges.shape != (23,) or edges[0] != 0 or edges[-1] != len(ref) or np.any(np.diff(edges) <= 0):
            raise ValueError("Invalid reference boundaries")
        refs = [ref[a:b] for a, b in zip(edges[:-1], edges[1:])]
    else:
        refs = [np.load(folder / f"chr{i}.npy", mmap_mode="r", allow_pickle=False) for i in range(1, 23)]
    if any(r.ndim != 1 or r.dtype != np.uint8 for r in refs):
        raise ValueError("Invalid packed reference")
    return refs


def fingerprint(folder, refs, metadata):
    """Identify the chromosome sequence and callable bits used for extraction."""
    folder = Path(folder)
    saved = {} if (folder / "reference.npy").exists() else metadata.get("references", {})
    chromosomes = []
    for i, ref in enumerate(refs, 1):
        path = folder / f"chr{i}.npy"
        entry = saved.get(path.name)
        if entry:
            stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns) == (entry["size"], entry["mtime_ns"]):
                chromosomes.append(entry["sha256"])
                continue
        chromosomes.append(hashlib.sha256(ref).hexdigest())
    information = [metadata["assembly"], chromosomes]
    return hashlib.sha256(json.dumps(information).encode()).hexdigest()
