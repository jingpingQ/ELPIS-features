from contextlib import contextmanager
from pathlib import Path
import os
import tempfile

import numpy as np


@contextmanager
def atomic_file(destination, *, mode="w+b"):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(mode=mode, dir=destination.parent, delete=False)
    pending = Path(handle.name)
    try:
        with handle:
            yield handle
        os.replace(pending, destination)
    finally:
        pending.unlink(missing_ok=True)


def save(destination, **arrays):
    arrays = {key: np.asarray(value) for key, value in arrays.items()}
    if any(value.dtype.hasobject for value in arrays.values()):
        raise ValueError("Archives require numeric or fixed-width string arrays")
    with atomic_file(destination) as handle:
        np.savez_compressed(handle, **arrays)


def batches(filename, assembly, size=2_097_152):
    import pyarrow as pa
    import pyarrow.parquet as pq

    columns = ("chrom_idx", "start", "end", "ref_gc")
    with pq.ParquetFile(filename, pre_buffer=False) as source:
        metadata = source.schema_arrow.metadata or {}
        accepted = {assembly.encode()}
        if assembly in ("hg19", "GRCh37", "GRCh37/hs37d5", "hg19/GRCh37"):
            accepted.update(x.encode() for x in ("hg19", "GRCh37", "GRCh37/hs37d5", "hg19/GRCh37"))
        coordinate_system = metadata.get(b"coordinate_system", b"").strip().lower()
        if metadata.get(b"assembly") not in accepted or coordinate_system not in (b"zero-based half-open", b"0-based half-open"):
            raise ValueError("Fragment and reference coordinates must match")
        if not set(columns).issubset(source.schema_arrow.names):
            raise ValueError("Missing fragment columns")
        if any(not pa.types.is_integer(source.schema_arrow.field(k).type) for k in columns[:3]):
            raise ValueError("Fragment coordinates must be integers")
        for batch in source.iter_batches(batch_size=size, columns=columns, use_threads=False):
            chrom, start, end, gc = (batch.column(i).to_numpy(zero_copy_only=False) for i in range(4))
            length = end.astype(np.float64) - start
            valid = ((chrom >= 0) & (chrom < 22) & (start >= 0) & (end <= np.iinfo(np.int32).max)
                     & (length >= 100) & (length <= 220) & np.isfinite(gc) & (gc >= 0) & (gc <= 1))
            yield tuple(np.ascontiguousarray(a[valid], dtype=np.int32) for a in (chrom, start, end))
