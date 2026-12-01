import json
from pathlib import Path

import numpy as np

from . import io, reference


def ratio_gc(ref, starts, ends):
    result = np.empty(len(starts), dtype=np.float64)
    blocks = starts // 1_000_000
    order = np.argsort(blocks, kind="stable")
    for indices in np.split(order, np.cumsum(np.unique(blocks, return_counts=True)[1])[:-1]):
        if not len(indices):
            continue
        low = starts[indices].min()
        base = ref[low:ends[indices].max()] & 7
        a, b = starts[indices]-low, ends[indices]-low
        informative = np.r_[0, np.cumsum(base < 4, dtype=np.int32)]
        gc = np.r_[0, np.cumsum((base == 1) | (base == 2), dtype=np.int32)]
        n = informative[b] - informative[a]
        result[indices] = np.divide(gc[b]-gc[a], n, where=n>0, out=np.full(len(n), np.nan))
    return result


def convert(source, output, folder, kind="bed", minimum_mapq=30):
    import pyarrow as pa
    import pyarrow.csv as csv
    import pyarrow.parquet as pq

    assembly = json.loads((Path(folder) / "manifest.json").read_text())["assembly"]
    refs = reference.load(folder)
    schema = pa.schema([("chrom_idx",pa.int32()), ("start",pa.int32()), ("end",pa.int32()), ("ref_gc",pa.float64())],
                       metadata={b"assembly":assembly.encode(), b"coordinate_system":b"zero-based half-open"})
    with io.atomic_file(output) as stream, pq.ParquetWriter(stream, schema) as writer:
        def write(chrom, starts, ends, quality):
            chrom = np.asarray(chrom).astype(str)
            starts, ends = np.asarray(starts,dtype=np.int64), np.asarray(ends,dtype=np.int64)
            valid = ((np.asarray(quality) >= minimum_mapq) & (starts >= 0) & (ends-starts >= 100) & (ends-starts <= 220))
            for c, ref in enumerate(refs):
                keep = valid & ((chrom == str(c+1)) | (chrom == f"chr{c+1}")) & (ends <= len(ref))
                if not keep.any():
                    continue
                a, b = starts[keep].astype(np.int32), ends[keep].astype(np.int32)
                writer.write_batch(pa.record_batch([np.full(len(a),c,dtype=np.int32),a,b,ratio_gc(ref,a,b)],schema=schema))
        if kind == "bed":
            names = ["chrom", "start", "end", "quality", "strand"]
            handle = pa.input_stream(str(source), compression="gzip" if str(source).endswith((".gz", ".bgz")) else None)
            with handle:
                reader = csv.open_csv(handle, read_options=csv.ReadOptions(column_names=names, use_threads=False),
                                      parse_options=csv.ParseOptions(delimiter="\t"),
                                      convert_options=csv.ConvertOptions(column_types={"chrom":pa.string(),"start":pa.int64(),"end":pa.int64(),"quality":pa.int32(),"strand":pa.string()}))
                for batch in reader:
                    write(*(batch.column(j).to_numpy(zero_copy_only=False) for j in range(4)))
        elif kind == "bam":
            import pysam

            records = []
            with pysam.AlignmentFile(str(source), "rb") as reads:
                for read in reads.fetch(until_eof=True):
                    if (read.is_unmapped or read.mate_is_unmapped or read.is_secondary or read.is_supplementary
                            or read.is_qcfail or read.is_duplicate or not read.is_paired or not read.is_proper_pair
                            or read.reference_id != read.next_reference_id or not read.is_read1
                            or read.mapping_quality < minimum_mapq or not 100 <= abs(read.template_length) <= 220):
                        continue
                    start = min(read.reference_start, read.next_reference_start)
                    records.append((reads.get_reference_name(read.reference_id),start,start+abs(read.template_length),read.mapping_quality))
                    if len(records) >= 100_000:
                        write(*zip(*records))
                        records.clear()
                if records:
                    write(*zip(*records))
        else:
            raise ValueError("Expected bed or bam input")
