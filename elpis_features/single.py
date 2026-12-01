import numpy as np

SIDES = ("endpoint", "background")
LENGTHS = ("100-149", "150-220")
BASES = "ACGT"

def column_names():
    names = []
    for side in SIDES:
        names.extend((f'{side}:{length}:{a}|{b}:F{f}' for length in LENGTHS for a in BASES for b in BASES for f in range(1, 11)))
        names.extend((f'{side}:{length}:N|CG:F11' for length in LENGTHS))
    return names

def features(counts):
    cpg = counts[:, :, (np.arange(64) & 15) == 6, :].sum(axis=2)
    pooled = counts.reshape(2, 2, 16, 4, 17).sum(axis=3)
    (n, s, q, m3, m2, m1, p1, sq, narrow, rc, rn, ht, pt, *_) = np.moveaxis(pooled, -1, 0)
    denom = np.maximum(n, 1)
    mean = (m1 + p1) / (200 * denom)

    def logodds(a, b):
        return np.log(a + 0.5) - np.log(b - a + 0.5)
    values = np.stack((
        logodds(s, n),
        (m1 + p1 - m3 - m2) / (200 * denom),
        np.where(s > 0, logodds(q, s), np.nan),
        mean,
        narrow / (100 * denom),
        rc / (100 * denom),
        rn / (100 * denom),
        ht / (100 * denom),
        pt / (200 * denom),
        np.sqrt(np.maximum(0, sq / (40000 * denom) - mean ** 2)),
    ), axis=-1)
    values[n < 100] = np.nan
    cpg_n = cpg[..., 0]
    f11 = np.where(cpg_n >= 100, cpg[..., 13] / (100 * np.maximum(cpg_n, 1)), np.nan)
    return np.concatenate((values.transpose(1, 0, 2, 3).reshape(2, 320), f11.T), axis=1).astype(np.float32).ravel()
