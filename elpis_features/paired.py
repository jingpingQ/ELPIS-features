import numpy as np


def grouping():
    classes = [4 * (i // 4 in (1, 3)) + i % 4 for i in range(16)]
    pairs = [(i, j) for i in range(8) for j in range(i, 8)]
    mapping = np.zeros((256, 36), dtype=np.int64)
    for a in range(16):
        for b in range(16):
            mapping[a * 16 + b, pairs.index(tuple(sorted((classes[a], classes[b]))))] = 1
    names = [f"{('R','Y')[a//4]}|{'ACGT'[a%4]}:{('R','Y')[b//4]}|{'ACGT'[b%4]}" for a, b in pairs]
    return mapping, names


MAPPING, NAMES = grouping()


def calibrate(histogram, minimum=1000):
    h = np.asarray(histogram, dtype=np.uint64)
    if h.shape != (50, 256, 256) or minimum < 1:
        raise ValueError("Invalid calibration histogram")
    total = h.sum(-1)
    supported = total >= minimum
    cumulative = np.cumsum(h[..., ::-1], axis=-1)
    target = .1 * total
    passed = (cumulative >= target[..., None]).argmax(-1)
    threshold = 255 - passed
    above = np.take_along_axis(cumulative, np.maximum(passed - 1, 0)[..., None], -1)[..., 0]
    above = np.where(passed == 0, 0, above)
    ties = np.take_along_axis(h, threshold[..., None], -1)[..., 0]
    fraction = np.divide(target - above, ties, out=np.zeros_like(target), where=supported & (ties > 0))
    if np.any(fraction < -1e-12) or np.any(fraction > 1 + 1e-12):
        raise ValueError("Invalid boundary-bin fraction")
    return dict(threshold=threshold.astype(np.uint8), tie_fraction=np.clip(fraction, 0, 1), supported=supported)


def p90(histogram, calibration):
    h = np.asarray(histogram, dtype=np.uint64)
    if h.shape != (2, 50, 256, 256):
        raise ValueError("Invalid paired histogram")
    cut, tie, support = (calibration[k] for k in ("threshold", "tie_fraction", "supported"))
    if cut.shape != (50, 256) or tie.shape != cut.shape or support.shape != cut.shape:
        raise ValueError("Invalid threshold layout")
    if np.any((tie < 0) | (tie > 1)) or not np.isfinite(tie).all():
        raise ValueError("Invalid threshold ties")
    bins = np.arange(256)
    weights = ((bins > cut[..., None]) + (bins == cut[..., None]) * tie[..., None]) * support[..., None]
    raw = h.sum(-1)
    hits = np.einsum("hlgb,lgb->hg", h, weights, optimize=False) @ MAPPING
    eligible = np.einsum("lg,hlg->hg", support, raw, dtype=np.uint64).astype(np.float64) @ MAPPING
    total = raw.sum(1).astype(np.float64) @ MAPPING
    rates = np.divide(hits, eligible, out=np.full_like(hits, np.nan), where=(eligible > 0) & (eligible >= .9 * total))
    return rates.astype(np.float32).mean(0)


def harmonic(raw):
    raw = np.asarray(raw)
    if raw.shape != (2, 50, 256):
        raise ValueError("Invalid length counts")
    counts = (raw.astype(np.int64) @ MAPPING).sum(0).T
    lengths = np.arange(100, 150)
    t = (lengths - lengths.mean()) / 100
    angle = 2 * np.pi * (lengths - 100) / 10.4
    design = np.column_stack((np.ones(50), t, t*t, np.cos(angle), np.sin(angle)))
    density = (counts + .5) / (counts + .5).sum(-1, keepdims=True)
    amplitudes = np.full(36, np.nan)
    for i, row in enumerate(counts):
        valid = row >= 100
        if valid.sum() >= 45:
            beta = np.linalg.lstsq(design[valid], np.log(density[i, valid]), rcond=None)[0]
            amplitudes[i] = np.linalg.norm(beta[-2:])
    return amplitudes


def column_names():
    return [f"{kind}:{name}" for kind in ("p90", "harmonic") for name in NAMES]
