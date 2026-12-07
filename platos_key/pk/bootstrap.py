"""Entity-bootstrap intervals for item-level results: items of one entity are resampled together, at a fixed seed."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

BOOT = 2000


def _groups(ids: list[str], qid: dict[str, str]) -> list[np.ndarray]:
    by = defaultdict(list)
    for k, i in enumerate(ids):
        by[qid[i]].append(k)
    return [np.array(v) for v in by.values()]


def _resample(v: np.ndarray, g: list[np.ndarray], rng) -> float:
    return v[np.concatenate([g[k] for k in rng.integers(len(g), size=len(g))])].mean()


def did(x: dict[str, float], aligned: list[str], control: list[str], qid: dict[str, str]) -> tuple[float, ...]:
    """Mean of x over aligned items minus over control items, with a 95% entity-bootstrap interval: aligned and
    control entities are resampled apart, as the two sets share no entity."""
    va, vc = np.array([x[i] for i in aligned]), np.array([x[i] for i in control])
    ga, gc = _groups(aligned, qid), _groups(control, qid)
    rng = np.random.default_rng(0)
    vals = [_resample(va, ga, rng) - _resample(vc, gc, rng) for _ in range(BOOT)]
    return va.mean() - vc.mean(), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def paired(x: dict[str, float], ids: list[str], qid: dict[str, str]) -> tuple[float, ...]:
    """Mean of x over the items, with a 95% entity-bootstrap interval."""
    v, g = np.array([x[i] for i in ids]), _groups(ids, qid)
    rng = np.random.default_rng(0)
    vals = [_resample(v, g, rng) for _ in range(BOOT)]
    return v.mean(), np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def ci(est) -> str:
    """An estimate and its interval, in points."""
    return f"{100 * est[0]:+6.1f} [{100 * est[1]:+5.1f}, {100 * est[2]:+5.1f}]"
