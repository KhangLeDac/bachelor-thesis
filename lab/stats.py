"""Statistics over devices: sem, sign test, paired linear contrasts, grid optimum with bootstrap, memory length.

All comparisons are paired: two cells are compared on the devices (seeds) present in both, with the same input
sequence, so the device-to-device spread cancels in the differences. A cell is ``{seed: Record}`` (see
lab.results.group); ``cells`` maps a cell key, e.g. (S, name, frac), to its cell.
"""

from __future__ import annotations

from math import comb
from typing import Mapping, Sequence

import numpy as np
import numpy.typing as npt

Cells = Mapping[tuple, Mapping[int, object]]


def sem(x: np.ndarray, axis: int = 0) -> np.ndarray | float:
    """Standard error of the mean std(ddof=1) / sqrt(n) along ``axis`` (n = x.shape[axis]); NaN if n < 2
    (a float for 1-D input, else an array of the remaining shape)."""
    n = x.shape[axis]
    if n > 1:
        return x.std(axis=axis, ddof=1) / np.sqrt(n)
    if x.ndim == 1:
        return np.nan
    return np.full(x.shape[:axis] + x.shape[axis + 1:], np.nan)


def sign_test(n_pos: int, n_neg: int) -> float:
    """Two-sided sign test: P(a split at least as uneven as n_pos : n_neg) if up and down are equally likely.
    Devices with a difference of exactly 0 are left out. 10:0 -> 0.002, 9:1 -> 0.021, 8:2 -> 0.11; NaN for 0:0."""
    n, k = n_pos + n_neg, min(n_pos, n_neg)
    if n == 0:
        return np.nan
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def describe(v: npt.NDArray[np.float64]) -> dict:
    """Per-device values v (n,) -> n, mean, sem, n_pos (devices with v > 0), lo / hi (worst / best device) and
    p_sign (two-sided sign test of n_pos : n_neg)."""
    n_pos, n_neg = int((v > 0).sum()), int((v < 0).sum())
    return {"n": len(v), "mean": float(v.mean()), "sem": float(sem(v)), "n_pos": n_pos,
            "lo": float(v.min()), "hi": float(v.max()), "p_sign": sign_test(n_pos, n_neg)}


def _values(cell: Mapping[int, object], seeds: Sequence[int], field: str) -> np.ndarray:
    """field of every record of a cell, in the order of ``seeds`` -> array (n, ...)."""
    return np.array([getattr(cell[s], field) for s in seeds], dtype=float)


def combine(cells: Cells, terms: Sequence[tuple[float, tuple]],
            field: str = "total") -> tuple[np.ndarray | None, list[int]]:
    """Paired linear contrast sum_i c_i field[cell_i] over the devices that have every cell.

    terms: [(coefficient, cell key), ...]. Returns (values per device (n, ...), sorted seeds), or (None, []) if no
    device has every cell. The sum starts from 0 (0 + c_1 x_1 + c_2 x_2 + ...), so c = (1, -1) gives x_1 - x_2
    bit for bit.
    """
    cs = [cells.get(key, {}) for _, key in terms]
    seeds = sorted(set.intersection(*(set(c) for c in cs))) if cs else []
    if not seeds:
        return None, []
    vals = sum(c * _values(cell, seeds, field) for (c, _), cell in zip(terms, cs))
    return vals, seeds


def paired(cells: Cells, key: tuple, base: tuple, field: str = "total") -> dict | None:
    """Mean and sem over devices of C[f] (cell ``key``), C[p*] (cell ``base``) and Delta C = C[f] - C[p*], on the
    devices with both runs.

    Returns None if no device has both runs, else a dict with
        n, C, C_sem, C0, C0_sem, dC, dC_sem    mean and sem of C[f], C[p*], Delta C
        n_pos, dC_min, dC_max                  devices with Delta C > 0, worst / best device
        p_sign                                 two-sided sign test (probability of at least this one-sided a
                                               split if f had no effect)
        deg, deg0                              mean degree split of C[f], C[p*]
    """
    d, seeds = combine(cells, [(1, key), (-1, base)], field)
    if d is None:
        return None
    run, b = cells[key], cells[base]
    c_f, c_0 = _values(run, seeds, field), _values(b, seeds, field)
    n_pos, n_neg = int((d > 0).sum()), int((d < 0).sum())
    return dict(n=len(seeds), C=c_f.mean(), C_sem=sem(c_f), C0=c_0.mean(), C0_sem=sem(c_0),
                dC=d.mean(), dC_sem=sem(d),
                n_pos=n_pos, dC_min=d.min(), dC_max=d.max(), p_sign=sign_test(n_pos, n_neg),
                deg=np.mean([run[s].degree for s in seeds], axis=0), deg0=np.mean([b[s].degree for s in seeds], axis=0))


def paired_profile(cells: Cells, key: tuple, base: tuple, field: str = "memory") -> dict | None:
    """Paired profile, e.g. the linear memory function m_d (d = 0, 1, ..., K-1), of f (cell ``key``) and of the
    constant p* (cell ``base``) over the devices with both runs.

    Returns None if no device has both runs, else n; m, m_sem (mean and sem of m_d[f]); m0, m0_sem (the same for
    p*); dm, dm_sem (paired difference m_d[f] - m_d[p*]).
    """
    dm, seeds = combine(cells, [(1, key), (-1, base)], field)
    if dm is None:
        return None
    m_f, m_0 = _values(cells[key], seeds, field), _values(cells[base], seeds, field)   # (devices, K)
    return dict(n=len(seeds), m=m_f.mean(0), m_sem=sem(m_f), m0=m_0.mean(0), m0_sem=sem(m_0),
                dm=dm.mean(0), dm_sem=sem(dm))


def grid_optimum(mean: np.ndarray) -> tuple[int, int]:
    """Indices (i, j) of the nan-argmax of a (lam, p) map."""
    i, j = np.unravel_index(np.nanargmax(mean), mean.shape)
    return i, j


def bootstrap_optimum(T: np.ndarray, lams: np.ndarray, ps: np.ndarray, s_idx: Sequence[int], n_boot: int,
                      rng: np.random.Generator) -> np.ndarray:
    """Bootstrap of the optimum (lam*, p*) over devices -> (n_boot, len(s_idx), 2).

    T: (lam, p, device, S). Per resample b one draw rng.integers(0, n_dev, n_dev) (devices with replacement),
    shared by all S; the optimum is the argmax of the mean over the resampled devices.
    """
    n_dev = T.shape[2]
    boot = np.empty((n_boot, len(s_idx), 2))
    for b in range(n_boot):
        Tb = np.nanmean(T[:, :, rng.integers(0, n_dev, n_dev)], axis=2)
        for c, s in enumerate(s_idx):
            i, j = grid_optimum(Tb[:, :, s])
            boot[b, c] = lams[i], ps[j]
    return boot


def memory_length(mem: np.ndarray, eps: float) -> np.ndarray:
    """Centroid sum_d d m_d / sum_d m_d of memory functions (last axis = delay d = 0, 1, ...), using only the
    delays with m_d > eps (removes the noise tail and negative cross-fitted values). NaN if no delay passes."""
    w = np.where(mem > eps, mem, 0.0)
    norm = w.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norm > 0, (w * np.arange(mem.shape[-1])).sum(axis=-1) / norm, np.nan)
