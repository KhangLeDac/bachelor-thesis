"""Result files -> Records: read-only loader for the legacy layouts, grouping into paired cells, grid arrays.

One Record is one (simulation, S). Legacy layouts (detected from the npz keys, see detect_layout):

    rq1   rq1/map.py:   lam, p, seed, shots (nS,), total (nS,), degree (nS, D), memory (nS, K), ...
    rq2   rq2/scan.py:  S, lam, p0, kind, name, frac, a, a_max, p_mean, p_std, seed, total, degree, memory, ...
    rq3   rq3/scan.py:  as rq2 + eps, C (L,), table_deg (L,), table_delays (L, D), delays, x_std (n,)

Field mapping (Record <- file): p <- p (rq1) / p0; eps <- 0.1 for rq1 and rq2 (Params default, never set there);
rq1 runs are constant resets (kind = name = "constant", frac = a = a_max = p_std = 0, p_mean = p); delays from the
file (rq3) or from <out>/config.toml (rq1, rq2). Per-target fields (C, table, x_std) are None where not saved;
the derived per-target sums (delay0, total_nd0, split, edge) are then NaN.
"""

from __future__ import annotations

import tomllib
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import numpy.typing as npt

EPS_DEFAULT = 0.1          # Params().eps: the rq1 / rq2 runners never set eps
D_SPLIT = 4                # split = (degree 1, degree 2 diag, degree 2 cross, degree 3)


@dataclass(frozen=True, eq=False)
class Record:
    """One (simulation, S): everything the analyses use. Legacy fields that were not saved are None / NaN."""
    seed: int
    eps: float
    lam: float
    p: float                                   # mean reset strength <p_t> (= p0 of the rq2 / rq3 files)
    kind: str
    name: str
    frac: float
    S: float
    a: float
    a_max: float
    p_mean: float
    p_std: float
    total: float
    degree: np.ndarray                         # (D,)
    memory: np.ndarray                         # (K,)
    C: np.ndarray | None                       # (L,) per-target capacity
    table_deg: np.ndarray | None               # (L,)
    table_delays: np.ndarray | None            # (L, D)
    delays: tuple[int, ...]
    x_std: np.ndarray | None                   # (n,) std of every feature over time
    washout: float
    n_warn: int
    layout: str                                # "rq1" | "rq2" | "rq3"
    file: str
    # derived at load time (NaN if C is None)
    delay0: float
    total_nd0: float
    split: np.ndarray                          # (4,)
    edge: np.ndarray                           # (D,)


def detect_layout(keys: set[str]) -> str:
    """'v2' if 'schema'; 'rq3' if 'eps' and 'S'; 'rq2' if 'S'; 'rq1' if 'shots' and 'p'; else ValueError."""
    if "schema" in keys:
        return "v2"
    if "S" in keys:
        return "rq3" if "eps" in keys else "rq2"
    if "shots" in keys and "p" in keys:
        return "rq1"
    raise ValueError(f"unknown result layout (keys {sorted(keys)})")


def target_sums(C: np.ndarray, deg: np.ndarray, dl: np.ndarray, delays: Sequence[int]) -> dict:
    """Sums of the per-target capacities C (L,) with degrees deg (L,) and delays dl (L, D) (padded with -1):
        delay0  targets that contain delay 0 (any degree)
        split   (degree 1, degree 2 diagonal u_{t-k}^2, degree 2 cross u_{t-k} u_{t-l} with k != l, degree 3)
        edge    per degree d: targets whose largest delay is the cut-off delays[d-1] (truncation check)"""
    d0 = (dl == 0).any(axis=1)
    two = deg == 2
    diag = two & (dl[:, 0] == dl[:, 1])
    kmax = dl.max(axis=1)
    edge = np.array([C[(deg == d) & (kmax == delays[d - 1])].sum() for d in range(1, len(delays) + 1)])
    split = np.array([C[deg == 1].sum(), C[diag].sum(), C[two & ~diag].sum(), C[deg == 3].sum()])
    return {"delay0": float(C[d0].sum()), "split": split, "edge": edge}


def _config_delays(out: Path, defaults: dict | None) -> tuple[int, ...] | None:
    """delays from ``defaults`` or <out>/config.toml (legacy rq1 / rq2 folders), None if neither has them."""
    if defaults and "delays" in defaults:
        return tuple(int(k) for k in defaults["delays"])
    cfg = out / "config.toml"
    if cfg.exists():
        with open(cfg, "rb") as fh:
            raw = tomllib.load(fh)
        if "delays" in raw:
            return tuple(int(k) for k in raw["delays"])
    return None


def _records(d, layout: str, file: str, cfg_delays: tuple[int, ...] | None) -> list[Record]:
    """Records of one opened npz ``d`` with a legacy layout."""
    n_warn = len(d["warnings"])
    washout = float(d["washout"])
    seed = int(d["seed"])
    if layout == "rq1":
        p = float(d["p"])
        common = dict(seed=seed, eps=EPS_DEFAULT, lam=float(d["lam"]), p=p, kind="constant", name="constant",
                      frac=0.0, a=0.0, a_max=0.0, p_mean=p, p_std=0.0, C=None, table_deg=None, table_delays=None,
                      delays=cfg_delays, x_std=None, washout=washout, n_warn=n_warn, layout=layout, file=file)
        total, degree, memory = d["total"], d["degree"], d["memory"]
        return [_finish(common, S=float(S), total=float(total[i]), degree=degree[i], memory=memory[i])
                for i, S in enumerate(d["shots"])]
    common = dict(seed=seed, lam=float(d["lam"]), p=float(d["p0"]), kind=str(d["kind"]), name=str(d["name"]),
                  frac=float(d["frac"]), a=float(d["a"]), a_max=float(d["a_max"]), p_mean=float(d["p_mean"]),
                  p_std=float(d["p_std"]), washout=washout, n_warn=n_warn, layout=layout, file=file)
    if layout == "rq3":
        common.update(eps=float(d["eps"]), C=d["C"], table_deg=d["table_deg"], table_delays=d["table_delays"],
                      delays=tuple(int(k) for k in d["delays"]), x_std=d["x_std"])
    else:
        common.update(eps=EPS_DEFAULT, C=None, table_deg=None, table_delays=None, delays=cfg_delays, x_std=None)
    return [_finish(common, S=float(d["S"]), total=float(d["total"]), degree=d["degree"], memory=d["memory"])]


def _finish(common: dict, **per_S) -> Record:
    """Record with the derived per-target sums (NaN without C)."""
    f = common | per_S
    if f["C"] is not None:
        sums = target_sums(f["C"], f["table_deg"], f["table_delays"], f["delays"])
        f.update(sums, total_nd0=f["total"] - sums["delay0"])
    else:
        D = len(f["degree"])
        f.update(delay0=np.nan, total_nd0=np.nan, split=np.full(D_SPLIT, np.nan), edge=np.full(D, np.nan))
    return Record(**f)


def load(out: Path, defaults: dict | None = None) -> list[Record]:
    """All *.npz in ``out`` (sorted by file name, *.tmp.npz skipped), one Record per (file, S).

    ``defaults`` may give legacy settings that are not in the files (currently: delays); otherwise they are read
    from <out>/config.toml. Files with an unknown layout are skipped with one warning per folder.
    """
    out = Path(out)
    cfg_delays = _config_delays(out, defaults)
    recs: list[Record] = []
    skipped = []
    for f in sorted(out.glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        with np.load(f) as d:
            try:
                layout = detect_layout(set(d.files))
            except ValueError:
                skipped.append(f.name)
                continue
            if layout == "v2":
                raise NotImplementedError(f"{f}: schema 2 result files are not supported yet")
            recs += _records(d, layout, str(f), cfg_delays)
    if skipped:
        warnings.warn(f"{out}: skipped {len(skipped)} file(s) with an unknown layout, e.g. {skipped[0]}")
    return recs


def group(records: Iterable[Record], by: Sequence[str] = ("S", "name", "frac"),
          **where) -> dict[tuple, dict[int, Record]]:
    """{key: {seed: record}}, key = tuple of the fields ``by``, after keeping only records with field == value
    for every ``where`` item. Insertion order = order of ``records``. Duplicates (same key and seed) raise."""
    cells: dict[tuple, dict[int, Record]] = {}
    for r in records:
        if any(getattr(r, k) != v for k, v in where.items()):
            continue
        cell = cells.setdefault(tuple(getattr(r, k) for k in by), {})
        if r.seed in cell:
            raise ValueError(f"duplicate record for {dict(zip(by, tuple(getattr(r, k) for k in by)))}, "
                             f"seed {r.seed}: {cell[r.seed].file} and {r.file}")
        cell[r.seed] = r
    return cells


def select_points(records: Iterable[Record], points: Sequence[tuple[float, float, float]]) -> list[Record]:
    """Keep the records whose (S, lam, p) is one of ``points`` (baselines of a point-mode job file)."""
    keep = {(float(S), float(lam), float(p)) for S, lam, p in points}
    return [r for r in records if (r.S, r.lam, r.p) in keep]


def grid_array(records: Iterable[Record], field: str, lams: Sequence[float], ps: Sequence[float],
               seeds: Sequence[int], shots: Sequence[float], **where) -> npt.NDArray[np.float64]:
    """Array (lam, p, seed, S, *field shape) of ``field``, NaN where no record exists; records outside the grid
    or not matching ``where`` are ignored."""
    idx = [{float(v): i for i, v in enumerate(axis)} for axis in (lams, ps, shots)]
    sidx = {int(s): k for k, s in enumerate(seeds)}
    hits = []
    for r in records:
        if any(getattr(r, k) != v for k, v in where.items()):
            continue
        i, j, s, k = idx[0].get(r.lam), idx[1].get(r.p), idx[2].get(r.S), sidx.get(r.seed)
        if None not in (i, j, s, k):
            hits.append(((i, j, k, s), getattr(r, field)))
    shape = (len(lams), len(ps), len(seeds), len(shots))
    arr = np.full(shape + (np.shape(hits[0][1]) if hits else ()), np.nan)
    for ix, v in hits:
        arr[ix] = v
    return arr
