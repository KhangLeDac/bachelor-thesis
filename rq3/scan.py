"""RQ3: is the reset an input channel of its own? Input-dependent reset with and without input in H.

Same job system as rq2/scan.py, with the input amplitude eps as an extra job axis. For every shot number S
the baseline is the RQ1 optimum (lam*_S, p*_S); the reset is p_t = f(u_t) = p*_S + a g(u_t) with
a = frac * a_max (qrc/reset.py), frac = 0 (constant p*_S) always runs. With eps = 0 the Hamiltonian does
not depend on u, so the input reaches the reservoir only through the reset (PLAN_RQ3.md, comparison 1).

One job = one (eps, baseline S, shape, frac, device seed): simulate once with Params(seed, eps), lam*_S
and f, evaluate the capacities at that S, save to its own file

    <out>/eps0.00_S1e+04_linear_frac+1.00_seed3.npz

Saved per job: the rq2 keys (total, degree, memory, p statistics, washout, warnings, ...) plus eps, the
capacity of every target C (L,) with its table (table_deg (L,), table_delays (L, D) padded with -1), and
the std of every feature over time (x_std). Delay-0 sums, degree-2 diagonal / cross terms and the
truncation check are sums over C in the analysis.

All jobs use the same input sequence (input_seed 0), so differences between jobs of one device are
paired. Restartable: existing files are skipped, the job file is copied to <out>/config.toml.

    uv run python rq3/scan.py --config rq3/configs/comparison1.toml --dry-run
    nohup uv run python rq3/scan.py --config rq3/configs/comparison1.toml > rq3/logs/comparison1.log 2>&1 &
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")     # small matrices: one BLAS thread is much faster; parallelise over processes

import argparse
import shutil
import subprocess
import time
import tomllib
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from qrc.ipc import capacities, legendre_targets, summarize
from qrc.model import Params
from qrc.reservoir import simulate
from qrc.reset import response_from_fraction

HERE = Path(__file__).resolve().parent     # rq3/: configs, results and logs live here
REQUIRED = ("seeds", "M", "T_wash", "delays", "out", "eps", "fracs", "baseline", "shapes")


def load_config(path: Path) -> dict:
    """Load and check a TOML job file."""
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    missing = [k for k in REQUIRED if k not in cfg]
    unknown = sorted(set(cfg) - set(REQUIRED))
    if missing or unknown:
        raise ValueError(f"{path}: missing keys {missing}, unknown keys {unknown}")
    if not cfg["eps"] or len(set(cfg["eps"])) != len(cfg["eps"]):
        raise ValueError(f"{path}: eps must be a non-empty list without repeats; got {cfg['eps']}")
    for b in cfg["baseline"]:
        if set(b) != {"S", "lam", "p"}:
            raise ValueError(f"{path}: every [[baseline]] needs exactly S, lam, p; got {sorted(b)}")
    names = [shape_name(s) for s in cfg["shapes"]]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: shape names must be unique (set 'name' for repeated kinds): {names}")
    return cfg


def shape_name(shape: dict) -> str:
    return shape.get("name", shape["kind"])


def shape_params(shape: dict) -> dict:
    """Parameters of the shape (everything except kind and name), passed to Reset / LagReset."""
    return {k: v for k, v in shape.items() if k not in ("kind", "name")}


def job_path(out: Path, eps: float, S: float, name: str, frac: float, seed: int) -> Path:
    return out / f"eps{eps:.2f}_S{S:.0e}_{name}_frac{frac:+.2f}_seed{seed}.npz"


def table_arrays(table) -> tuple[np.ndarray, np.ndarray]:
    """Target table [(degree, delays), ...] as arrays: degree (L,), delays (L, D) padded with -1."""
    deg = np.array([d for d, _ in table], dtype=int)
    delays = np.full((len(table), int(deg.max())), -1, dtype=int)
    for i, (_, combo) in enumerate(table):
        delays[i, :len(combo)] = combo
    return deg, delays


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def make_jobs(cfg: dict, out: Path, commit: str) -> list:
    """All jobs, devices outermost (complete results of device 0, 1, ... are finished first)."""
    jobs = []
    for seed in cfg["seeds"]:
        for eps in cfg["eps"]:
            for b in cfg["baseline"]:
                jobs.append((float(eps), b, {"kind": "constant"}, 0.0, seed, cfg, out, commit))
                for shape in cfg["shapes"]:
                    for frac in cfg["fracs"]:
                        if frac != 0.0:
                            jobs.append((float(eps), b, shape, float(frac), seed, cfg, out, commit))
    return jobs


def path_of(job) -> Path:
    eps, b, shape, frac, seed, _, out, _ = job
    return job_path(out, eps, float(b["S"]), shape_name(shape), frac, seed)


def run_job(job):
    """Simulate one (eps, baseline, shape, frac, seed), evaluate at the baseline S, save. Returns (path, seconds)."""
    eps, b, shape, frac, seed, cfg, _out, commit = job
    S, lam, p0 = float(b["S"]), float(b["lam"]), float(b["p"])
    f = response_from_fraction(shape["kind"], p0, frac, **shape_params(shape))
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run = simulate(replace(Params(), seed=seed, eps=eps), lam, f, M=cfg["M"], T_wash=cfg["T_wash"])
    Y, table = legendre_targets(run.u, run.T_wash, tuple(cfg["delays"]))
    C = capacities(run.x, run.cov, Y, S)
    r = summarize(C, table)
    table_deg, table_delays = table_arrays(table)
    D = len(cfg["delays"])
    p_used = run.p_seq[run.T_wash:]

    path = path_of(job)
    tmp = path.with_name(path.stem + ".tmp.npz")       # write, then rename: no half-written result files
    np.savez(tmp, eps=eps, S=S, lam=lam, p0=p0, kind=shape["kind"], name=shape_name(shape),
             shape=str(shape_params(shape)), frac=frac, a=f.a, a_max=f.a_max(+1 if frac >= 0 else -1),
             p_mean=p_used.mean(), p_std=p_used.std(), seed=seed,
             total=r["total"], degree=np.array([r[f"degree{d}"] for d in range(1, D + 1)]),
             memory=r["memory"], C=C, table_deg=table_deg, table_delays=table_delays,
             x_std=run.x.std(axis=0), washout=run.washout_distance, M=cfg["M"], T_wash=cfg["T_wash"],
             delays=np.array(cfg["delays"]),
             warnings=np.array([str(w.message) for w in caught], dtype=str), commit=commit,
             seconds=time.time() - t0)
    os.replace(tmp, path)
    return path, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="TOML job file, e.g. rq3/configs/comparison1.toml")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="parallel processes")
    ap.add_argument("--dry-run", action="store_true", help="only count jobs, run nothing")
    args = ap.parse_args()

    cfg = load_config(args.config)
    # build every response function once: fails here (not in a worker) if a shape is invalid
    for b in cfg["baseline"]:
        for shape in cfg["shapes"]:
            for frac in cfg["fracs"]:
                response_from_fraction(shape["kind"], float(b["p"]), float(frac), **shape_params(shape))

    out = HERE / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    saved_cfg = out / "config.toml"
    if saved_cfg.exists():
        if load_config(saved_cfg) != cfg:
            raise SystemExit(f"{out} was produced with different settings ({saved_cfg}). "
                             "Use a new 'out' or delete the folder.")
    else:
        shutil.copyfile(args.config, saved_cfg)

    commit = git_commit()
    all_jobs = make_jobs(cfg, out, commit)
    jobs = [j for j in all_jobs if not path_of(j).exists()]
    print(f"{len(all_jobs)} jobs, {len(all_jobs) - len(jobs)} already done, {len(jobs)} to run "
          f"with {args.workers} workers -> {out}  (commit {commit})", flush=True)
    if args.dry_run or not jobs:
        return

    t0 = time.time()
    every = max(1, len(jobs) // 50)
    with ProcessPoolExecutor(args.workers) as pool:
        for i, (_path, sec) in enumerate(pool.map(run_job, jobs, chunksize=1), start=1):
            if i % every == 0 or i == len(jobs):
                elapsed = time.time() - t0
                eta = elapsed / i * (len(jobs) - i)
                print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(jobs)} done, last job {sec:.0f} s, "
                      f"elapsed {elapsed / 60:.1f} min, remaining ~{eta / 60:.1f} min", flush=True)
    print(f"finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
