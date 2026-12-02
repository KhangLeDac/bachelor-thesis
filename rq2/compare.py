"""Compare the IPC of the optimal constant reset p*_S with input-dependent resets p_t = f(u_t).

Reads the result files of rq2/scan.py for a job file (also partial results) and, for every S and every
shape in the results, compares C[f] with the constant baseline C[p*_S] (frac = 0). The difference is
paired: both runs use the same device and the same input sequence, so

    Delta C = mean over devices of (C[f] - C[p*_S]),    error = std / sqrt(n_devices).

The table also gives, per row, how many devices improve (Delta C > 0, e.g. 10/10), the worst and the best
device, and the two-sided sign test p_sign (10/10 -> 0.002, 9/10 -> 0.021, 8/10 -> 0.11): the probability
of a split at least this uneven if f did not change the capacity. It assumes nothing about the
distribution of Delta C.

Only devices for which the constant run and the run of f both exist are used.

    uv run python rq2/compare.py --config rq2/configs/phaseA_linquad.toml

Prints a table and saves the figures to rq2/figures/<job file name>/:
    ipc_vs_S.png              IPC vs S: constant p*_S and the best frac of every shape (error bars: sem over devices)
    degree_split.png          degree split (1, 2, 3) of the constant (plain) and of every shape at its best frac
                              (one hatch per shape)
    gain_vs_frac/<shape>.png  Delta C vs frac, one file per shape; colour = S, same y-range for all shapes
    gain_vs_S/frac<frac>.png  Delta C vs S at a fixed frac (--frac, default: every frac in the results;
                              e.g. gain_vs_S/frac+1.00.png), one line per shape; S = inf cannot be placed on the
                              log axis, its value is given in the legend
    memory/S<S>.png           linear memory function m_d (degree-1 capacity per delay d) of p*_S and of every shape
                              at its best frac (top), and the paired difference m_d[f] - m_d[p*_S] (bottom);
                              one file per S (e.g. memory/S1e+04.png, memory/Sinf.png)
Note: the "best frac" is picked on the same data it is reported on, which favours it slightly; the
Delta C vs frac curve shows whether the gain is systematic or a single lucky point.
"""

import argparse
import tomllib
from collections import defaultdict
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def load(out: Path) -> dict:
    """{(S, name, frac): {seed: (total, degree array, memory function)}} from all result files in ``out``."""
    res = defaultdict(dict)
    for f in sorted(out.glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        d = np.load(f)
        res[(float(d["S"]), str(d["name"]), float(d["frac"]))][int(d["seed"])] = (float(d["total"]), d["degree"], d["memory"])
    return res


def sign_test(n_pos: int, n_neg: int) -> float:
    """Two-sided sign test: P(a split at least as uneven as n_pos : n_neg) if up and down are equally likely.
    Devices with Delta C = 0 exactly are left out. 10:0 -> 0.002, 9:1 -> 0.021, 8:2 -> 0.11."""
    n, k = n_pos + n_neg, min(n_pos, n_neg)
    if n == 0:
        return np.nan
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(res: dict, S: float, name: str, frac: float):
    """
    Mean and sem over devices of C[f], C[p*] and Delta C, using devices with both runs.

    Parameters
    ----------
    res : dict
        The results dictionary.
    S : float
        The value of S.
    name : str
        The name of the shape.
    frac : float
        The fraction of the input.

    Returns
    -------
    dict or None
        A dictionary with the mean and standard error of the mean for C[f], C[p*] and Delta C, or None if no devices with both runs are available.
        Also per device: n_pos (devices with Delta C > 0), dC_min / dC_max (worst / best device) and
        p_sign (two-sided sign test: probability of at least this one-sided a split if f had no effect).
    """
    base, run = res.get((S, "constant", 0.0), {}), res.get((S, name, frac), {})
    seeds = sorted(set(base) & set(run))
    if not seeds:
        return None
    # get capacity of every device for both runs
    c_f = np.array([run[s][0] for s in seeds])
    c_0 = np.array([base[s][0] for s in seeds])
    # standard error of the mean
    sem = lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    # per device: how many improve, worst and best device
    d = c_f - c_0
    n_pos, n_neg = int((d > 0).sum()), int((d < 0).sum())
    return dict(n=len(seeds), C=c_f.mean(), C_sem=sem(c_f), C0=c_0.mean(), C0_sem=sem(c_0),
                dC=d.mean(), dC_sem=sem(d),
                n_pos=n_pos, dC_min=d.min(), dC_max=d.max(), p_sign=sign_test(n_pos, n_neg),
                deg=np.mean([run[s][1] for s in seeds], axis=0), deg0=np.mean([base[s][1] for s in seeds], axis=0))


def label_S(S: float) -> str:
    return "S = inf" if np.isinf(S) else f"S = {S:.0e}"


def memory_function(res: dict, S: float, name: str, frac: float):
    """
    Linear memory function m_d (degree-1 capacity per delay d = 0, 1, ..., K-1) of f and of the constant p*_S,
    paired over the devices that have both runs.

    Returns
    -------
    dict or None
        m, m_sem: mean and sem over devices of m_d[f]; m0, m0_sem: the same for p*_S;
        dm, dm_sem: paired difference m_d[f] - m_d[p*_S]; n: number of devices. None if no device has both runs.
    """
    base, run = res.get((S, "constant", 0.0), {}), res.get((S, name, frac), {})
    seeds = sorted(set(base) & set(run))
    if not seeds:
        return None
    m_f = np.array([run[s][2] for s in seeds])         # (devices, K)
    m_0 = np.array([base[s][2] for s in seeds])
    sem = lambda x: x.std(axis=0, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.full(x.shape[1], np.nan)
    return dict(n=len(seeds), m=m_f.mean(0), m_sem=sem(m_f), m0=m_0.mean(0), m0_sem=sem(m_0),
                dm=(m_f - m_0).mean(0), dm_sem=sem(m_f - m_0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="the job file used for rq2/scan.py")
    ap.add_argument("--frac", type=float, nargs="+", default=None,
                    help="response strength(s) a / a_max for gain_vs_S/frac<frac>.png (default: every frac in the results)")
    args = ap.parse_args()
    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    res = load(HERE / cfg["out"])
    if not res:
        raise SystemExit(f"no results in {HERE / cfg['out']}")

    shots = sorted({k[0] for k in res})
    names = sorted({k[1] for k in res} - {"constant"})
    fracs = sorted({k[2] for k in res if k[1] != "constant"})

    # ---- table and best frac per (S, shape) -> prints result table
    # collects the best frac for every (S, shape)
    best = {}
    print(f"{'S':>8} {'shape':>10} {'frac':>6} {'n':>3} {'C[f]':>7} {'C[p*]':>7} {'Delta C':>8} {'sem':>6} "
          f"{'improved':>8} {'worst':>7} {'best':>7} {'p_sign':>7}")
    for S in shots:
        for name in names:
            rows = {fr: paired(res, S, name, fr) for fr in fracs}
            rows = {fr: r for fr, r in rows.items() if r is not None}
            if not rows:
                continue
            fr = max(rows, key=lambda k: rows[k]["dC"])
            best[S, name] = (fr, rows)
            for k, r in rows.items():
                mark = " <- best" if k == fr else ""
                print(f"{S:>8.0e} {name:>10} {k:>+6.2f} {r['n']:>3} {r['C']:7.3f} {r['C0']:7.3f} "
                      f"{r['dC']:>+8.3f} {r['dC_sem']:6.3f} {str(r['n_pos']) + '/' + str(r['n']):>8} "
                      f"{r['dC_min']:>+7.3f} {r['dC_max']:>+7.3f} {r['p_sign']:7.3f}{mark}")
        print()

    # ---- figures: three separate files in rq2/figures/<job file name>/
    figdir = HERE / "figures" / args.config.stem
    figdir.mkdir(parents=True, exist_ok=True)
    title = f"constant p*_S vs input-dependent reset, {cfg['out']}"
    hatches = ["//", "..", "xx", "\\\\", "oo"]          # one hatch per shape (degree split)

    def save(fig, filename):
        """Save to figdir / filename; a filename with a folder (e.g. "memory/S1e+04.png") creates that folder."""
        path = figdir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.suptitle(title, fontsize=9)
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(f"saved {path}")



    """ 1. IPC vs S for the best frac """

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    # i) collect constant runs
    const = [(S, np.array([c for c, *_ in res[S, "constant", 0.0].values()])) for S in shots
             if res.get((S, "constant", 0.0))]
    
    ax.errorbar([S for S, _ in const], [c.mean() for _, c in const],
                yerr=[c.std(ddof=1) / np.sqrt(len(c)) if len(c) > 1 else 0.0 for _, c in const],
                fmt="o-", capsize=3, color="k", label="constant p*_S (all devices)")
    
    # ii) collect best runs for each shape
    for name in names:
        keys = [S for S in shots if (S, name) in best and np.isfinite(S)]   # S = inf is not on the log axis
        pts = [(S, best[S, name][1][best[S, name][0]]) for S in keys]
        fr = ", ".join(f"{best[S, name][0]:+g}" for S in keys)              # best frac per S, in order of S
        ax.errorbar([S for S, _ in pts], [r["C"] for _, r in pts], yerr=[r["C_sem"] for _, r in pts],
                    fmt="s-", capsize=3, label=f"{name}, best frac ({fr})")
    ax.set(xscale="log", xlabel="shots per step S", ylabel="total IPC (degrees 1-3)", title="IPC vs S")
    ax.legend(fontsize=8)
    save(fig, "ipc_vs_S.png")



    """ 2. Delta C vs frac: one figure per shape, colour = S, same y-range for all shapes """

    # i) collect the curves: for every shape, for every S, the Delta C vs frac curve (with sem)
    curves = {}
    for name in names:
        for S in shots:
            if (S, name) in best:
                pts = {0.0: (0.0, 0.0)} | {k: (r["dC"], r["dC_sem"]) for k, r in best[S, name][1].items()}
                curves[name, S] = pts                          # frac = 0 is the baseline itself: Delta C = 0
    # ii) y range
    lo = min(v - e for pts in curves.values() for v, e in pts.values())
    hi = max(v + e for pts in curves.values() for v, e in pts.values())
    pad = 0.05 * (hi - lo)

    # iii) plot every shape in a separate figure
    for name in names:
        fig, ax = plt.subplots(figsize=(6, 4.3))
        for j, S in enumerate(shots):
            if (name, S) not in curves:
                continue
            pts = curves[name, S]
            fr = sorted(pts)
            ax.errorbar(fr, [pts[k][0] for k in fr], yerr=[pts[k][1] for k in fr], fmt="o-", color=f"C{j}",
                        capsize=2, ms=3, label=f"S = {S:.0e}")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set(xlabel="frac = a / a_max", ylabel="Delta C = C[f] - C[p*_S]", ylim=(lo - pad, hi + pad),
               title=f"gain vs response strength: {name}")
        ax.legend(fontsize=8)
        save(fig, f"gain_vs_frac/{name}.png")



    """ 3. degree split: constant (plain) and every shape at its best frac (own hatch) """

    fig, ax = plt.subplots(figsize=(7, 4.5))
    # number of delays
    D = len(cfg["delays"])
    # group the bars by shape and S
    groups = [None] + names
    width = 0.8 / len(groups)
    x = np.arange(len(shots))
    for g, name in enumerate(groups):
        bottom = np.zeros(len(shots))
        for d in range(D):
            vals = []
            for S in shots:
                key = (S, name if name else names[0])
                if key not in best:
                    vals.append(0.0)
                    continue
                r = best[key][1][best[key][0]]
                vals.append((r["deg0"] if name is None else r["deg"])[d])
            ax.bar(x + (g - (len(groups) - 1) / 2) * width, vals, width, bottom=bottom, color=f"C{d}",
                   edgecolor="k", lw=0.5, hatch=None if name is None else hatches[(g - 1) % len(hatches)],
                   label=f"degree {d + 1}" if g == 0 else None)
            bottom += vals
    from matplotlib.patches import Patch
    handles, _ = ax.get_legend_handles_labels()
    handles += [Patch(facecolor="white", edgecolor="k", label="constant p*_S")]
    handles += [Patch(facecolor="white", edgecolor="k", hatch=hatches[i % len(hatches)], label=f"{n}, best frac")
                for i, n in enumerate(names)]
    ax.legend(handles=handles, fontsize=8)
    ax.set_xticks(x, [f"{S:.0e}" for S in shots])
    ax.set(xlabel="shots per step S", ylabel="capacity", title="degree split at the best frac")
    save(fig, "degree_split.png")




    """ 4. Delta C vs S at a fixed frac (no selection of the best frac -> no selection bias) """

    # i) choose the fracs to plot (default: all)
    for frac in (fracs if args.frac is None else args.frac):
        if frac not in fracs:
            print(f"--frac {frac} not in the results (available: {fracs}); gain_vs_S not saved")
            continue
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        for name in names:
            # ii) get the Delta C vs S curve at the chosen frac from paired()
            rows = [(S, paired(res, S, name, frac)) for S in shots]
            rows = [(S, r) for S, r in rows if r is not None]
            fin = [(S, r) for S, r in rows if np.isfinite(S)]
            inf = [r for S, r in rows if not np.isfinite(S)]
            label = name + (f"  (S = inf: {inf[0]['dC']:+.2f} +- {inf[0]['dC_sem']:.2f})" if inf else "")
            ax.errorbar([S for S, _ in fin], [r["dC"] for _, r in fin], yerr=[r["dC_sem"] for _, r in fin],
                        fmt="o-", capsize=3, label=label)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set(xscale="log", xlabel="shots per step S", ylabel="Delta C = C[f] - C[p*_S]",
               title=f"gain vs S at frac = {frac:+g}")
        ax.legend(fontsize=8)
        save(fig, f"gain_vs_S/frac{frac:+.2f}.png")


    """ 5. Linear memory function m_d at the best frac of every shape, one figure per S """

    # top: m_d of p*_S and of every shape; bottom: paired difference m_d[f] - m_d[p*_S]
    for S in shots:
        rows = {name: memory_function(res, S, name, best[S, name][0]) for name in names if (S, name) in best}
        rows = {k: r for k, r in rows.items() if r is not None}
        if not rows:
            continue
        fig, (ax, bx) = plt.subplots(2, 1, figsize=(6, 6), sharex=True, gridspec_kw=dict(height_ratios=(3, 2)))
        r0 = next(iter(rows.values()))
        dl = np.arange(len(r0["m0"]))
        ax.errorbar(dl, r0["m0"], yerr=r0["m0_sem"], fmt="o-", color="k", capsize=2, ms=3, label="constant p*_S")
        # default cycle has 10 colours; more shapes (e.g. the Legendre grid) -> tab20
        colors = [plt.cm.tab20(j % 20) if len(rows) > 10 else f"C{j}" for j in range(len(rows))]
        for j, (name, r) in enumerate(rows.items()):
            lab = f"{name}, frac = {best[S, name][0]:+g}"
            ax.errorbar(dl, r["m"], yerr=r["m_sem"], fmt="s-", color=colors[j], capsize=2, ms=3, label=lab)
            bx.errorbar(dl, r["dm"], yerr=r["dm_sem"], fmt="s-", color=colors[j], capsize=2, ms=3)
        # crop the delay axis to the last delay where some curve still exceeds 0.01 (plus 2 delays of tail)
        alive = [d for d in dl if max(r0["m0"][d], *(r["m"][d] for r in rows.values())) > 0.01]
        bx.set_xlim(-0.5, min(dl[-1], (alive[-1] if alive else dl[-1]) + 2) + 0.5)
        bx.axhline(0, color="gray", lw=0.8)
        ax.set(ylabel="m_d (degree-1 capacity)", title=f"linear memory function at the best frac, {label_S(S)}")
        bx.set(xlabel="delay d", ylabel="m_d[f] - m_d[p*_S]")
        ax.legend(fontsize=8)
        save(fig, f"memory/S{'inf' if np.isinf(S) else f'{S:.0e}'}.png")


if __name__ == "__main__":
    main()
