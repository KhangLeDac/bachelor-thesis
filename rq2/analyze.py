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

    uv run python rq2/analyze.py --config rq2/configs/phaseA_linquad.toml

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
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lab.plots import errorbar_vs_S, fmt_S, memory_panels, save as save_fig, stacked_groups
from lab.results import group, load as load_records
from lab.stats import paired, paired_profile, sem

HERE = Path(__file__).resolve().parent
BASE = ("constant", 0.0)                   # (name, frac) of the constant baseline p*_S


def load(out: Path) -> dict:
    """{(S, name, frac): {seed: Record}} from all result files in ``out``."""
    return group(load_records(out), ("S", "name", "frac"))


def label_S(S: float) -> str:
    return "S = " + fmt_S(S)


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
            rows = {fr: paired(res, (S, name, fr), (S, *BASE)) for fr in fracs}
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
        save_fig(fig, figdir / filename, title)



    """ 1. IPC vs S for the best frac """

    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    # i) collect constant runs
    const = [(S, np.array([r.total for r in res[S, "constant", 0.0].values()])) for S in shots
             if res.get((S, "constant", 0.0))]

    ax.errorbar([S for S, _ in const], [c.mean() for _, c in const],
                yerr=[sem(c) if len(c) > 1 else 0.0 for _, c in const],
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
    D = len(cfg["delays"])                              # number of degrees
    groups = []
    for g, name in enumerate([None] + names):          # None: constant p*_S (deg0 of the first shape's rows)
        vals = np.zeros((len(shots), D))
        for i, S in enumerate(shots):
            key = (S, name if name else names[0])
            if key in best:
                r = best[key][1][best[key][0]]
                vals[i] = r["deg0"] if name is None else r["deg"]
        groups.append(("constant p*_S", vals, None) if name is None
                      else (f"{name}, best frac", vals, hatches[(g - 1) % len(hatches)]))
    stacked_groups(ax, shots, groups, [f"degree {d + 1}" for d in range(D)], fontsize=8)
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
            # ii) get the Delta C vs S curve at the chosen frac from paired(); S = inf goes into the label
            rows = [(S, paired(res, (S, name, frac), (S, *BASE))) for S in shots]
            rows = [(S, r) for S, r in rows if r is not None]
            errorbar_vs_S(ax, [S for S, _ in rows], [r["dC"] for _, r in rows], [r["dC_sem"] for _, r in rows],
                          name, fmt="o-", capsize=3)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set(xscale="log", xlabel="shots per step S", ylabel="Delta C = C[f] - C[p*_S]",
               title=f"gain vs S at frac = {frac:+g}")
        ax.legend(fontsize=8)
        save(fig, f"gain_vs_S/frac{frac:+.2f}.png")


    """ 5. Linear memory function m_d at the best frac of every shape, one figure per S """

    # top: m_d of p*_S and of every shape; bottom: paired difference m_d[f] - m_d[p*_S]
    for S in shots:
        rows = {name: paired_profile(res, (S, name, best[S, name][0]), (S, *BASE))
                for name in names if (S, name) in best}
        rows = {k: r for k, r in rows.items() if r is not None}
        if not rows:
            continue
        fig, (ax, bx) = plt.subplots(2, 1, figsize=(6, 6), sharex=True, gridspec_kw=dict(height_ratios=(3, 2)))
        r0 = next(iter(rows.values()))
        # default cycle has 10 colours; more shapes (e.g. the Legendre grid) -> tab20
        colors = [plt.cm.tab20(j % 20) if len(rows) > 10 else f"C{j}" for j in range(len(rows))]
        curves = [("constant p*_S", r0["m0"], r0["m0_sem"], dict(fmt="o-", color="k"))]
        curves += [(f"{name}, frac = {best[S, name][0]:+g}", r["m"], r["m_sem"], dict(fmt="s-", color=colors[j]))
                   for j, (name, r) in enumerate(rows.items())]
        diffs = [(r["dm"], r["dm_sem"], dict(fmt="s-", color=colors[j])) for j, r in enumerate(rows.values())]
        # crop the delay axis to the last delay where some curve still exceeds 0.01 (plus 2 delays of tail)
        memory_panels(ax, bx, curves, diffs, crop_tol=0.01)
        ax.set(ylabel="m_d (degree-1 capacity)", title=f"linear memory function at the best frac, {label_S(S)}")
        bx.set(xlabel="delay d", ylabel="m_d[f] - m_d[p*_S]")
        ax.legend(fontsize=8)
        save(fig, f"memory/S{fmt_S(S)}.png")

if __name__ == "__main__":
    main()
