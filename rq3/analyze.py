"""RQ3 analysis: input through the Hamiltonian (eps > 0) vs input only through the reset (eps = 0).

Reads the result files of rq3/scan.py for a job file (also partial results). For every S the four cells of
the factorial eps in {0, eps1} x {constant p*_S, f(u)} (eps1 = the non-zero eps of the job file, 0.1 in
comparison1) are compared per device (paired: same device, same input sequence):

    swap      C(0, f) - C(eps1, p*)                      input moved from H into the reset (comparison 1)
    swap_nd0  the same without the targets that contain u_t (delay 0): at eps = 0 they are ~0 by the step
              order (features are read before the reset with p_t = f(u_t))
    gain      C(eps1, f) - C(eps1, p*)                   RQ2 gain
    I         C(eps1, f) - C(eps1, p*) - C(0, f) + C(0, p*)   interaction (C(0, p*) ~ 0: no input at all)
              I ~ 0: the channels add; I > 0: synergy; I < 0: redundancy

Every difference is reported as mean +- sem over devices, devices with a positive value, worst / best device
and the two-sided sign test (10/10 -> 0.002, 9/10 -> 0.021, 8/10 -> 0.11). Each frac (sign of the ramp) is
reported separately.

Per-target quantities (from C, table_deg, table_delays saved by rq3/scan.py):
    delay0      sum of C over targets that contain delay 0 (any degree)
    deg2_diag   degree-2 targets u_{t-k}^2 (one delay twice), deg2_cross: u_{t-k} u_{t-l}, k != l
    edge_d      sum of the degree-d targets whose largest delay is the cut-off delays[d-1] (truncation check)

Checks printed at the end:
    eps = 0, constant p*: C ~ 0, delay0 ~ 0, feature std ~ 0
    mirror: C(eps, frac=+1) - C(eps, frac=-1), equal in expectation at eps = 0 (exact symmetry u -> -u)
    truncation: largest m_20 and edge_d over all runs; washout warnings
    regression (--rq2, default rq2/results/phaseA_linquad): the eps1 jobs must reproduce the RQ2 totals
    of the same (S, shape, frac, seed) exactly

    uv run python rq3/analyze.py --config rq3/configs/comparison1.toml

Figures in rq3/figures/<job file name>/ (--frac selects the ramp sign shown, default +1):
    ipc_vs_S.png          total IPC of the four cells vs S (S = inf in the legend)
    contrasts_vs_S.png    swap, gain, C(0, f) and I vs S
    degree_split.png      degree 1, degree 2 diagonal / cross, degree 3 of C(eps1, p*), C(eps1, f), C(0, f) per S
    memory/S<S>.png       linear memory function m_d of the three cells (top) and m_d[C(0, f)] - m_d[C(eps1, p*)]
"""

import argparse
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lab.plots import errorbar_vs_S, fmt_S as label_S, memory_panels, save as save_fig, stacked_groups
from lab.results import group, load as load_records
from lab.stats import combine, describe as stats, sem

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPLIT = ("degree 1", "degree 2 diag", "degree 2 cross", "degree 3")


def load(out: Path) -> dict:
    """{(eps, S, name, frac): {seed: Record}} from all result files in ``out`` (per-target sums: lab.results)."""
    return group(load_records(out), ("eps", "S", "name", "frac"))


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="the job file used for rq3/scan.py")
    ap.add_argument("--frac", type=float, default=1.0, help="ramp sign shown in the figures (default +1)")
    ap.add_argument("--rq2", type=Path, default=ROOT / "rq2/results/phaseA_linquad",
                    help="RQ2 results for the regression check of the eps1 jobs ('' to skip)")
    args = ap.parse_args()
    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    res = load(HERE / cfg["out"])
    if not res:
        raise SystemExit(f"no results in {HERE / cfg['out']}")

    eps_all = sorted({k[0] for k in res})
    if 0.0 not in eps_all or len(eps_all) < 2:
        raise SystemExit(f"need eps = 0 and one eps > 0 in the results, found {eps_all}")
    e1 = next(e for e in eps_all if e != 0.0)
    if len(eps_all) > 2:
        print(f"note: several eps > 0 found {eps_all}; the factorial uses eps1 = {e1}")
    shots = sorted({k[1] for k in res})
    names = sorted({k[2] for k in res} - {"constant"})
    fracs = sorted({k[3] for k in res if k[2] != "constant"})

    def contrasts(S, name, fr):
        """Terms of the paired contrasts for one (S, shape, frac)."""
        p1, f1 = (e1, S, "constant", 0.0), (e1, S, name, fr)
        p0, f0 = (0.0, S, "constant", 0.0), (0.0, S, name, fr)
        return {"C(0,f)": [(1, f0)], "swap": [(1, f0), (-1, p1)], "swap_nd0": ([(1, f0), (-1, p1)], "total_nd0"),
                "gain": [(1, f1), (-1, p1)], "I": [(1, f1), (-1, p1), (-1, f0), (1, p0)]}

    def contrast(S, name, fr, which):
        spec = contrasts(S, name, fr)[which]
        terms, field = spec if isinstance(spec, tuple) else (spec, "total")
        v, _ = combine(res, terms, field)
        return None if v is None else stats(v)

    # ---- table 1: the four cells
    print(f"== total IPC per cell (mean +- sem over devices), eps1 = {e1}")
    print(f"{'S':>6} {'cell':>24} {'n':>3} {'C':>7} {'sem':>6} {'delay0':>7} {'C w/o d0':>8}")
    for S in shots:
        cells = [(e1, S, "constant", 0.0), (0.0, S, "constant", 0.0)]
        cells += [(e, S, n, fr) for n in names for fr in fracs for e in (e1, 0.0)]
        for key in cells:
            if not res.get(key):
                continue
            recs = list(res[key].values())
            tot = np.array([r.total for r in recs])
            lab = f"eps={key[0]:g} {key[2]}" + ("" if key[2] == "constant" else f" {key[3]:+g}")
            print(f"{label_S(S):>6} {lab:>24} {len(tot):>3} {tot.mean():7.3f} {sem(tot):6.3f} "
                  f"{np.mean([r.delay0 for r in recs]):7.3f} {np.mean([r.total_nd0 for r in recs]):8.3f}")
        print()

    # ---- table 2: paired contrasts
    print("== paired contrasts (mean +- sem, devices > 0, worst / best device, sign test)")
    print(f"{'S':>6} {'shape':>8} {'frac':>5} {'contrast':>9} {'n':>3} {'mean':>8} {'sem':>6} "
          f"{'> 0':>6} {'worst':>7} {'best':>7} {'p_sign':>7}")
    table = {}
    for S in shots:
        for name in names:
            for fr in fracs:
                for which in ("swap", "swap_nd0", "gain", "C(0,f)", "I"):
                    r = contrast(S, name, fr, which)
                    if r is None:
                        continue
                    table[S, name, fr, which] = r
                    print(f"{label_S(S):>6} {name:>8} {fr:>+5g} {which:>9} {r['n']:>3} {r['mean']:>+8.3f} "
                          f"{r['sem']:6.3f} {str(r['n_pos']) + '/' + str(r['n']):>6} {r['lo']:>+7.3f} "
                          f"{r['hi']:>+7.3f} {r['p_sign']:7.3f}")
        print()

    # ---- checks
    print("== checks")
    for S in shots:
        recs = list(res.get((0.0, S, "constant", 0.0), {}).values())
        if recs:
            tot = np.array([r.total for r in recs])
            print(f"eps=0 constant, S={label_S(S):>5}: C = {tot.mean():+.4f} +- {sem(tot):.4f}, "
                  f"delay0 = {np.mean([r.delay0 for r in recs]):+.4f}, "
                  f"max feature std = {max(float(r.x_std.max()) for r in recs):.1e}")
    if len(fracs) >= 2 and -fracs[-1] in fracs:
        fp = fracs[-1]
        for e in eps_all:
            for S in shots:
                for name in names:
                    v, _ = combine(res, [(1, (e, S, name, fp)), (-1, (e, S, name, -fp))])
                    if v is not None:
                        print(f"mirror eps={e:g} S={label_S(S):>5} {name}: C(+{fp:g}) - C(-{fp:g}) = "
                              f"{v.mean():+.3f} +- {sem(v):.3f}")
    all_recs = [r for cell in res.values() for r in cell.values()]
    D = len(cfg["delays"])
    m_last = max(r.memory[-1] for r in all_recs)
    edge = np.max([r.edge for r in all_recs], axis=0)
    print(f"truncation: max m_{cfg['delays'][0]} = {m_last:.4f}; max edge capacity per degree "
          + ", ".join(f"d{d + 1}: {edge[d]:.4f}" for d in range(D)))
    n_warn = sum(r.n_warn > 0 for r in all_recs)
    print(f"runs with warnings (washout): {n_warn}/{len(all_recs)}, max washout distance "
          f"{max(r.washout for r in all_recs):.1e}")
    if str(args.rq2) and args.rq2.is_dir():
        diffs, n = [], 0
        for (e, S, name, fr), cell in res.items():
            if e != e1:
                continue
            for seed, r in cell.items():
                p = args.rq2 / f"S{S:.0e}_{name}_frac{fr:+.2f}_seed{seed}.npz"
                if p.exists():
                    diffs.append(abs(r.total - float(np.load(p)["total"])))
                    n += 1
        if n:
            print(f"regression vs {args.rq2.relative_to(ROOT) if args.rq2.is_relative_to(ROOT) else args.rq2}: "
                  f"{n} matching runs, max |C_rq3 - C_rq2| = {max(diffs):.2e}")
        else:
            print(f"regression: no matching runs in {args.rq2}")

    # ---- figures
    figdir = HERE / "figures" / args.config.stem
    fr = args.frac if args.frac in fracs else (fracs[-1] if fracs else 0.0)
    title = f"RQ3 {args.config.stem}: eps1 = {e1:g}, frac = {fr:+g}"

    def save(fig, filename):
        save_fig(fig, figdir / filename, title)

    fin = [S for S in shots if np.isfinite(S)]
    has_inf = any(np.isinf(S) for S in shots)

    for name in names:
        sfx = "" if len(names) == 1 else f"_{name}"

        # 1. total IPC of the four cells vs S
        fig, ax = plt.subplots(figsize=(6, 4.3))
        cells = [(f"eps={e1:g}, p*", e1, "constant", 0.0, "o-", "k"), (f"eps={e1:g}, f", e1, name, fr, "s-", "C0"),
                 ("eps=0, f", 0.0, name, fr, "^-", "C3"), ("eps=0, p*", 0.0, "constant", 0.0, "x:", "C7")]
        for lab, e, n, f_, fmt, col in cells:
            pts = [(S, np.array([r.total for r in res[e, S, n, f_].values()])) for S in shots
                   if res.get((e, S, n, f_))]
            errorbar_vs_S(ax, [S for S, _ in pts], [v.mean() for _, v in pts], [sem(v) for _, v in pts], lab,
                          inf_fmt="{m:.2f}", fmt=fmt, color=col, capsize=3)
        ax.set(xscale="log", xlabel="shots per step S", ylabel="total IPC (degrees 1-3)", title="IPC per cell")
        ax.legend(fontsize=8)
        save(fig, f"ipc_vs_S{sfx}.png")

        # 2. contrasts vs S
        fig, ax = plt.subplots(figsize=(6, 4.3))
        for j, which in enumerate(("swap", "gain", "C(0,f)", "I")):
            rows = [(S, table.get((S, name, fr, which))) for S in fin + ([np.inf] if has_inf else [])]
            rows = [(S, r) for S, r in rows if r is not None]
            errorbar_vs_S(ax, [S for S, _ in rows], [r["mean"] for _, r in rows], [r["sem"] for _, r in rows],
                          which, fmt="o-", color=f"C{j}", capsize=3)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set(xscale="log", xlabel="shots per step S", ylabel="paired difference of total IPC",
               title="swap = C(0,f) - C(eps1,p*), gain = C(eps1,f) - C(eps1,p*), I = interaction")
        ax.title.set_fontsize(8)
        ax.legend(fontsize=8)
        save(fig, f"contrasts_vs_S{sfx}.png")

        # 3. degree split with degree 2 split into diagonal / cross
        groups = [(f"eps={e1:g}, p*", (e1, "constant", 0.0), None), (f"eps={e1:g}, f", (e1, name, fr), "//"),
                  ("eps=0, f", (0.0, name, fr), "..")]
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        bars = [(lab, np.array([np.mean([r.split for r in res[e, S, n, f_].values()], axis=0)
                                if res.get((e, S, n, f_)) else np.zeros(len(SPLIT)) for S in shots]), hatch)
                for lab, (e, n, f_), hatch in groups]
        stacked_groups(ax, shots, bars, SPLIT, fontsize=7, ncol=2)
        ax.set(xlabel="shots per step S", ylabel="capacity", title="degree split (left to right: cells in legend)")
        save(fig, f"degree_split{sfx}.png")

        # 4. memory function per S
        for S in shots:
            cells = [(f"eps={e1:g}, p*", (e1, S, "constant", 0.0), "o-", "k"),
                     (f"eps={e1:g}, f", (e1, S, name, fr), "s-", "C0"), ("eps=0, f", (0.0, S, name, fr), "^-", "C3")]
            cells = [c for c in cells if res.get(c[1])]
            if not cells:
                continue
            fig, (ax, bx) = plt.subplots(2, 1, figsize=(6, 6), sharex=True, gridspec_kw={"height_ratios": (3, 2)})
            curves = []
            for lab, key, fmt, col in cells:
                m = np.array([r.memory for r in res[key].values()])
                curves.append((lab, m.mean(0), sem(m), dict(fmt=fmt, color=col)))
            v, _ = combine(res, [(1, (0.0, S, name, fr)), (-1, (e1, S, "constant", 0.0))], "memory")
            diffs = [] if v is None else [(v.mean(0), sem(v), dict(fmt="^-", color="C3"))]
            memory_panels(ax, bx, curves, diffs, crop_tol=None)
            ax.set(ylabel="m_d (degree-1 capacity)", title=f"linear memory function, S = {label_S(S)}")
            bx.set(xlabel="delay d", ylabel="m_d[eps=0, f] - m_d[eps1, p*]")
            ax.legend(fontsize=8)
            save(fig, f"memory{sfx}/S{label_S(S)}.png")


if __name__ == "__main__":
    main()
