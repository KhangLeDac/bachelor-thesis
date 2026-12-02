# RQ2 phase B: reset with input memory

**Question.** Does a reset that responds to the input *change* — signed, $\Delta u = u_t - u_{t-1}$, or
by size, $\lvert\Delta u\rvert$ — beat the constant $p^*_S$ and the memoryless linear shape $f(u_t)$ of
phase A?

Phase A: [PHASE_A.md](PHASE_A.md), overview: [PLAN_RQ2.md](PLAN_RQ2.md).

---

## 1. Function space

The response keeps the phase-A form and notation (strength $a$, normalised shape $g$):
$$p_t = p^*_S + a\,g(u_t, u_{t-1}), \qquad \langle g\rangle = 0, \qquad \langle g^2\rangle = 1, \qquad
\lvert a\rvert = \operatorname{std}(p_t).$$
- $\langle g\rangle = 0$, so $\langle p_t\rangle = p^*_S$ (same fairness condition as phase A,
  [fair-comparison-mean-reset](../report/ideas/fair-comparison-mean-reset.md)).
- In the normalised Legendre basis $e_n(u) = \sqrt{2n+1}\,P_n(u)$ (orthonormal for i.i.d.
  $u_t \sim \mathcal U(-1,1)$, the same basis as the IPC targets) the products
  $e_{n_0}(u_t)\,e_{n_1}(u_{t-1})$ are orthonormal; the table gives the content of each shape.
- Valid range: $f$ maps $[-1,1]^2 \to [0,1]$; $a = \mathrm{frac}\cdot a_{\max}(\pm)$ as in phase A, with
  $a_{\max}$ from min/max of $g$ over the square.

## 2. Shapes

| shape | `kind` | $g$ (normalised) | basis content | idea |
|---|---|---|---|---|
| $\Delta u$ | `delta` | $\Delta u/\sqrt{2/3} = \tfrac{1}{\sqrt2}\big(e_1(u_t) - e_1(u_{t-1})\big)$ | degree 1 | signed change: rising input → strong reset, falling → weak (analogue of *linear*) |
| $\lvert\Delta u\rvert$ | `abs_delta` | $(\lvert\Delta u\rvert - \tfrac23)/\sqrt{2/9}$ | 72 % $-e_1(u_t)e_1(u_{t-1})$, 2 × 10 % $e_2$, rest higher degree | any strong change → strong reset (analogue of *magnitude*) |
| linear (reference) | `linear` | $e_1(u_t) = \sqrt3\,u_t$ | degree 1, delay 0 | memoryless comparison, from `phaseA_linquad` |

$\Delta u$ uses the exact mean $0$ and variance $\langle\Delta u^2\rangle = 2/3$; $\lvert\Delta u\rvert$
the exact mean $2/3$ and variance $2/9$. Ranges: $g_{\Delta u} \in [-\sqrt6, \sqrt6] \approx [-2.45, 2.45]$,
$g_{\lvert\Delta u\rvert} \in [-\sqrt2, 2\sqrt2] \approx [-1.41, 2.83]$.

**Range penalty.** At frac $=+1$ the strength is
$a_{\max}(+) = \min\big((1-p^*)/\max g,\ p^*/(-\min g)\big) = \operatorname{std}(p_t)$ (and with $\pm g$
swapped for frac $=-1$). Shapes over two inputs have a larger $\sup\lvert g\rvert$ and so a smaller
allowed std:

| $p^*_S$ | linear $e_1(u_t)$ ($\pm1.73$) | $\Delta u$ ($\pm2.45$) | $\lvert\Delta u\rvert$, $a>0$ / $a<0$ |
|---|---|---|---|
| 0.8 ($S=10^4$) | 0.115 | 0.082 | 0.071 / 0.141 |
| 0.7 ($S=10^5$) | 0.173 | 0.122 | 0.106 / 0.212 |
| 0.25 ($S=10^6$) | 0.144 | 0.102 | 0.177 / 0.088 |
| 0.85 ($S=\infty$) | 0.087 | 0.061 | 0.053 / 0.106 |

Phase A showed $\Delta C$ growing with $\operatorname{std}(p_t)$, so every result reports
$\operatorname{std}(p_t)$ next to $\Delta C$: a loss of $\Delta u$ against linear can then be told apart
from its smaller range.

## 3. Comparison and metrics

- **Reference:** the constant $p^*_S$ of RQ1, paired (same device, same input sequence), as in phase A.
  `phaseB_delta` uses the same seeds, input seed, $S$, $M$, `delays` and fracs as `phaseA_linquad`, so
  the linear shape there is paired with $\Delta u$ and $\lvert\Delta u\rvert$ as well, without re-running.
- **Metrics:** total IPC, degrees 1–3, `delays = (20, 10, 7)`, $\Delta C$ ± sem over 10 devices, sign
  test, per-device spread; plus $\operatorname{std}(p_t)$, degree split and linear memory function $m_d$.
- **Settings** (`rq2/configs/phaseB_delta.toml`): $S = 10^4, 10^5, 10^6, \infty$ at the RQ1 optimum
  $(\lambda^*_S, p^*_S)$, seeds 0–9, $M = 50000$, $T_\text{wash} = 1000$,
  frac $\in \{\pm0.25, \pm0.5, \pm0.75, \pm1\}$; frac $= 0$ (constant $p^*_S$) runs once per device and $S$.

## 4. Implementation (done)

- **`qrc/reset.py`:** `LagReset(kind, p0, a)`, $p_t = p_0 + a\,g(u_t, \dots, u_{t-d})$, for the kinds in
  `LAG_SHAPES`:
  - `delta` and `abs_delta` ($d = 1$), normalised analytically as in §2;
  - `legendre_lag` (lagged Legendre products from `terms = [[[n_0, ..., n_d], c], ...]`) is available
    but not part of this plan.
  - `f(u)` takes the input sequence $(T,)$, builds the lag matrix $(T, d+1)$ with columns
    $(u_t, u_{t-1}, \dots)$ and pads $u_{-1}, \dots, u_{-d}$ with 0 (inside the washout); `g_points(U)`
    evaluates $g$ at points $U \in [-1,1]^{d+1}$.
  - $a_{\max}$ from min/max of $g$ on a uniform grid over $[-1,1]^{d+1}$ (contains corners and the
    diagonal $u_t = u_{t-1}$).
  - Same interface as `Reset` (`a_max`, `from_fraction`, `p_range`, `describe`, picklable); `Reset` is
    unchanged, so phase-A numbers are reproduced exactly.
  - `response_from_fraction(kind, p0, frac, ...)` returns a `LagReset` for kinds in `LAG_SHAPES`, else a
    `Reset`.
- **`qrc/reservoir.py`:** unchanged; `reset_sequence` calls $f$ with the whole input sequence, and
  `LagReset` builds the lags itself. Timing as in phase A: $p_t$ acts after the features of step $t$ are
  read.
- **`rq2/scan.py`:** builds every shape with `response_from_fraction`, so job files select the phase-B
  shapes by `kind = "delta"` / `kind = "abs_delta"`.
- **Tests** (`tests/test_reset.py`): $\langle g\rangle = 0$, $\langle g^2\rangle = 1$, sequence vs point
  evaluation, frac $= \pm1$ touches the boundary of $[0,1]$, known shapes, rejected parameters, pickling.

## 5. Steps

1. Implementation (§4) with tests. **Done.**
2. Run `rq2/configs/phaseB_delta.toml`: $S = 10^4, 10^5, 10^6$ **done** (510 jobs); $S = \infty$ added
   afterwards (170 jobs), **running**.
3. Analysis with `rq2/compare.py --config rq2/configs/phaseB_delta.toml`; compare $\Delta C$ and
   $\operatorname{std}(p_t)$ of $\Delta u$ and $\lvert\Delta u\rvert$ with linear from `phaseA_linquad`.
   Figures in `rq2/figures/phaseB_delta/`: `ipc_vs_S.png`, `degree_split.png`, `gain_vs_frac/<shape>.png`,
   `gain_vs_S/frac<frac>.png` (default: every frac in the results), `memory/S<S>.png` ($m_d$ of $p^*_S$
   and of every shape at its best frac, and the paired difference $m_d[f] - m_d[p^*_S]$).
