# RQ3 comparison 1: input only through the reset ($\varepsilon = 0$) at the RQ1 optimum

This file lists the code and job file for comparison 1 of RQ3, why they are needed, and how to run
them. The research plan is in [PLAN_RQ3.md](PLAN_RQ3.md) (§1 comparison 1, §2 metrics, §4 points).

Summary:

| file | change | purpose |
|---|---|---|
| `rq3/scan.py` (new) | copy of `rq2/scan.py` with `eps` as job axis and per-target capacities saved | run the factorial $\varepsilon \times \{p^*_S, f\}$ |
| `rq3/configs/comparison1.toml` (new) | job file, 360 jobs | comparison 1 for all $S$, 10 devices |

Unchanged: everything in `qrc/` (`Params.eps` already existed; `summarize` is still used, per-target
sums are done in the analysis) and `rq2/` (scripts, configs and results).

---

## 1. Goal

Is the RQ2 gain of $p_t = f(u_t)$ due to better-matched forgetting, or does the reset act as an input
channel of its own? Comparison 1 swaps the input channel at fixed $(\lambda, \langle p\rangle)$:

$$
(S,\ \lambda^*_S,\ p^*_S)\ \text{at}\ \varepsilon = 0.1
\quad\text{vs.}\quad
(S,\ \lambda^*_S,\ f_{p^*_S}(u))\ \text{at}\ \varepsilon = 0,
\qquad
f_p(u) = p + a_{\max}\sqrt3\,u,\quad a_{\max}\sqrt3 = \min(p, 1-p),
$$

i.e. `linear` at frac $= \pm 1$ (full ramp, $\langle p_t\rangle = p^*_S$). At $\varepsilon = 0$ the
Hamiltonian does not depend on $u$, so the input reaches the reservoir only through the reset.

The job file runs the full $2 \times 2$ factorial at $(\lambda^*_S, p^*_S)$:

| | constant $p^*_S$ | $f_{p^*_S}(u)$ |
|---|---|---|
| $\varepsilon = 0.1$ | $C(0.1, p^*)$ = RQ1 / RQ2 frac $= 0$ | $C(0.1, f)$ = RQ2 `phaseA_linquad`, linear frac $= \pm 1$ |
| $\varepsilon = 0$ | $C(0, p^*) \approx 0$ (no input, check) | $C(0, f)$ (**new**) |

with the interaction (paired per device)

$$
I = C(\varepsilon, f) - C(\varepsilon, p^*) - C(0, f), \qquad \varepsilon = 0.1 .
$$

$I \approx 0$: the channels add; $I > 0$: synergy (modulated forgetting); $I < 0$: redundancy. The
$\varepsilon = 0.1$ row already exists in `rq2/results/phaseA_linquad/`; it is rerun here as a regression
check and so that all four cells come from one script and one commit.

## 2. `rq3/scan.py` (new)

A copy of `rq2/scan.py` (same job system: TOML job file, one `.npz` per job, restartable, parallel over
processes). Differences:

**(a) `eps` as job axis.** Required key `eps` (non-empty list without repeats). One job =
(eps, baseline $S$, shape, frac, device seed); the simulation uses

```python
run = simulate(replace(Params(), seed=seed, eps=eps), lam, f, M=cfg["M"], T_wash=cfg["T_wash"])
```

`Params.eps` already existed ($H(u) = H_0 + u H_1$, $H_1 = \varepsilon \sum_i X_i$, `hamiltonian_parts`).
$\varepsilon = 0$ is safe: there is no division by $\varepsilon$, $H_1 = 0$ so $U$ is independent of $u$,
and the input sequence is still drawn from input seed 0. All jobs of one device therefore see the same
$u_t$ (and the same $p_t = f(u_t)$ for equal $f$), so differences between them stay paired.

**(b) File name** contains `eps`: `<out>/eps0.00_S1e+04_linear_frac+1.00_seed3.npz`.

**(c) Extra saved keys** (all rq2 keys are kept, so `load` / `paired` from `rq2/analyze.py` work unchanged):

| key | shape | meaning |
|---|---|---|
| `eps` | scalar | input amplitude in $H(u)$ |
| `C` | $(L,)$, $L = 207$ | capacity of every Legendre target at this $S$ (`capacities`, before `summarize`) |
| `table_deg` | $(L,)$ | degree of each target (21 / 66 / 120 targets of degree 1 / 2 / 3) |
| `table_delays` | $(L, 3)$ | delays of each target (sorted, padded with $-1$) |
| `x_std` | $(N,)$ | std of each feature $x_i(t)$ over the $M$ samples |
| `delays` | $(3,)$ | maximal delay per degree, `(20, 10, 7)` |

Kept from rq2: `S, lam, p0, kind, name, shape, frac, a, a_max, p_mean, p_std, seed, total, degree (3,),
memory (21,), washout, M, T_wash, warnings, commit, seconds`.

**Derived in the analysis** (sums over `C`, with `deg = table_deg`, `d = table_delays`):

| quantity | mask |
|---|---|
| delay-0 capacity (targets containing $u_t$, 48 targets) | `(d == 0).any(1)` |
| degree-2 diagonal $u_{t-k}^2$ (11 targets) | `(deg == 2) & (d[:, 0] == d[:, 1])` |
| degree-2 cross $u_{t-k}u_{t-l}$, $k \ne l$ (55 targets) | `(deg == 2) & (d[:, 0] != d[:, 1])` |
| truncation (largest delay of each degree) | `d.max(1) == delays[deg - 1]` |
| total without delay-0 targets | `~(d == 0).any(1)` |

**Why a new script and not an edit of `rq2/scan.py`:** the saved-config check of `rq2/results/` and the
rq2 file names stay untouched.

## 3. Job file `rq3/configs/comparison1.toml`

10 devices (seeds 0–9), $M = 50000$, $T_\text{wash} = 1000$, delays $(20, 10, 7)$, $\varepsilon \in \{0, 0.1\}$,
shape `linear`, frac $\in \{-1, +1\}$ (frac $= 0$ always runs). Baselines = RQ1 optima, same as
`rq2/configs/phaseA_linquad.toml`:

| $S$ | $10^2$ | $10^3$ | $10^4$ | $10^5$ | $10^6$ | $\infty$ |
|---|---|---|---|---|---|---|
| $\lambda^*_S$ | 1.0 | 1.0 | 1.0 | 0.8 | 0.4 | 0.7 |
| $p^*_S$ | 0.95 | 0.95 | 0.80 | 0.70 | 0.25 | 0.85 |
| range of $p_t$ (frac $= \pm1$) | $[0.9, 1]$ | $[0.9, 1]$ | $[0.6, 1]$ | $[0.4, 1]$ | $[0, 0.5]$ | $[0.7, 1]$ |

Jobs: $10 \times 2 \times 6 \times (1 + 2) = 360$; about 28 min with 18 workers (85 s per job, as
measured in RQ2). Results go to `rq3/results/comparison1/`.

```bash
uv run python rq3/scan.py --config rq3/configs/comparison1.toml --dry-run
nohup uv run python rq3/scan.py --config rq3/configs/comparison1.toml > rq3/logs/comparison1.log 2>&1 &
```

## 4. Checks

**Smoke test (done):** $M = 2000$, device 0, $S = 10^5$.

| run | result | expected |
|---|---|---|
| $\varepsilon = 0$, constant $p^*$ | `x_std` $\sim 7\cdot10^{-13}$; total 0.04; delay-0 sum $-0.003$ | features constant after washout; total $\approx 0$ (the 0.04 is the estimator noise floor at small $M$, scales $\sim 1/M$) |
| $\varepsilon = 0$, linear frac $= +1$ | delay-0 sum 0.008; `p_mean` 0.693, `p_std` 0.175 | delay-0 $\approx 0$; $\langle p_t\rangle \approx 0.70$, $\operatorname{std}(p_t) = a = 0.3/\sqrt3 = 0.173$ |

The delay-0 result follows from the step order: features are read from $\sigma_t = U\rho_{t-1}U^\dagger$
before the reset with $p_t = f(u_t)$, so at $\varepsilon = 0$ the input $u_t$ first reaches the features at
step $t+1$.

**Planned checks on the full run:**

1. **Regression:** the $\varepsilon = 0.1$ jobs (frac $0, \pm1$) must reproduce
   `rq2/results/phaseA_linquad/` exactly (same seeds, input sequence, $M$, delays and code path).
2. **$C(0, p^*) \approx 0$ and delay-0 capacity at $\varepsilon = 0$ $\approx 0$:** statistical, not exact
   (estimator bias at finite $M$); compare with the device spread.
3. **Mirror symmetry at $\varepsilon = 0$:** frac $= +1$ and $-1$ give $f(u)$ and $f(-u)$, equal in
   expectation (since $u \sim \mathcal{U}(-1,1)$ is symmetric); exact equality would need the mirrored
   input sequence $u \to -u$, which is not implemented. The difference measures the noise.
4. **Washout:** at $S = 10^6$ ($p_t \in [0, 0.5]$) steps with $p_t \approx 0$ slow the forgetting; check
   `washout` and `warnings`.
5. **Truncation:** with the input only in $p$ the memory may be longer; check $m_{20}$ (`memory[-1]`) and
   the capacity at the largest delay of each degree. `rq3/scan.py` calls `capacities` directly, so the
   $m_{20}$ warning of `ipc()` is not emitted; this check is part of the analysis.

**Caveats:** $\lambda^*_S$ was optimised for constant $p$ at $\varepsilon = 0.1$, so comparison 1 is biased
against $f$ at $\varepsilon = 0$ (comparison 2 re-optimises). For $S \le 10^3$ the ramp is only $\pm 0.05$,
so a null result there says little. $I$ combines three paired terms and is noisier than $\Delta C$:
report sem and sign test per $S$.

## 5. Status

| step | status |
|---|---|
| `rq3/scan.py`, `rq3/configs/comparison1.toml` | done |
| smoke test | done |
| full run (360 jobs) | started 02.12 |
| `rq3/analyze.py`: paired $\Delta C$, $I$ per device, degree split, $m_d$, diagonal / cross, delay-0 and truncation sums, regression vs `phaseA_linquad` | to do |
