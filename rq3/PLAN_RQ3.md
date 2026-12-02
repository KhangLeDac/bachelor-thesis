# RQ3: mechanism of the gain — reset as an input channel?

**Question.** Is the RQ2 gain of an input-dependent reset due to better-matched forgetting, or does
$p_t = f(u_t)$ act as an additional input channel (the reset writes input-dependent populations)?

**Main test: $\varepsilon = 0$.** The input then enters *only* through the dissipation. Tested only for the
linear response
$$f_p(u) = p + a_{\max}\sqrt{3}\,u, \qquad u \sim \mathcal{U}(-1, 1), \qquad a_{\max}\sqrt{3} = \min(p, 1-p),$$
i.e. `linear` at frac $= \pm 1$ in `qrc/reset.py` ($a$ = std of $p_t$, $g = \sqrt3\,u$). $f_p$ spans the full
allowed ramp around the mean $p$; $p_t$ is uniform on $[p - a_{\max}\sqrt3,\ p + a_{\max}\sqrt3]$ and i.i.d.

---

## 0. Hyperparameters

| | |
|---|---|
| reservoir | $N = 6$, $J = 1$, $h_x = 0.5$, $h_z = 1$, $\tau = 2$, devices: seeds 0–9, input $u \sim \mathcal{U}(-1, 1)$ (input seed 0) |
| simulation | $M = 50000$, $T_\text{wash} = 1000$, `delays = (20, 10, 7)` |
| shots | $S \in \{10^2, 10^3, 10^4, 10^5, 10^6, \infty\}$ |
| encoding | $\varepsilon \in \{0, 0.1\}$ (0.1 = RQ1/RQ2 default) |

All comparisons are paired: same device, same input sequence, same $S$.

## 1. Baseline comparisons

For all $S$:

1. **At the RQ1 optimum.**
   $(S, \lambda^*_S, p^*_S)$ with $\varepsilon = 0.1$ **vs.** $(S, \lambda^*_S, f_{p^*_S}(u))$ with $\varepsilon = 0$.
   Same $(\lambda, \langle p\rangle)$ as RQ1, only the input channel is swapped (Hamiltonian → reset).
2. **Re-optimised at $\varepsilon = 0$.** Grid over $(\lambda, p)$ at $\varepsilon = 0$ with the dissipation
   $f_p(u)$ ($p$ = mean of $p_t$) → best $(\lambda'_S, p'_S)$ per $S$; then
   $(S, \lambda^*_S, p^*_S)$, $\varepsilon = 0.1$ **vs.** $(S, \lambda'_S, f_{p'_S}(u))$, $\varepsilon = 0$.
   - Use the RQ1 grid or a coarse subset of it (e.g. $\lambda \in \{0.2, 0.4, \ldots, 1\}$,
     $p \in \{0.05, 0.15, \ldots, 0.95\}$); if coarse, take $(\lambda^*_S, p^*_S)$ from the same subset
     of the RQ1 map, so both sides are optimised equally.
   - Needed especially for $S \le 10^3$: there $p^*_S = 0.95$, so the ramp is only $\pm 0.05$ and almost no
     input reaches the reservoir at $\varepsilon = 0$.

**Factorial view.** The four cells $\varepsilon \in \{0, 0.1\} \times \{p^*_S, f_{p^*_S}\}$ at
$(\lambda^*_S, p^*_S)$:

| | constant $p^*_S$ | $f_{p^*_S}(u)$ |
|---|---|---|
| $\varepsilon = 0.1$ | RQ1 / RQ2 frac $= 0$ (exists) | RQ2 `phaseA_linquad`, linear frac $= \pm 1$ (exists) |
| $\varepsilon = 0$ | $\approx 0$ (no input; one run as check) | **new** |

Only the $\varepsilon = 0$ row has to be run; the $\varepsilon = 0.1$ row is reused from `rq2/results/`
(same seeds, input sequence, $M$, delays — check the saved config).

## 2. Comparison metrics

1. $\Delta C$ (total, per degree), paired, mean $\pm$ sem over devices, sign test.
2. Linear memory function $m_d$.
3. Interaction (see §3, Q1)
   $$I = C(\varepsilon, f) - C(\varepsilon, p^*) - C(0, f), \qquad C(0, p^*) \approx 0.$$
4. Degree-2 split: diagonal targets $u_{t-k}^2$ vs cross targets $u_{t-k}u_{t-l}$, $k \ne l$
   (needs the per-target capacities, see §5).

## 3. Questions

1. **Can the reset carry the input on its own?** How large is $C(0, f)$ compared with $C(0.1, p^*)$
   (Hamiltonian encoding), and how do the channels combine in $I$?
   - $I \approx 0$: the two channels add → reset = independent extra input channel.
   - $I > 0$: synergy → the reset multiplies the stored information by $(1 - p_t(u_t))$, i.e. modulated
     forgetting creates products of current and past inputs.
   - $I < 0$: redundancy → both channels write the same information.
2. **Where does the capacity of the reset channel sit?** Degree split, $m_d$, diagonal vs cross terms of
   $C(0, f)$ vs $C(0.1, p^*)$ and vs the RQ2 gain $C(0.1, f) - C(0.1, p^*)$.
   - Extra channel → mostly degree 1 at short delays (like a larger $\varepsilon$).
   - Modulated forgetting → changed shape of $m_d$ and degree-2 cross terms involving the most recent input.
3. **(Optional, later) Can a stronger Hamiltonian encoding replace it?** Constant $p$ with larger
   $\varepsilon \in \{0.2, 0.5, 1\}$ (outline control), $(\lambda^*, p^*)$ re-optimised per $\varepsilon$, and
   the RQ2 gain $\Delta C(\varepsilon)$ of $f_{p^*}$: does it shrink as $\varepsilon$ grows?

The outline control "p driven by an independent random sequence" is **not** planned.

## 4. Points to keep in mind

1. **Bias of $\lambda^*_S$:** it was optimised for constant $p$ at $\varepsilon = 0.1$, so comparison 1 is
   biased against $f$ at $\varepsilon = 0$ → comparison 2 re-optimises $(\lambda, p)$.
2. **Delay 0 vanishes (input enters delayed).** Step order: $\sigma_t = U(u_t)\rho_{t-1}U^\dagger$, features
   read from $\sigma_t$, then measure and reset with $p_t = f(u_t)$. At $\varepsilon = 0$, $U$ does not depend on
   $u$, so $u_t$ first reaches the features at step $t+1$: every target containing $u_t$ has expected capacity 0.
   - The estimate is $\approx 0$ within noise, not exactly 0 (same for $C(0, p^*)$) → statistical sanity check.
   - Fairness: the $\varepsilon = 0$ reservoir cannot reach delay-0 targets at all; report $\Delta C$ also
     without delay-0 targets.
3. **Small ramp at small $S$:** $p^*_S = 0.95$ for $S \le 10^3$ → $p_t \in [0.9, 1]$; a null result there says
   little without comparison 2.
4. **Washout and truncation:** at $S = 10^6$ ($p^* = 0.25$) $p_t \in [0, 0.5]$, steps with $p_t \approx 0$ slow
   the washout → check the washout distance. With the input only in $p$, memory can be longer → check $m_{20}$
   and the capacity at the largest delay of each degree.
5. **$I$ is noisier than $\Delta C$** (three paired terms) → report sem and sign test per $S$.
6. **Grid optimum on the same devices** (argmax over the 10 seeds) is optimistic, for both sides equally if
   both use the same grid.

## 5. Changes in the qrc code

| priority | file | change | for |
|---|---|---|---|
| 1 |  `rq3/scan.py` | optional job-file key `eps` (default 0.1) → `replace(Params(), seed=seed, eps=eps)`; save `eps` in the npz. `Params.eps` already exists, $\varepsilon = 0$ is safe (no division, input still drawn from the input seed) | comparison 1 |
| 1 | `rq1/map.py` | optional keys `eps` (default 0.1), `shape`, `frac` (default constant) so the map can scan $(\lambda, p)$ with $f_p$; existing `map.toml` must still load | comparison 2 |
| 2 | scan script (no change in `qrc/ipc.py`) | save the per-target capacities $C$ (`ipc()` / `capacities()` already return them, `summarize` only collapses them) and the target table as `table_deg` (L,) and `table_delays` (L, 3, padded with −1); keep the `summarize` keys. Degree-2 diagonal / cross, delay-0 sum and capacity at the largest delay per degree are sums over $C$ in the analysis | metrics 4, points 2 and 5 |
| — | `rq3/analyze.py` (new) | group by `eps`; paired $\Delta C$, $I$ per device, degree split, $m_d$, degree-2 diagonal / cross, delay-0 sum, regression vs `phaseA_linquad` | metrics 3, 4 |

New script vs extending `rq2/scan.py`: a new `rq3/scan.py` avoids touching the saved-config check of the
existing RQ2 results.

**Tests:** $\varepsilon = 0$ → $H_1 = 0$ and $U$ independent of $u$; constant $p$ at $\varepsilon = 0$ →
features constant after washout; regression: $\varepsilon = 0.1$ job reproduces the RQ2 frac $= 0$ / RQ1 map
numbers exactly.

## 6. Timeline (subject to change)

1. Code changes, priority 1 (+ tests).
2. Baseline comparison 1 ($\varepsilon = 0$, linear frac $= \pm 1$ at $(\lambda^*_S, p^*_S)$, all $S$; one
   constant-$p$ check run).
3. Calculate $I$ (with the $\varepsilon = 0.1$ row from RQ2), degree split, $m_d$.
4. Grid at $\varepsilon = 0$ → $(\lambda'_S, p'_S)$, baseline comparison 2.
5. Per-target analysis (priority 2): diagonal vs cross terms.
6. Optional: larger $\varepsilon$ (Q3).
