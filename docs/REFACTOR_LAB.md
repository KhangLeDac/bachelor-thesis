# Refactor plan: shared experiment package `lab/`

Status: step (a) implemented (`lab/stats.py`, `lab/plots.py`, `lab/results.py` with legacy readers; analyses
use them; stdout and figures byte-identical). Steps (b)–(d) open. Branch `rq3-dissipative-encoding`.
Goal: one job runner and one set of analysis helpers for RQ1–RQ3, so that RQ3 comparison 2 (and later runs)
are pure TOML files. **No computed number may change.**

---

## 0. Decisions in one place

| topic | decision |
|---|---|
| name | keep `lab/` (short, no clash with stdlib or `qrc`, top level, so physics stays in `qrc/`). Rejected: `qrclab` (looks like part of `qrc`), `experiments` (long imports). |
| dependency direction | `qrc` ← `lab` ← `rq*/`, `examples/`. `lab` never imports `rq*`; `qrc` never imports `lab`. |
| job identity | one job = one **simulation** `(seed, eps, lam, p, reset spec)`; it is evaluated at a **list of S**. RQ1 map and RQ2/RQ3 scans become one job type. |
| point mode | `[[point]]` entries (S, lam, p) are grouped by `(lam, p)`: points with the same `(lam, p)` share one simulation (S = 1e2 and 1e3 at (1.0, 0.95) → 1/6 fewer jobs in RQ2/RQ3 configs). |
| constant baseline | no longer added implicitly: list `[[reset]] kind = "constant"` explicitly. `frac = 0` on a non-constant kind is rejected. |
| result file | one `.npz` per simulation with arrays over S, plus per-target `C (nS, L)` always. Schema version key `schema = 2`. |
| `out` | relative to the **repo root** (`out = "rq3/results/comparison2"`), not to the script folder (there is no per-RQ script any more). |
| config guard | strict on `[sim]`, `out`, `schema`; job axes may only grow, and only with `--extend` (history kept). Folders without `schema = 2` are refused (legacy folders are read-only). |
| legacy results | **adapter in `lab.results.load`** for the three old layouts (read-only); the old runners stay frozen (not wrappers) until the thesis is done. |
| RQ1 optimum search | **moves to `lab.stats`** (pushback): comparison 2 needs exactly the same argmax + bootstrap on the ε = 0 grid. |
| comparison 2 grid | **full RQ1 grid** (1900 jobs, ~2.3 h with 18 workers), not the coarse subset of PLAN_RQ3 §1.2: the coarse subset misses the RQ1 optima p* = 0.70, 0.80 and λ* = 0.7 (see §6). |

---

## 1. Module layout

```
lab/
  __init__.py      empty (must not import numpy: lab/run.py sets OMP_NUM_THREADS first)
  run.py           CLI: python -m lab.run --config <toml> [--workers N] [--dry-run] [--extend]
  spec.py          TOML -> validated, picklable dataclasses (ResetSpec, SimSpec, Job); expansion of both modes
  jobs.py          folder guard, done-check, process pool, progress/ETA, git commit
  evaluate.py      run_job: simulate once, evaluate all S, write one npz atomically
  results.py       load new + legacy npz -> Record list; grouping; per-target sums; grid arrays
  stats.py         sem, sign test, describe, paired linear contrasts, grid optimum + bootstrap, memory length
  plots.py         S labels, save helper, errorbar-vs-S, memory panels, stacked degree bars, gain vs x, (lam, p) maps
tests/
  test_lab_spec.py, test_lab_jobs.py, test_lab_evaluate.py, test_lab_results.py, test_lab_stats.py,
  test_lab_regression.py (slow, opt-in)
```

`spec.py` is split off from `jobs.py` (refinement of the proposal) so that tests and analysis scripts can expand
a config without importing the process-pool machinery.

### 1.1 `lab/spec.py`

```python
SCHEMA: int = 2
TOP_KEYS = {"schema", "out", "seeds", "eps", "sim", "grid", "point", "reset"}

@dataclass(frozen=True)
class SimSpec:
    """Settings shared by every job of a folder (guarded): M, T_wash, delays, input_seed, Params overrides."""
    M: int
    T_wash: int
    delays: tuple[int, ...]                      # (20, 10, 7)
    input_seed: int = 0
    params: tuple[tuple[str, float], ...] = ()   # optional overrides of Params fields except seed, eps (sorted)

    def model(self, seed: int, eps: float) -> Params:
        """Params(**overrides) with seed and eps set (dataclasses.replace(Params(), ...), as the old scripts)."""

@dataclass(frozen=True)
class ResetSpec:
    """One response shape at one strength; built into a Reset/LagReset only inside the worker."""
    kind: str                                    # "constant" | qrc.reset.SHAPES | qrc.reset.LAG_SHAPES
    name: str                                    # default = kind; unique per config
    frac: float                                  # 0.0 for constant, in [-1, 1] \ {0} otherwise
    shape: tuple[tuple[str, Any], ...] = ()      # sorted (key, value); lists converted to (nested) tuples

    def build(self, p: float) -> float | Reset | LagReset:
        """Constant -> float p (exactly the RQ1 code path); otherwise qrc.reset.response_from_fraction(kind, p, frac, **shape)."""
    def shape_dict(self) -> dict:
        """Shape parameters as plain dict with lists (for Reset and for the json string saved in the npz)."""

@dataclass(frozen=True)
class Job:
    """One simulation, evaluated at several S. Picklable (only builtins, tuples, frozen dataclasses)."""
    seed: int
    eps: float
    lam: float
    p: float                                     # mean reset strength <p_t> (= p0 of the old RQ2/RQ3 files)
    reset: ResetSpec
    shots: tuple[float, ...]                     # sorted ascending, inf last
    sim: SimSpec

    def filename(self) -> str:
        """'eps0.10_lam0.80_p0.70_linear_frac+1.00_seed3.npz' (shots not in the name)."""

@dataclass(frozen=True)
class Config:
    """Validated job file."""
    path: Path
    raw: dict                                    # parsed TOML (compared by the folder guard)
    out: Path                                    # absolute, ROOT / raw["out"]
    sim: SimSpec
    jobs: tuple[Job, ...]                        # expanded, deduplicated, seeds outermost

ROOT: Path                                       # repo root = Path(lab.__file__).resolve().parents[1]

def load_config(path: Path) -> Config:
    """Parse TOML, strict key check per table, expand jobs, validate (see rules below)."""
def parse_resets(tables: list[dict]) -> list[ResetSpec]:
    """[[reset]] tables -> one ResetSpec per (shape, frac); 'fracs' required unless kind = 'constant'."""
def expand_grid(seeds, eps, grid: dict, resets, sim) -> list[Job]:
    """Cartesian product seed x eps x lam x p x reset; every job gets all grid shots."""
def expand_points(seeds, eps, points: list[dict], resets, sim) -> list[Job]:
    """seed x eps x point x reset, then merge points with equal (lam, p): shots = sorted union."""
def check_buildable(cfg: Config) -> None:
    """Build every distinct (reset, p) once in the main process (fails before any worker starts)."""
```

Validation rules (all `ValueError` with the file name):
- exactly one of `[grid]` / `[[point]]`; unknown or missing keys in any table;
- `[grid]` needs `lams`, `ps`, `shots`; every `[[point]]` exactly `S`, `lam`, `p`; no repeated S within `[[point]]`;
- `seeds`, `eps`, `shots`, `fracs` non-empty without repeats; `delays` decreasing is *not* required (as now);
- reset names unique; `kind` known; `frac = 0` only for `constant`; `constant` must not have `fracs` or shape keys;
- file names unique over all jobs (catches `p = 0.125` vs `0.13` collisions from the `:.2f` format);
- `max(delays) < T_wash` (else `legendre_targets` would fail inside every worker).

Job order: `seed` outermost, then `eps`, then `(lam, p)` (grid order / point order), then reset order, then
`fracs` order. Same "complete devices first" behaviour as now.

### 1.2 `lab/jobs.py`

```python
def git_commit(root: Path = ROOT) -> str:
    """Short HEAD hash or 'unknown'."""
def prepare_folder(cfg: Config, extend: bool = False) -> None:
    """Create cfg.out; write/compare <out>/config.toml (guard semantics in §4.3)."""
def job_status(job: Job, out: Path) -> Literal["todo", "done", "partial"]:
    """'done' if the file exists and its saved shots contain job.shots; 'partial' if it exists with fewer shots."""
def pending(cfg: Config, extend: bool) -> list[Job]:
    """Jobs to run; 'partial' raises unless extend (then the job is rerun with the union of saved and requested shots)."""
def run_all(jobs: list[Job], out: Path, workers: int, commit: str) -> None:
    """ProcessPoolExecutor(workers).map(evaluate.run_job, ..., chunksize=1); progress every 2 %, ETA, total time."""
```

`lab/run.py`: sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` to `"1"` via `setdefault`
**before** any numpy import, parses `--config/--workers/--dry-run/--extend`, then
`load_config → check_buildable → prepare_folder → pending → print summary → run_all`. Workers inherit the
environment (fork on Linux). Same `--workers` default as now (`cpu_count - 2`).

### 1.3 `lab/evaluate.py`

```python
@dataclass
class Evaluation:
    """Capacities of one simulation at several S."""
    shots: np.ndarray        # (nS,)
    C: np.ndarray            # (nS, L) per-target capacity
    table: list[tuple[int, tuple[int, ...]]]
    total: np.ndarray        # (nS,)
    degree: np.ndarray       # (nS, D)
    memory: np.ndarray       # (nS, K), K = delays[0] + 1

def simulate_job(job: Job) -> tuple[Run, float | Reset | LagReset, list[str]]:
    """simulate(job.sim.model(seed, eps), lam, reset.build(p), M, T_wash, input_seed) with warnings recorded
    (catch_warnings around simulate only, exactly as the old scripts)."""
def evaluate(run: Run, delays: tuple[int, ...], shots: Sequence[float]) -> Evaluation:
    """legendre_targets once, then capacities(run.x, run.cov, Y, float(S)) and summarize for every S."""
def table_arrays(table) -> tuple[np.ndarray, np.ndarray]:
    """(degree (L,), delays (L, D) padded with -1); moved unchanged from rq3/scan.py."""
def result_arrays(job: Job, run: Run, f, ev: Evaluation, warnings: list[str], commit: str, seconds: float) -> dict[str, np.ndarray]:
    """Everything that goes into the npz (schema §3)."""
def write_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """np.savez to <stem>.tmp.npz, then os.replace."""
def run_job(args: tuple[Job, str, str]) -> tuple[str, float]:
    """Worker entry (module-level, picklable): (job, out dir as str, commit) -> (path, seconds)."""
```

Bit-identity notes (to be kept by the implementer):
- `capacities(..., gap=50)` default, `float(S)`, `summarize(C, table)` unchanged; `degree` built from
  `range(1, D+1)` (equals the old `(1, 2, 3)` for D = 3).
- Constant reset passes a **float** (RQ1 path). The old RQ2/RQ3 constant runs passed `Reset("constant", p0, 0)`;
  both give the same `p_seq` bit for bit (`clip(p0 + 0.0 * 0.0) = p0` in IEEE arithmetic). A unit test asserts
  `reset_sequence(p, u) == reset_sequence(Reset("constant", p, 0.0), u)` with `np.array_equal`.
- `Params` via `replace(Params(), seed=seed, eps=eps)`; RQ1/RQ2 never set eps, so their eps is the default
  0.1 — identical to an explicit `eps = 0.1`.

### 1.4 `lab/results.py`

```python
@dataclass(frozen=True)
class Record:
    """One (simulation, S): everything the analyses use. Legacy fields that were not saved are None / NaN."""
    seed: int; eps: float; lam: float; p: float; kind: str; name: str; frac: float; S: float
    a: float; a_max: float; p_mean: float; p_std: float
    total: float; degree: np.ndarray; memory: np.ndarray        # (D,), (K,)
    C: np.ndarray | None                                        # (L,)
    table_deg: np.ndarray | None; table_delays: np.ndarray | None
    delays: tuple[int, ...]
    x_std: np.ndarray | None                                    # (n,)
    washout: float; n_warn: int; layout: str; file: str         # layout in {"v2", "rq1", "rq2", "rq3"}
    # derived at load time (NaN if C is None):
    delay0: float; total_nd0: float; split: np.ndarray; edge: np.ndarray   # (4,), (D,)

def load(out: Path, defaults: dict | None = None) -> list[Record]:
    """All *.npz in out (skipping *.tmp.npz), any layout, one Record per (file, S). Uses <out>/config.toml for
    legacy defaults (delays, M) and eps = 0.1 for rq1/rq2 files."""
def detect_layout(keys: set[str]) -> str:
    """'v2' if 'schema'; 'rq3' if 'eps' and 'S'; 'rq2' if 'S'; 'rq1' if 'shots' and 'p'; else ValueError."""
def group(records: Iterable[Record], by: Sequence[str] = ("S", "name", "frac"), **where) -> dict[tuple, dict[int, Record]]:
    """{key: {seed: record}} after filtering on field == value (where); duplicates (same key, seed) raise."""
def select_points(records: Iterable[Record], points: Sequence[tuple[float, float, float]]) -> list[Record]:
    """Keep records whose (S, lam, p) is one of the baselines (point mode)."""
def target_sums(C: np.ndarray, deg: np.ndarray, dl: np.ndarray, delays: Sequence[int]) -> dict:
    """delay0, split (deg1, deg2 diag, deg2 cross, deg3), edge per degree; moved unchanged from rq3/analyze.py."""
def grid_array(records: Iterable[Record], field: str, lams, ps, seeds, shots, **where) -> np.ndarray:
    """(nlam, np, nseed, nS, *field_shape) with NaN for missing; replaces rq1/analyze.load."""
```

The legacy mapping (field ← old key):

| Record | v2 | rq1 map | rq2 | rq3 |
|---|---|---|---|---|
| S | `shots[i]` | `shots[i]` | `S` | `S` |
| p | `p` | `p` | `p0` | `p0` |
| eps | `eps` | 0.1 | 0.1 | `eps` |
| kind/name/frac | saved | constant/constant/0.0 | saved | saved |
| a, a_max, p_mean, p_std | saved | 0, 0, p, 0 | saved | saved |
| total/degree/memory | `[i]` | `[i]` | scalar/array | scalar/array |
| C, table | `C[i]`, saved | None | None | saved |
| delays | saved | config.toml | config.toml | saved |
| x_std | saved | None | None | saved |

### 1.5 `lab/stats.py`

```python
def sem(x: np.ndarray, axis: int = 0) -> np.ndarray | float:
    """std(ddof=1)/sqrt(n) along axis; NaN if n < 2 (identical to both current versions)."""
def sign_test(n_pos: int, n_neg: int) -> float:
    """Two-sided sign test, zeros left out; 10:0 -> 0.00195, 9:1 -> 0.0215, 8:2 -> 0.109."""
def describe(v: np.ndarray) -> dict:
    """n, mean, sem, n_pos, lo, hi, p_sign of per-device values (rq3 'stats')."""
def combine(cells: dict[tuple, dict[int, Record]], terms: Sequence[tuple[float, tuple]], field: str = "total") -> tuple[np.ndarray | None, list[int]]:
    """Paired linear contrast sum_i c_i field[cell_i] over the devices present in every cell (rq3 'combine')."""
def paired(cells, key: tuple, base: tuple, field: str = "total") -> dict | None:
    """rq2 'paired' keys (n, C, C_sem, C0, C0_sem, dC, dC_sem, n_pos, dC_min, dC_max, p_sign, deg, deg0) via combine."""
def paired_profile(cells, key: tuple, base: tuple, field: str = "memory") -> dict | None:
    """rq2 'memory_function' keys (n, m, m_sem, m0, m0_sem, dm, dm_sem)."""
def grid_optimum(mean: np.ndarray) -> tuple[int, int]:
    """Indices of the nan-argmax of a (nlam, np) map."""
def bootstrap_optimum(T: np.ndarray, lams: np.ndarray, ps: np.ndarray, s_idx: Sequence[int], n_boot: int,
                      rng: np.random.Generator) -> np.ndarray:
    """(n_boot, len(s_idx), 2) bootstrap (lam*, p*) over devices; T is (nlam, np, ndev, nS).
    Same draw order as rq1/analyze.py: one device resample per b, shared by all S."""
def memory_length(mem: np.ndarray, eps: float) -> np.ndarray:
    """Centroid of the memory function over delays with m_d > eps (moved from rq1/analyze.py)."""
```

`paired` must compute `d = 1*c_f + (-1)*c_0` starting from `0 +`, which is bit-identical to `c_f - c_0`
(negation and adding 0 are exact), so the RQ2 tables do not change.

### 1.6 `lab/plots.py`

```python
def fmt_S(S: float) -> str:
    """'1e+04' / 'inf' (file names and labels; rq2/rq3 file names stay as they are)."""
def save(fig: Figure, path: Path, title: str | None = None, dpi: int = 130) -> Path:
    """mkdir parents, suptitle, tight_layout, savefig, close, print 'saved ...'."""
def errorbar_vs_S(ax, shots: Sequence[float], mean: Sequence[float], err: Sequence[float], label: str, **kw) -> None:
    """Finite S on a log axis; the S = inf value is appended to the legend label."""
def memory_panels(ax, bx, curves: Sequence[tuple[str, np.ndarray, np.ndarray, dict]],
                  diffs: Sequence[tuple[np.ndarray, np.ndarray, dict]], crop_tol: float | None = 0.01) -> None:
    """Top: m_d curves with sem; bottom: paired differences; optional crop of the delay axis."""
def stacked_groups(ax, shots: Sequence[float], groups: Sequence[tuple[str, np.ndarray, str | None]],
                   parts: Sequence[str]) -> None:
    """Grouped stacked bars per S (degree split; vals (nS, len(parts)); one hatch per group) + legend."""
def gain_vs_x(ax, curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], xlabel: str, ylabel: str,
              ylim: tuple[float, float] | None = None) -> None:
    """Delta C vs a control (frac, p, ...), one errorbar line per curve, zero line."""
def grid_map(ax, data: np.ndarray, lams: Sequence[float], ps: Sequence[float], star: tuple[int, int] | None = None,
             title: str = "") -> AxesImage:
    """(nlam, np) imshow with RQ1 ticks and optional optimum star (rq1 maps.png, comparison 2 maps)."""
```

### 1.7 What stays RQ-specific

| file | keeps | uses from lab |
|---|---|---|
| `rq1/analyze.py` | checks text, optimum table, figure layouts (maps/optimum/ridge) | `results.load/grid_array`, `stats.grid_optimum/bootstrap_optimum/memory_length/sem`, `plots.grid_map/save` |
| `rq2/analyze.py` | best-frac selection, table format, 5 figure layouts | `results.load/group`, `stats.paired/paired_profile/sign_test`, `plots.*` |
| `rq2/legendre_map.py` | `grid_points`, heat-map panels | `results`, `stats.paired` (import from lab, not from `rq2.analyze`) |
| `rq2/plot_shapes.py`, `rq2/legendre_grid.py` | unchanged except imports | — |
| `rq3/analyze.py` | contrast definitions (swap, swap_nd0, gain, I), ε checks, mirror check, regression vs RQ2 | `results`, `stats.combine/describe`, `plots.*` |
| `rq3/analyze_grid.py` (new, step c) | comparison 2: argmax on the ε = 0 grid, paired swap vs RQ1 optimum, maps | everything above |

`rq3/map.py` (untracked, identical to `rq1/map.py`) is superseded by comparison 2 as a TOML; do not commit it.

---

## 2. TOML schema (schema 2)

Top level: `schema = 2`, `out` (repo-root relative), `seeds` (devices), `eps` (list).
Tables: `[sim]` (required), exactly one of `[grid]` / `[[point]]`, one or more `[[reset]]`.

| key | where | type | meaning |
|---|---|---|---|
| `M`, `T_wash` | `[sim]` | int | samples, washout |
| `delays` | `[sim]` | list[int] | max delay per degree |
| `input_seed` | `[sim]` | int, default 0 | input sequence (paired across all jobs) |
| `[sim.params]` | `[sim]` | table, optional | overrides of `Params` (n, J, h_x, h_z, tau) — not used now |
| `lams`, `ps`, `shots` | `[grid]` | lists | cartesian product; every job evaluates all `shots` |
| `S`, `lam`, `p` | `[[point]]` | scalars | one baseline per S |
| `kind` | `[[reset]]` | str | `constant`, `linear`, `magnitude`, `quadratic`, `sigmoid`, `legendre`, `legendre_lag`, `delta`, `abs_delta` |
| `name` | `[[reset]]` | str, default kind | label in file names and analyses |
| `fracs` | `[[reset]]` | list[float] | a = frac · a_max(sign); required unless constant; 0 not allowed |
| shape keys | `[[reset]]` | per kind | `coefs`, `k`/`u0`, `terms` (passed to `response_from_fraction`) |

`p` is always the mean reset strength `<p_t>` (grid value or baseline value) and is the `p0` of the response.

### 2.1 RQ1 map equivalent (`rq1/configs/map_v2.toml`, not to be run; regression only)

```toml
# RQ1 baseline in schema 2: total IPC over (lam, p) at several S, 10 devices.
# Jobs: 10 seeds x 1 eps x 10 lams x 19 ps x 1 reset = 1900 (as rq1/configs/map.toml)
schema = 2
out    = "rq1/results/map_v2"
seeds  = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
eps    = [0.1]

[sim]
M          = 50000
T_wash     = 1000
delays     = [20, 10, 7]
input_seed = 0

[grid]
lams  = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
ps    = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
         0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
shots = [1e2, 1e3, 1e4, 1e5, 1e6, inf]

[[reset]]
kind = "constant"
```

### 2.2 RQ3 comparison 1 equivalent (`rq3/configs/comparison1_v2.toml`, regression only)

```toml
# RQ3 comparison 1 in schema 2. Points with equal (lam, p) share a simulation (S = 1e2, 1e3).
# Jobs: 10 seeds x 2 eps x 5 distinct (lam, p) x (1 constant + 2 linear fracs) = 300 (old layout: 360 files)
schema = 2
out    = "rq3/results/comparison1_v2"
seeds  = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
eps    = [0.0, 0.1]

[sim]
M      = 50000
T_wash = 1000
delays = [20, 10, 7]

[[point]]
S = 1e2
lam = 1.0
p = 0.95

[[point]]
S = 1e3
lam = 1.0
p = 0.95

[[point]]
S = 1e4
lam = 1.0
p = 0.80

[[point]]
S = 1e5
lam = 0.8
p = 0.70

[[point]]
S = 1e6
lam = 0.4
p = 0.25

[[point]]
S = inf
lam = 0.7
p = 0.85

[[reset]]
kind = "constant"

[[reset]]
kind  = "linear"          # p = p + a sqrt(3) u
fracs = [-1.0, 1.0]
```

Note: in point mode the file at (1.0, 0.95) contains S = 1e2 and 1e3; `results.load` yields one record per S,
so the analyses see exactly the old (S, name, frac, seed) cells. `select_points` drops nothing here, but is
needed if a grid-mode folder is analysed against baselines.

### 2.3 RQ3 comparison 2 (`rq3/configs/comparison2.toml`, first pure-config run)

```toml
# RQ3 comparison 2: input only through the reset (eps = 0), f_p(u) = p + a_max sqrt(3) u (linear, frac = +1),
# re-optimised over the full RQ1 (lam, p) grid. Reference: RQ1 map (eps = 0.1, constant p), same seeds,
# input seed, M, delays -> paired. (lam'_S, p'_S) = argmax of the mean over devices per S (lab.stats).
# Jobs: 10 seeds x 1 eps x 10 lams x 19 ps x 1 reset = 1900
# Runtime: ~2.3 h with 18 workers (RQ1 map measured: 137.8 min, ~78 s per job, all 6 S per job)
schema = 2
out    = "rq3/results/comparison2"
seeds  = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
eps    = [0.0]

[sim]
M      = 50000
T_wash = 1000
delays = [20, 10, 7]

[grid]
lams  = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
ps    = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
         0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
shots = [1e2, 1e3, 1e4, 1e5, 1e6, inf]

[[reset]]
kind  = "linear"
fracs = [1.0]             # full ramp: p_t uniform on [p - min(p, 1-p), p + min(p, 1-p)]
```

Optional add-on (decide before running, cheap): a second `[[reset]] kind = "constant"` gives the ε = 0
constant check on the whole grid (+1900 jobs, doubles the runtime) — **not recommended**; comparison 1 already
has the check at the six optima.

Why the full grid (pushback on PLAN_RQ3 §1.2): the coarse subset λ ∈ {0.2, …, 1}, p ∈ {0.05, 0.15, …, 0.95}
does not contain p* = 0.80 (S = 1e4), p* = 0.70 (S = 1e5) or λ* = 0.7 (S = ∞). The plan's fallback (take the RQ1
reference from the same subset) would compare against a *different*, weaker RQ1 baseline than comparisons 1
and RQ2. 2.3 h is affordable. A coarse first pass (5 × 10 × 10 = 500 jobs, ~37 min) is possible as a pilot into
a separate `out`, but the final numbers should come from the full grid.

---

## 3. Result file schema (schema 2)

One file `<out>/eps{eps:.2f}_lam{lam:.2f}_p{p:.2f}_{name}_frac{frac:+.2f}_seed{seed}.npz` per simulation.
nS = number of shots of the job, D = len(delays), K = delays[0] + 1, L = number of targets (207 for (20, 10, 7)),
n = number of spins.

| key | shape / dtype | content |
|---|---|---|
| `schema` | () int | 2 |
| `seed`, `eps`, `lam`, `p` | () | job coordinates (`p` = mean reset strength) |
| `kind`, `name` | () str | reset kind, label |
| `shape` | () str | `json.dumps(shape_dict, sort_keys=True)` (legacy: `str(dict)`) |
| `frac`, `a`, `a_max` | () float | strength; `a_max` for the sign of frac (0 for constant) |
| `p_mean`, `p_std` | () float | of `p_seq[T_wash:]` |
| `shots` | (nS,) float | evaluated S (inf allowed) |
| `total` | (nS,) | `summarize` total |
| `degree` | (nS, D) | per degree |
| `memory` | (nS, K) | degree-1 capacity per delay |
| `C` | (nS, L) | per-target capacities |
| `table_deg`, `table_delays` | (L,), (L, D) int | target table, delays padded with −1 |
| `delays` | (D,) int | |
| `x_std` | (n,) | std of every feature over time |
| `washout` | () float | trace distance after the washout |
| `M`, `T_wash`, `input_seed` | () int | |
| `params` | () str | json of the full `Params` (provenance) |
| `warnings` | (W,) str | warnings of `simulate` |
| `commit`, `seconds` | () str, float | provenance |

Size ≈ 12 kB per file (C dominates): 1900 files ≈ 23 MB.

---

## 4. Legacy handling

### 4.1 Results (read-only adapter)
`lab.results.load` reads `rq1/results/map`, all `rq2/results/*`, `rq3/results/comparison1` through the mapping
in §1.4. Unknown layouts (e.g. `rq1/results/rq1_memory/curves.npz`) are skipped with one warning per folder.
This is needed anyway: comparison 2 pairs new ε = 0 files with the legacy RQ1 map, RQ3 pairs with RQ2.

### 4.2 Old runners
`rq1/map.py`, `rq2/scan.py`, `rq3/scan.py` stay **frozen** (docstring: "legacy runner for the existing result
folders; new runs: `python -m lab.run`"). Reasons: their configs are old-schema and their folders old-layout;
turning them into wrappers would either write a new layout into an old folder (mixed folders) or need a schema
converter that is used for nothing new. They are also the reference implementation for the fast equivalence
tests (§5.1). Delete only after the thesis numbers are final (optional step d).

### 4.3 Folder guard semantics (new runner)
- `<out>/config.toml` absent → copy the job file.
- present but no `schema = 2` → refuse ("legacy folder, read with lab.results only").
- `schema`, `out`, `[sim]` differ → refuse (all results in a folder share M, T_wash, delays, input seed, Params).
- only job axes differ (`seeds`, `eps`, `[grid]`, `[[point]]`, `[[reset]]`) → refuse unless `--extend`; with
  `--extend`: the old copy is renamed `config.<YYYYmmdd-HHMMSS>.toml`, the new one becomes `config.toml`.
  Jobs whose file exists with fewer shots are rerun with the union (atomic overwrite).
- Comparison is on the parsed dicts (TOML `inf` compares equal); comments do not matter.
This replaces the current "any change is refused" rule, which was already bypassed by hand when S = ∞ was added
to `phaseB_delta`.

---

## 5. Tests

### 5.1 Fast tests (default `pytest`, < 1 min total)
Small simulations (M = 2000, T_wash = 300, delays = (5, 3, 2)).
- `test_lab_spec.py`: strict key check per table; both modes; `inf` in shots/S; job counts (grid: product;
  points: merge of equal (lam, p), S union sorted with inf last); seeds outermost; `frac = 0` on non-constant
  rejected; duplicate names / file names rejected; `pickle.dumps(job)` round trip; `ResetSpec.build` for every
  kind incl. `legendre` (coefs), `legendre_lag` (nested `terms` → tuples → still accepted by `LagReset`).
- `test_lab_jobs.py`: guard cases of §4.3 on a tmp folder; done/partial detection from saved `shots`; no
  `.tmp.npz` left after `write_atomic`; `--dry-run` runs nothing.
- `test_lab_evaluate.py`:
  - **equivalence with the old runners** (the core regression, environment independent): call
    `rq1.map.run_job`, `rq2.scan.run_job`, `rq3.scan.run_job` with small configs into `tmp_path`, and
    `lab.evaluate.run_job` for the same settings; `np.array_equal` on `total`, `degree`, `memory`, `washout`,
    `p_mean`, `p_std`, `a`, `a_max`, and on `C`, `table_*`, `x_std` for rq3;
  - merged S: one lab job with shots (1e2, 1e3) equals two old RQ2 jobs and the old RQ1 job at those S;
  - constant float vs `Reset("constant")`: identical `p_seq`;
  - `C[i].sum() == total[i]` (same summation as `summarize`), shapes of every key in §3.
- `test_lab_results.py`: `load` on files written by the three old runners and by lab (from the tests above)
  gives equal Records for the shared fields; `target_sums` on a hand-made table (delay-0, diag/cross, edge);
  `group` raises on duplicates; `grid_array` NaN for missing.
- `test_lab_stats.py`: `sign_test` (10:0, 9:1, 8:2, 0:0 → NaN); `sem` n = 1 → NaN; `combine` uses the seed
  intersection; `paired` equals a hand computation bit for bit; `bootstrap_optimum` equals the inline loop of the
  current `rq1/analyze.py` for a fixed rng.

### 5.2 Slow regression against archived results (`tests/test_lab_regression.py`, opt-in)
Marked `@pytest.mark.slow`, run with `uv run pytest -m slow` (register the marker in `pyproject.toml`, add
`addopts = "-m 'not slow'"`); each case is skipped if its archived file is missing (results are git-ignored).
Full settings (M = 50000, T_wash = 1000, delays (20, 10, 7), input seed 0, Params defaults), ~80 s per case,
run in parallel with 4 processes → ~2 min.

| case | lab job | archived file(s) | compare (exact, `np.array_equal`) |
|---|---|---|---|
| RQ1 map | eps 0.1, lam 0.8, p 0.70, constant, seed 3, all 6 S | `rq1/results/map/lam0.80_p0.70_seed3.npz` | total (6,), degree (6, 3), memory (6, 21), washout |
| RQ2 phaseA_linquad | eps 0.1, lam 1.0, p 0.80, quadratic frac −0.50, seed 3, S = 1e4 | `rq2/results/phaseA_linquad/S1e+04_quadratic_frac-0.50_seed3.npz` | total, degree, memory, washout, a, a_max, p_mean, p_std |
| RQ3 comparison1 | eps 0.0, lam 0.4, p 0.25, linear frac +1, seed 3, S = 1e6 | `rq3/results/comparison1/eps0.00_S1e+06_linear_frac+1.00_seed3.npz` | as RQ2 + C (207,), table_deg, table_delays, x_std |
| merged S | eps 0.1, lam 1.0, p 0.95, constant, seed 0, S = (1e2, 1e3) | `rq2/results/phaseA_linquad/S1e+02_constant_frac+0.00_seed0.npz`, `..._S1e+03_...`, `rq1/results/map/lam1.00_p0.95_seed0.npz` | total, degree, memory at both S |

If a case fails: run the old runner for the same job now. Old == archived but lab ≠ archived → refactor bug.
Old ≠ archived → environment drift (numpy/BLAS version since the archive), not caused by the refactor; then
report max |Δ| and rely on §5.1 (old vs new code in the same environment), which is the binding test.

### 5.3 Analysis regression (step a)
Before touching any analyze script, capture stdout at the current commit into the scratchpad:
`rq1/analyze.py --config rq1/configs/map.toml`, `rq2/analyze.py` for all 5 configs, `rq2/legendre_map.py`,
`rq3/analyze.py --config rq3/configs/comparison1.toml`. After the change the stdout must be **byte-identical**
(`diff`). Figures: same file names; visual check of one figure per script (labels may differ cosmetically, see
§7).

---

## 6. Migration steps (small commits)

### (a) `lab.stats`, `lab.plots`, `lab.results` (legacy readers only); analyses import them
Files: `lab/__init__.py`, `lab/stats.py`, `lab/plots.py`, `lab/results.py` (load with rq1/rq2/rq3 layouts,
group, target_sums, grid_array), `rq1/analyze.py`, `rq2/analyze.py`, `rq2/legendre_map.py`,
`rq2/plot_shapes.py`, `rq3/analyze.py`, `pyproject.toml` (`packages = ["qrc", "lab"]`), `tests/test_lab_stats.py`,
`tests/test_lab_results.py` (synthetic legacy npz written in the test, no old runner needed yet).
Verify: §5.3 diff empty; `uv run pytest`; `uv run python -c "import lab"` from `/tmp`-independent cwd (e.g. `rq2/`).
Commits: `Lab: stats and plots helpers` → `Lab: results loader with legacy layouts` → `RQ1-3: analyses use lab`.
Effort: 4–5 h (most of it rewriting the three analyze scripts without changing their output).

### (b) `lab.spec`, `lab.jobs`, `lab.evaluate`, `lab.run` + regression
Files: `lab/spec.py`, `lab/jobs.py`, `lab/evaluate.py`, `lab/run.py`, `lab/results.py` (v2 layout),
`tests/test_lab_spec.py`, `tests/test_lab_jobs.py`, `tests/test_lab_evaluate.py`, `tests/test_lab_regression.py`,
`pyproject.toml` (slow marker), `rq1/configs/map_v2.toml`, `rq3/configs/comparison1_v2.toml` (dry-run only).
Verify: `uv run pytest` (fast, incl. old-vs-new equivalence); `uv run pytest -m slow` (4 archived cases exact);
`python -m lab.run --config rq1/configs/map_v2.toml --dry-run` prints 1900 jobs,
`... comparison1_v2.toml --dry-run` prints 300; one real job of comparison1_v2 into a scratch `out` and
`rq3/analyze.py` reads it.
Commits: `Lab: job spec and TOML schema` → `Lab: evaluate and job runner` → `Lab: regression tests`.
Effort: 5–7 h + ~5 min CPU.

### (c) Comparison 2 as the first pure-config run
Files: `rq3/configs/comparison2.toml`, `rq3/analyze_grid.py` (new, RQ-specific: maps of C(0, f_p) per S,
(λ'_S, p'_S) with bootstrap, paired swap C(0, f_{p'}; λ') − C(0.1, p*; λ*) per device with the RQ1 map as
reference, also without delay-0 targets, degree split diag/cross, m_d, washout and truncation checks on the grid).
Verify: dry-run 1900; after the run, at the six RQ1 optima the comparison-2 files reproduce the comparison-1
ε = 0 linear frac +1 numbers exactly (same simulation, cross-check of layout + grouping); C(0, f) at delay 0 ≈ 0.
Commits: `RQ3: comparison 2 job file` → `RQ3: analyze_grid.py for comparison 2`; then docs.
Effort: 0.5 h config + 2.3 h CPU + 3–4 h analysis script.

### (d) Optional: retire the old runners
Files: `rq1/map.py`, `rq2/scan.py`, `rq3/scan.py` (docstring → legacy, or delete after the thesis numbers are
final), equivalence tests in `test_lab_evaluate.py` then switch to the archived-file tests only.
Verify: `pytest` still green. Effort: 0.5–1 h.

### Docs (after b and after c, via the docs-updater agent)
`README.md` (code map: add `lab/*`; runtime note: `python -m lab.run`), `rq3/PLAN_RQ3.md` (§1.2 full grid, §5
table now done by lab), `rq3/COMPARISON_1.md` (pointer), `rq2/PLAN_RQ2.md`/`PHASE_*.md` (runner is legacy),
`CLAUDE.md` (lab layer in the layer list), regenerate the graphify graph (it still lists `rq2/compare.py`).

Total effort: ~13–17 h of work + ~2.5 h CPU.

---

## 7. Risks

1. **Bit identity.** Anything that changes the call sequence (e.g. passing `gap`, evaluating `capacities` on a
   copy with different memory layout, multithreaded BLAS in a worker) can change the last bits. Mitigation: keep
   the exact calls of §1.3, set the BLAS variables in `lab/run.py` and in `tests/conftest.py` (already done there),
   old-vs-new equivalence tests in the same environment.
2. **Environment drift vs archive.** numpy/BLAS updates since the archived runs can break exact equality with
   the archived npz without any refactor bug; §5.2 tells the two apart. Do not `uv lock --upgrade` during the
   refactor.
3. **Bootstrap / selection numbers.** Moving the RQ1 bootstrap must keep the rng draw order (§1.5), otherwise
   the RQ1 optimum spread changes. Covered by a unit test and the §5.3 stdout diff.
4. **Config guard on old folders.** The new runner must never write into an old folder (mixed layouts, guard
   comparing old-schema dicts). Mitigation: refuse folders without `schema = 2`; new `out` names (`*_v2`).
5. **Label/format drift in figures.** Unifying `label_S` changes RQ1 labels from `S = 1e4` to `S = 1e+04`;
   cosmetic only, file names unchanged. Accept or keep per-script label functions.
6. **Point-mode merging hides S in file names.** Analyses must go through `results.load` (one record per S),
   never parse file names. `select_points` covers the grid-vs-baseline case.
7. **Comparison 2 physics risks.** (i) Washout: at p = 0.05 the ramp is p_t ∈ [0, 0.1] and p_t ≈ 0 steps slow
   the contraction; at ε = 0 the unitary is input independent, so the washout only depends on (λ, p_t): check the
   `washout` field over the grid, rerun failing points with larger T_wash into a separate folder (T_wash is
   guarded). (ii) Truncation: with input only in the reset, memory can exceed delay 20 / 10 / 7 at small (λ, p);
   the summed capacity is then a lower bound and the argmax is biased toward larger p. Check `memory[:, -1]`
   and `edge` per grid point; flag optima next to points with m_20 > 0.01. (iii) Delay-0 targets vanish at
   ε = 0: report swap also without them (`total_nd0`). (iv) Grid argmax on the same 10 devices is optimistic
   on both sides equally (same grid).
8. **Noise of ΔC vs device spread.** Unchanged by the refactor; the paired statistics move as-is (sem over
   devices, sign test). The interaction I stays noisier (three paired terms).
9. **Scope creep.** For comparison 2 alone, the minimum is ~30 lines in `rq1/map.py` (PLAN_RQ3 §5). The refactor
   pays off only if further runs follow (RQ3 Q3 larger ε, robustness checks) and for code quality in the thesis.
   Timebox (a)+(b) to ~2 days; if the regression in (b) is not green by then, run comparison 2 with the minimal
   change and continue the refactor later. Out of scope: new reset shapes, trajectory/circuit code, changes in
   `qrc/`, a results database, pandas.
10. **Packaging.** `qrc/__init__ .py` has a space in its name (so `qrc` is a namespace package); `lab` must get
    a proper `lab/__init__.py`, and `pyproject.toml` must list `lab`, otherwise imports from `rq*/` depend on the
    working directory. Fixing the `qrc` file name is a separate one-line commit (it changes no number).
