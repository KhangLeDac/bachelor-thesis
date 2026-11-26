"""Input-dependent reset strength p_t = f(u_t) (RQ2).

Every response function has the form

    f(u) = p0 + a * g(u),        <g> = 0,  <g^2> = 1   for u ~ U(-1, 1),

where g is a fixed *shape* and a the *strength*. Because g has zero mean, the average reset strength is
<p_t> = p0 for every a (fair comparison with the constant baseline p0), and because g has unit variance,
a is the standard deviation of p_t, so strengths of different shapes are directly comparable.
For legendre, only the direction of `coefs` (c_1, c_2, ...) matters; the absolute coefficients of
p - p0 in the basis e_n are b_n = a c_n / |c|.

Shapes (raw shape h, centred and normalised numerically to g):
    linear      h = u                                   odd: reset depends on the sign of u
    magnitude   h = |u|                                 even: reset depends on the size of u
    quadratic   h = u^2                                 even, smooth
    sigmoid     h = 1 / (1 + exp(-k (|u| - u0)))        even, switch at |u| = u0 (parameters k, u0)
    legendre    h = sum_n c_n e_n(u)                    general, e_n = sqrt(2n+1) P_n (direction c_1, c_2, ...)

f must stay in [0, 1] on [-1, 1]. ``a_max`` gives the largest allowed |a| for each sign, and
``Reset.from_fraction`` picks a = frac * a_max, so frac in [-1, 1] is always valid.
``Reset`` objects are plain Python objects and can be sent to worker processes (unlike lambdas).

Phase B (reset with input memory): ``LagReset`` with shapes legendre_lag (products of e_n of u_t, u_t-1, ...),
delta (u_t - u_t-1) and abs_delta (|u_t - u_t-1|); it is called with the whole input sequence and builds
the lags itself, so ``qrc.reservoir`` needs no change. ``response_from_fraction`` picks the class by kind.
"""

import numpy as np
from numpy.polynomial import legendre

SHAPES = ("constant", "linear", "magnitude", "quadratic", "sigmoid", "legendre")

# Gauss-Legendre nodes on [-1, 0] and [0, 1] separately: exact for polynomials and |u| (kink at 0)
_X, _W = legendre.leggauss(200)
_NODES = np.concatenate([(_X - 1) / 2, (_X + 1) / 2])
_WEIGHTS = np.concatenate([_W, _W]) / 4          # /2 for the half intervals, /2 for the density of U(-1, 1)
_GRID = np.linspace(-1.0, 1.0, 20001)             # for min / max of g


def _raw_shape(kind: str, u: np.ndarray, shape: dict) -> np.ndarray:
    """Raw shape h(u) before centring and normalising."""
    u = np.asarray(u, dtype=float)
    if kind == "linear":
        return u
    if kind == "magnitude":
        return np.abs(u)
    if kind == "quadratic":
        return u**2
    if kind == "sigmoid":
        return 1.0 / (1.0 + np.exp(-shape["k"] * (np.abs(u) - shape["u0"])))
    if kind == "legendre":
        c = np.asarray(shape["coefs"], dtype=float)                  # direction c_1, c_2, ... (no constant term)
        coef = np.concatenate([[0.0], c * np.sqrt(2 * np.arange(1, len(c) + 1) + 1)])
        return legendre.legval(u, coef)
    raise ValueError(f"unknown shape {kind!r}; known: {SHAPES}")


_SHAPE_KEYS = {"constant": set(), "linear": set(), "magnitude": set(), "quadratic": set(),
               "sigmoid": {"k", "u0"}, "legendre": {"coefs"}}


class Reset:
    """Response function f(u) = p0 + a g(u) with <g> = 0 and <g^2> = 1 for u ~ U(-1, 1)."""

    def __init__(self, kind: str, p0: float, a: float = 0.0, **shape):
        if kind not in _SHAPE_KEYS:
            raise ValueError(f"unknown shape {kind!r}; known: {SHAPES}")
        if set(shape) != _SHAPE_KEYS[kind]:
            raise ValueError(f"shape {kind!r} needs parameters {sorted(_SHAPE_KEYS[kind])}, got {sorted(shape)}")
        self.kind, self.p0, self.a, self.shape = kind, float(p0), float(a), dict(shape)
        if kind == "constant":
            self.mean, self.std = 0.0, 1.0
        else:
            h = _raw_shape(kind, _NODES, self.shape)
            self.mean = float(_WEIGHTS @ h)
            self.std = float(np.sqrt(_WEIGHTS @ (h - self.mean) ** 2))
            if self.std < 1e-12:
                raise ValueError(f"shape {kind!r} with {self.shape} is constant on [-1, 1]")
        lo, hi = self.p_range()
        if lo < -1e-12 or hi > 1 + 1e-12:
            raise ValueError(f"{self.describe()} leaves [0, 1]: p in [{lo:.4f}, {hi:.4f}]; "
                             f"allowed a in [-{self.a_max(-1):.4f}, {self.a_max(+1):.4f}]")

    def g(self, u) -> np.ndarray:
        """Normalised shape g(u): zero mean and unit variance for u ~ U(-1, 1)."""
        if self.kind == "constant":
            return np.zeros_like(np.asarray(u, dtype=float))
        return (_raw_shape(self.kind, u, self.shape) - self.mean) / self.std

    def __call__(self, u) -> np.ndarray:
        """p = f(u) = p0 + a g(u), clipped against rounding errors only (the range is checked in __init__)."""
        return np.clip(self.p0 + self.a * self.g(u), 0.0, 1.0)

    def a_max(self, sign: int = +1) -> float:
        """Largest |a| with the given sign of a such that p0 + a g(u) stays in [0, 1] on [-1, 1]."""
        if self.kind == "constant":
            return 0.0
        g = self.g(_GRID)
        up, down = (g.max(), -g.min()) if sign > 0 else (-g.min(), g.max())   # how far a g goes up / down
        return float(min((1 - self.p0) / up, self.p0 / down))

    @classmethod
    def from_fraction(cls, kind: str, p0: float, frac: float, **shape) -> "Reset":
        """a = frac * a_max(sign of frac): frac = +-1 uses the full allowed range, frac = 0 is the constant p0."""
        if not -1.0 <= frac <= 1.0:
            raise ValueError(f"frac must be in [-1, 1], got {frac}")
        probe = cls(kind, p0, 0.0, **shape)
        a = frac * probe.a_max(+1 if frac >= 0 else -1)
        return cls(kind, p0, a * (1 - 1e-12), **shape)          # stay inside [0, 1] despite rounding

    def p_range(self) -> tuple[float, float]:
        """(min, max) of p0 + a g(u) on [-1, 1] (unclipped)."""
        p = self.p0 + self.a * self.g(_GRID)
        return float(p.min()), float(p.max())

    def describe(self) -> str:
        extra = "".join(f", {k}={v}" for k, v in self.shape.items())
        return f"{self.kind}(p0={self.p0:g}, a={self.a:.4g}{extra})"

    def __repr__(self) -> str:
        return f"Reset<{self.describe()}>"


# ---------------------------------------------------------------------------------------------------------
# RQ2 phase B: reset with input memory, p_t = f(u_t, u_{t-1}, ..., u_{t-d})
# ---------------------------------------------------------------------------------------------------------

LAG_SHAPES = ("legendre_lag", "delta", "abs_delta")
_LAG_KEYS = {"legendre_lag": {"terms"}, "delta": set(), "abs_delta": set()}
_LAG_GRID_POINTS = 4_000_000          # total grid points on [-1, 1]^(d+1) for min / max of g


def _e(n: int, x: np.ndarray) -> np.ndarray:
    """Normalised Legendre polynomial e_n(x) = sqrt(2n+1) P_n(x), orthonormal for x ~ U(-1, 1)."""
    if n == 0:
        return np.ones_like(x)
    return np.sqrt(2 * n + 1) * legendre.legval(x, np.eye(n + 1)[n])


def _parse_terms(terms) -> list[tuple[tuple[int, ...], float]]:
    """Job-file terms [[[n_0, n_1, ...], c], ...] -> [((n_0, n_1, ...), c), ...], checked."""
    out, seen = [], set()
    for term in terms:
        n, c = term
        n = tuple(int(k) for k in n)
        if any(k < 0 for k in n) or not any(n):
            raise ValueError(f"term {term}: degrees must be >= 0 and not all 0 (constant term not allowed)")
        if n in seen:
            raise ValueError(f"term {term}: multi-index {list(n)} appears twice")
        seen.add(n)
        out.append((n, float(c)))
    if not out or len({len(n) for n, _ in out}) != 1:
        raise ValueError(f"terms {terms}: need at least one term, all multi-indices of the same length")
    return out


class LagReset:
    """Reset with input memory: p_t = p0 + a g(u_t, u_{t-1}, ..., u_{t-d}), <g> = 0, <g^2> = 1.

    Shapes (normalised analytically for i.i.d. u ~ U(-1, 1)):
        legendre_lag  g = sum_n c_n prod_k e_{n_k}(u_{t-k}) / |c|      terms = [[[n_0, ..., n_d], c_n], ...]
                      (n_k = Legendre degree of u_{t-k}; e.g. [[[1, 0], 1], [[0, 1], -1]] is Delta u)
        delta         g = (u_t - u_{t-1}) / sqrt(2/3)                     signed change (degree 1)
        abs_delta     g = (|u_t - u_{t-1}| - 2/3) / sqrt(2/9)             size of the change (mostly degree 2)

    Two call modes:
        f(u)          u = input sequence (T,): builds the lags (u_{-1}, ..., u_{-d} := 0, inside the washout)
                      and returns p_t (T,). This is what ``qrc.reservoir.reset_sequence`` calls.
        g_points(U)   U = points (..., d+1) in [-1, 1]^(d+1), columns (u_t, u_{t-1}, ..., u_{t-d}).
    Same interface as ``Reset`` otherwise (a_max, from_fraction, p_range, describe); picklable.
    """

    def __init__(self, kind: str, p0: float, a: float = 0.0, **shape):
        if kind not in _LAG_KEYS:
            raise ValueError(f"unknown shape {kind!r}; known: {LAG_SHAPES}")
        if set(shape) != _LAG_KEYS[kind]:
            raise ValueError(f"shape {kind!r} needs parameters {sorted(_LAG_KEYS[kind])}, got {sorted(shape)}")
        self.kind, self.p0, self.a, self.shape = kind, float(p0), float(a), dict(shape)
        if kind == "legendre_lag":
            self._terms = _parse_terms(shape["terms"])
            self.depth = len(self._terms[0][0]) - 1
            self._norm = float(np.sqrt(sum(c * c for _, c in self._terms)))
            if self._norm < 1e-12:
                raise ValueError(f"terms {shape['terms']}: all coefficients are 0")
        else:
            self.depth = 1
        self._gmin, self._gmax = self._extremes()
        lo, hi = self.p_range()
        if lo < -1e-12 or hi > 1 + 1e-12:
            raise ValueError(f"{self.describe()} leaves [0, 1]: p in [{lo:.4f}, {hi:.4f}]; "
                             f"allowed a in [-{self.a_max(-1):.4f}, {self.a_max(+1):.4f}]")

    def g_points(self, U) -> np.ndarray:
        """Normalised shape at points U (..., d+1) with columns (u_t, u_{t-1}, ..., u_{t-d})."""
        U = np.asarray(U, dtype=float)
        if U.shape[-1] != self.depth + 1:
            raise ValueError(f"points need {self.depth + 1} columns (u_t, ..., u_t-{self.depth}), got {U.shape}")
        if self.kind == "delta":
            return (U[..., 0] - U[..., 1]) / np.sqrt(2 / 3)
        if self.kind == "abs_delta":
            return (np.abs(U[..., 0] - U[..., 1]) - 2 / 3) / np.sqrt(2 / 9)
        g = np.zeros(U.shape[:-1])
        for n, c in self._terms:
            term = np.full(U.shape[:-1], c)
            for k, nk in enumerate(n):
                if nk:
                    term = term * _e(nk, U[..., k])
            g = g + term
        return g / self._norm

    def lags(self, u) -> np.ndarray:
        """Input sequence (T,) -> lag matrix (T, d+1) with columns u_t, u_{t-1}, ...; u_{-k} := 0."""
        u = np.asarray(u, dtype=float)
        if u.ndim != 1:
            raise ValueError(f"LagReset is called with the input sequence (T,), got shape {u.shape}; "
                             "use g_points for points in [-1, 1]^(d+1)")
        L = np.zeros((len(u), self.depth + 1))
        for k in range(self.depth + 1):
            L[k:, k] = u[:len(u) - k]
        return L

    def g(self, u) -> np.ndarray:
        """Normalised shape along an input sequence u (T,)."""
        return self.g_points(self.lags(u))

    def __call__(self, u) -> np.ndarray:
        """p_t = p0 + a g along the input sequence u (T,), clipped against rounding errors only."""
        return np.clip(self.p0 + self.a * self.g(u), 0.0, 1.0)

    def _extremes(self) -> tuple[float, float]:
        """min and max of g on a uniform grid over [-1, 1]^(d+1) (contains corners and the diagonal u_t = u_t-1)."""
        m = int(round(_LAG_GRID_POINTS ** (1 / (self.depth + 1))))
        m += (m + 1) % 2                                   # odd: grid contains 0
        x = np.linspace(-1.0, 1.0, m)
        U = np.stack(np.meshgrid(*([x] * (self.depth + 1)), indexing="ij"), axis=-1)
        g = self.g_points(U)
        return float(g.min()), float(g.max())

    def a_max(self, sign: int = +1) -> float:
        """Largest |a| with the given sign of a such that p0 + a g stays in [0, 1] on [-1, 1]^(d+1)."""
        up, down = (self._gmax, -self._gmin) if sign > 0 else (-self._gmin, self._gmax)
        return float(min((1 - self.p0) / up, self.p0 / down))

    @classmethod
    def from_fraction(cls, kind: str, p0: float, frac: float, **shape) -> "LagReset":
        """a = frac * a_max(sign of frac), as Reset.from_fraction."""
        if not -1.0 <= frac <= 1.0:
            raise ValueError(f"frac must be in [-1, 1], got {frac}")
        probe = cls(kind, p0, 0.0, **shape)
        a = frac * probe.a_max(+1 if frac >= 0 else -1)
        return cls(kind, p0, a * (1 - 1e-9), **shape)            # grid extremes: keep a small margin

    def p_range(self) -> tuple[float, float]:
        """(min, max) of p0 + a g on [-1, 1]^(d+1) (unclipped)."""
        lo, hi = sorted((self.p0 + self.a * self._gmin, self.p0 + self.a * self._gmax))
        return float(lo), float(hi)

    def describe(self) -> str:
        extra = "".join(f", {k}={v}" for k, v in self.shape.items())
        return f"{self.kind}(p0={self.p0:g}, a={self.a:.4g}, depth={self.depth}{extra})"

    def __repr__(self) -> str:
        return f"LagReset<{self.describe()}>"


def response_from_fraction(kind: str, p0: float, frac: float, **shape):
    """Reset (memoryless) or LagReset (with input memory) for a job-file shape, a = frac * a_max."""
    cls = LagReset if kind in LAG_SHAPES else Reset
    return cls.from_fraction(kind, p0, frac, **shape)
