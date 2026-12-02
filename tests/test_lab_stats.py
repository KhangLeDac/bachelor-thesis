import types

import numpy as np
import pytest

from lab.stats import (bootstrap_optimum, combine, describe, grid_optimum, memory_length, paired, paired_profile,
                       sem, sign_test)


def rec(total, degree=(0.0, 0.0, 0.0), memory=(0.0, 0.0)):
    """Minimal stand-in for lab.results.Record (stats only use attribute access)."""
    return types.SimpleNamespace(total=total, degree=np.array(degree), memory=np.array(memory))


@pytest.mark.parametrize("n_pos, n_neg, p", [(10, 0, 0.001953125), (0, 10, 0.001953125), (9, 1, 0.021484375),
                                             (8, 2, 0.109375), (5, 5, 1.0)])
def test_sign_test(n_pos, n_neg, p):
    assert sign_test(n_pos, n_neg) == pytest.approx(p, rel=1e-12)


def test_sign_test_rounded_and_empty():
    assert f"{sign_test(10, 0):.3f}" == "0.002"
    assert f"{sign_test(9, 1):.3f}" == "0.021"
    assert f"{sign_test(8, 2):.2f}" == "0.11"
    assert np.isnan(sign_test(0, 0))


def test_sem():
    x = np.array([1.0, 2.0, 4.0, 7.0])
    assert sem(x) == x.std(ddof=1) / np.sqrt(4)
    assert np.isnan(sem(np.array([3.0])))
    m = np.arange(12.0).reshape(4, 3) ** 2
    assert np.array_equal(sem(m), m.std(axis=0, ddof=1) / 2.0)
    one = sem(np.ones((1, 5)))
    assert one.shape == (5,) and np.isnan(one).all()


def test_combine_uses_seed_intersection():
    cells = {"a": {0: rec(1.0), 1: rec(2.0), 2: rec(3.0)},
             "b": {1: rec(0.5), 2: rec(1.0), 3: rec(9.0)}}
    v, seeds = combine(cells, [(1, "a"), (-1, "b")])
    assert seeds == [1, 2]
    assert np.array_equal(v, np.array([1.5, 2.0]))
    assert combine(cells, [(1, "a"), (1, "missing")]) == (None, [])


def test_paired_bit_identical_to_direct_difference():
    rng = np.random.default_rng(1)
    c_f, c_0 = rng.normal(size=10), rng.normal(size=10)
    deg_f, deg_0 = rng.normal(size=(10, 3)), rng.normal(size=(10, 3))
    cells = {("f",): {s: rec(c_f[s], deg_f[s]) for s in range(10)},
             ("0",): {s: rec(c_0[s], deg_0[s]) for s in range(9, -1, -1)}}   # insertion order must not matter
    r = paired(cells, ("f",), ("0",))
    d = c_f - c_0
    assert r["n"] == 10
    assert r["C"] == c_f.mean() and r["C0"] == c_0.mean()
    assert r["dC"] == d.mean() and r["dC_sem"] == d.std(ddof=1) / np.sqrt(10)
    assert r["dC_min"] == d.min() and r["dC_max"] == d.max()
    assert r["n_pos"] == int((d > 0).sum())
    assert r["p_sign"] == sign_test(int((d > 0).sum()), int((d < 0).sum()))
    assert np.array_equal(r["deg"], deg_f.mean(axis=0)) and np.array_equal(r["deg0"], deg_0.mean(axis=0))
    assert paired(cells, ("f",), ("missing",)) is None


def test_paired_profile():
    rng = np.random.default_rng(2)
    m_f, m_0 = rng.normal(size=(4, 6)), rng.normal(size=(4, 6))
    cells = {"f": {s: rec(0.0, memory=m_f[s]) for s in range(4)}, "0": {s: rec(0.0, memory=m_0[s]) for s in range(4)}}
    r = paired_profile(cells, "f", "0")
    assert np.array_equal(r["m"], m_f.mean(0)) and np.array_equal(r["m0"], m_0.mean(0))
    assert np.array_equal(r["dm"], (m_f - m_0).mean(0))
    assert np.array_equal(r["dm_sem"], (m_f - m_0).std(axis=0, ddof=1) / np.sqrt(4))


def test_describe():
    r = describe(np.array([0.3, -0.1, 0.2, 0.0]))
    assert (r["n"], r["n_pos"], r["lo"], r["hi"]) == (4, 2, -0.1, 0.3)
    assert r["p_sign"] == sign_test(2, 1)


def test_grid_optimum_ignores_nan():
    m = np.array([[np.nan, 1.0], [3.0, 2.0]])
    assert grid_optimum(m) == (1, 0)


def test_bootstrap_optimum_matches_inline_loop():
    """Same draws as the original loop in rq1/analyze.py (one device resample per b, shared by all S)."""
    rng_data = np.random.default_rng(5)
    T = rng_data.normal(size=(4, 5, 6, 3))
    T[0, 0, 2] = np.nan
    lams, ps = np.linspace(0.1, 0.4, 4), np.linspace(0.1, 0.5, 5)
    fin = np.array([0, 2])
    got = bootstrap_optimum(T, lams, ps, fin, 50, np.random.default_rng(0))

    rng = np.random.default_rng(0)
    n_dev = T.shape[2]
    boot = np.empty((50, len(fin), 2))
    for b in range(50):
        Tb = np.nanmean(T[:, :, rng.integers(0, n_dev, n_dev)], axis=2)
        for c, s in enumerate(fin):
            i, j = np.unravel_index(np.nanargmax(Tb[:, :, s]), Tb[:, :, s].shape)
            boot[b, c] = lams[i], ps[j]
    assert np.array_equal(got, boot)


def test_memory_length():
    mem = np.array([[1.0, 1.0, 0.005, 0.0], [0.0, 0.0, 0.0, 0.0]])
    out = memory_length(mem, 0.01)
    assert out[0] == 0.5 and np.isnan(out[1])
