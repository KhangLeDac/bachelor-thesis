import numpy as np
import pytest

from lab.results import detect_layout, grid_array, group, load, select_points, target_sums

DELAYS = (2, 1, 1)


def table():
    """Hand-made target table for delays (2, 1, 1): degrees (L,), delays (L, 3) padded with -1."""
    rows = [(1, (0, -1, -1)), (1, (1, -1, -1)), (1, (2, -1, -1)),
            (2, (0, 0, -1)), (2, (0, 1, -1)), (2, (1, 1, -1)),
            (3, (0, 0, 0)), (3, (0, 0, 1)), (3, (1, 1, 1))]
    return np.array([d for d, _ in rows]), np.array([k for _, k in rows])


def write_rq1(path, lam, p, seed, shots, warn=False):
    nS = len(shots)
    total = np.arange(nS) + 10 * lam + p + seed
    np.savez(path / f"lam{lam:.2f}_p{p:.2f}_seed{seed}.npz", lam=lam, p=p, seed=seed, shots=np.array(shots),
             total=total, degree=np.outer(total, [0.5, 0.3, 0.2]), memory=np.outer(total, [1.0, 0.5, 0.0]),
             washout=1e-9, M=100, T_wash=10, warnings=np.array(["w"] if warn else [], dtype=str),
             commit="abc", seconds=1.0)


def rq2_fields(S, name, frac, seed, total):
    return dict(S=S, lam=0.8, p0=0.7, kind="constant" if name == "constant" else "linear", name=name, shape="{}",
                frac=frac, a=0.1 * frac, a_max=0.1, p_mean=0.7, p_std=0.1 * abs(frac), seed=seed, total=total,
                degree=np.array([total, 0.0, 0.0]), memory=np.array([total, 0.0, 0.0]), washout=1e-9, M=100,
                T_wash=10, warnings=np.array([], dtype=str), commit="abc", seconds=1.0)


def test_detect_layout():
    assert detect_layout({"schema", "S", "shots"}) == "v2"
    assert detect_layout({"S", "eps", "p0"}) == "rq3"
    assert detect_layout({"S", "p0"}) == "rq2"
    assert detect_layout({"shots", "p", "lam"}) == "rq1"
    with pytest.raises(ValueError):
        detect_layout({"curves"})


def test_target_sums():
    deg, dl = table()
    C = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0])
    r = target_sums(C, deg, dl, DELAYS)
    assert r["delay0"] == 1 + 8 + 16 + 64 + 128
    assert np.array_equal(r["split"], [7.0, 8.0 + 32.0, 16.0, 448.0])
    assert np.array_equal(r["edge"], [4.0, 16.0 + 32.0, 128.0 + 256.0])


def test_load_rq1_layout(tmp_path):
    (tmp_path / "config.toml").write_text("delays = [2, 1, 1]\n")
    shots = [1e2, np.inf]
    write_rq1(tmp_path, 0.5, 0.25, 0, shots, warn=True)
    write_rq1(tmp_path, 0.5, 0.25, 1, shots)
    recs = load(tmp_path)
    assert len(recs) == 4 and {r.layout for r in recs} == {"rq1"}
    r = recs[1]
    assert (r.S, r.lam, r.p, r.seed, r.eps, r.kind, r.name, r.frac) == (np.inf, 0.5, 0.25, 0, 0.1, "constant",
                                                                        "constant", 0.0)
    assert (r.p_mean, r.p_std, r.a, r.a_max, r.delays, r.n_warn) == (0.25, 0.0, 0.0, 0.0, DELAYS, 1)
    assert r.total == 1 + 5.0 + 0.25 and np.array_equal(r.memory, [r.total, 0.5 * r.total, 0.0])
    assert r.C is None and np.isnan(r.delay0) and np.isnan(r.split).all()

    T = grid_array(recs, "total", [0.5, 0.6], [0.25], [0, 1, 2], shots)
    assert T.shape == (2, 1, 3, 2)
    assert np.isnan(T[1]).all() and np.isnan(T[0, 0, 2]).all()
    assert T[0, 0, 1, 1] == 1 + 5.0 + 0.25 + 1
    assert grid_array(recs, "degree", [0.5], [0.25], [0, 1], shots).shape == (1, 1, 2, 2, 3)


def test_load_rq2_rq3_layouts_and_group(tmp_path):
    rq2, rq3 = tmp_path / "rq2", tmp_path / "rq3"
    rq2.mkdir()
    rq3.mkdir()
    (rq2 / "config.toml").write_text("delays = [2, 1, 1]\n")
    for seed in (0, 1):
        np.savez(rq2 / f"S1e+04_constant_frac+0.00_seed{seed}.npz", **rq2_fields(1e4, "constant", 0.0, seed, 1.0))
        np.savez(rq2 / f"S1e+04_linear_frac+1.00_seed{seed}.npz", **rq2_fields(1e4, "linear", 1.0, seed, 2.0 + seed))
    np.savez(rq2 / "x.tmp.npz", **rq2_fields(1e4, "linear", 1.0, 5, 0.0))          # unfinished: skipped
    recs = load(rq2)
    assert len(recs) == 4 and {r.layout for r in recs} == {"rq2"}
    assert all(r.eps == 0.1 and r.p == 0.7 and r.delays == DELAYS for r in recs)
    cells = group(recs)
    assert set(cells) == {(1e4, "constant", 0.0), (1e4, "linear", 1.0)}
    assert list(cells[1e4, "linear", 1.0]) == [0, 1]
    assert cells[1e4, "linear", 1.0][1].total == 3.0
    assert set(group(recs, name="linear")) == {(1e4, "linear", 1.0)}
    assert len(select_points(recs, [(1e4, 0.8, 0.7)])) == 4 and select_points(recs, [(1e4, 0.8, 0.5)]) == []

    deg, dl = table()
    C = np.linspace(0.1, 0.9, 9)
    np.savez(rq3 / "eps0.00_S1e+04_linear_frac+1.00_seed0.npz", eps=0.0, C=C, table_deg=deg, table_delays=dl,
             delays=np.array(DELAYS), x_std=np.array([0.0, 2e-3]), **rq2_fields(1e4, "linear", 1.0, 0, C.sum()))
    (r,) = load(rq3)
    assert (r.layout, r.eps, r.delays) == ("rq3", 0.0, DELAYS)
    sums = target_sums(C, deg, dl, DELAYS)
    assert r.delay0 == sums["delay0"] and r.total_nd0 == r.total - sums["delay0"]
    assert np.array_equal(r.split, sums["split"]) and np.array_equal(r.edge, sums["edge"])
    assert float(r.x_std.max()) == 2e-3


def test_group_duplicates_raise(tmp_path):
    for i in (0, 1):            # same (S, name, frac, seed) at two (lam, p0)
        f = rq2_fields(1e4, "linear", 1.0, 0, 1.0) | {"lam": 0.5 + 0.1 * i}
        np.savez(tmp_path / f"run{i}.npz", **f)
    recs = load(tmp_path)
    with pytest.raises(ValueError, match="duplicate"):
        group(recs)
    assert len(group(recs, ("lam", "S", "name", "frac"))) == 2


def test_unknown_layout_skipped(tmp_path):
    np.savez(tmp_path / "curves.npz", curves=np.zeros(3))
    with pytest.warns(UserWarning, match="unknown layout"):
        assert load(tmp_path) == []
