import pickle

import numpy as np
import pytest

from qrc.reset import Reset

U = np.random.default_rng(0).uniform(-1, 1, 400_000)
SHAPES = [("linear", {}), ("magnitude", {}), ("quadratic", {}), ("sigmoid", {"k": 10.0, "u0": 0.5}),
          ("legendre", {"coefs": [0.3, -1.0, 0.5]})]


@pytest.mark.parametrize("kind,shape", SHAPES)
def test_shape_zero_mean_unit_variance(kind, shape):
    g = Reset(kind, 0.5, **shape).g(U)
    assert abs(g.mean()) < 0.01 and abs(g.std() - 1) < 0.01


@pytest.mark.parametrize("kind,shape", SHAPES)
def test_mean_reset_is_p0_and_a_is_std(kind, shape):
    f = Reset.from_fraction(kind, 0.4, 0.8, **shape)
    p = f(U)
    assert abs(p.mean() - 0.4) < 0.01 and abs(p.std() - f.a) < 0.01


@pytest.mark.parametrize("kind,shape", SHAPES)
@pytest.mark.parametrize("frac", [-1.0, 1.0])
def test_full_fraction_touches_boundary(kind, shape, frac):
    lo, hi = Reset.from_fraction(kind, 0.3, frac, **shape).p_range()
    assert lo >= 0 and hi <= 1
    assert min(lo, 1 - hi) < 1e-6                     # the full allowed range reaches 0 or 1


def test_known_shapes():
    assert np.allclose(Reset("linear", 0.5, 0.1).g(np.array([-1, 0, 1])), np.sqrt(3) * np.array([-1, 0, 1]))
    assert np.allclose(Reset("magnitude", 0.5, 0.1).g(np.array([0.5])), 0.0)
    assert np.isclose(Reset("linear", 0.5).a_max(+1), 0.5 / np.sqrt(3))


def test_out_of_range_rejected():
    with pytest.raises(ValueError, match="leaves"):
        Reset("linear", 0.9, 0.2)
    with pytest.raises(ValueError, match="needs parameters"):
        Reset("sigmoid", 0.5, 0.1, k=5.0)
    with pytest.raises(ValueError, match="unknown"):
        Reset("cubic", 0.5)


def test_constant_and_picklable():
    f = Reset("constant", 0.7)
    assert np.all(f(U[:10]) == 0.7)
    g = pickle.loads(pickle.dumps(Reset("sigmoid", 0.5, 0.1, k=8.0, u0=0.4)))
    assert np.allclose(g(U[:10]), Reset("sigmoid", 0.5, 0.1, k=8.0, u0=0.4)(U[:10]))


# --- LagReset (phase B: reset with input memory) -------------------------------------------------------

from qrc.reset import LagReset, response_from_fraction  # noqa: E402

U2 = np.random.default_rng(1).uniform(-1, 1, (400_000, 2))
SEQ = np.random.default_rng(2).uniform(-1, 1, 400_000)
LAG_SHAPES = [("delta", {}), ("abs_delta", {}),
              ("legendre_lag", {"terms": [[[1, 0], 0.7], [[0, 2], -0.3], [[1, 1], 0.5]]})]


@pytest.mark.parametrize("kind,shape", LAG_SHAPES)
def test_lag_zero_mean_unit_variance(kind, shape):
    g = LagReset(kind, 0.5, **shape).g_points(U2)
    assert abs(g.mean()) < 0.01 and abs(g.std() - 1) < 0.01


@pytest.mark.parametrize("kind,shape", LAG_SHAPES)
def test_lag_sequence_matches_points(kind, shape):
    f = LagReset.from_fraction(kind, 0.4, 0.8, **shape)
    p = f(SEQ)
    U = np.stack([SEQ[1:], SEQ[:-1]], axis=1)                    # (u_t, u_t-1) for t >= 1
    assert np.allclose(p[1:], 0.4 + f.a * f.g_points(U))
    assert abs(p.mean() - 0.4) < 0.01 and abs(p.std() - f.a) < 0.01


@pytest.mark.parametrize("kind,shape", LAG_SHAPES)
@pytest.mark.parametrize("frac", [-1.0, 1.0])
def test_lag_full_fraction_touches_boundary(kind, shape, frac):
    lo, hi = LagReset.from_fraction(kind, 0.3, frac, **shape).p_range()
    assert lo >= 0 and hi <= 1 and min(lo, 1 - hi) < 1e-6


def test_lag_known_shapes():
    U = np.array([[1.0, -1.0], [0.0, 0.0], [-1.0, 1.0]])
    assert np.allclose(LagReset("delta", 0.5).g_points(U), np.array([2, 0, -2]) / np.sqrt(2 / 3))
    assert np.allclose(LagReset("abs_delta", 0.5).g_points(U), (np.array([2, 0, 2]) - 2 / 3) / np.sqrt(2 / 9))
    # delta is the Legendre direction (e_1(u_t) - e_1(u_t-1)) / sqrt2
    lag = LagReset("legendre_lag", 0.5, terms=[[[1, 0], 1.0], [[0, 1], -1.0]])
    assert np.allclose(lag.g_points(U2[:1000]), LagReset("delta", 0.5).g_points(U2[:1000]))
    assert np.isclose(LagReset("delta", 0.7).a_max(+1), 0.3 / np.sqrt(6))
    # depth-0 Legendre term reproduces the memoryless linear shape
    lin = LagReset("legendre_lag", 0.5, 0.1, terms=[[[1], 1.0]])
    assert np.allclose(lin(SEQ[:100]), Reset("linear", 0.5, 0.1)(SEQ[:100]))


def test_lag_rejected_and_picklable():
    with pytest.raises(ValueError, match="leaves"):
        LagReset("delta", 0.9, 0.2)
    with pytest.raises(ValueError, match="constant term"):
        LagReset("legendre_lag", 0.5, terms=[[[0, 0], 1.0]])
    with pytest.raises(ValueError, match="input sequence"):
        LagReset("delta", 0.5)(U2[:10])
    f = LagReset.from_fraction("abs_delta", 0.6, -0.5)
    assert np.allclose(pickle.loads(pickle.dumps(f))(SEQ[:50]), f(SEQ[:50]))
    assert isinstance(response_from_fraction("linear", 0.5, 0.3), Reset)
    assert isinstance(response_from_fraction("delta", 0.5, 0.3), LagReset)
