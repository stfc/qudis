import itertools

import numpy as np
import pytest

import qudis


def toric(q, ell):
    """Toric-style bivariate bicycle code, [[2*ell^2, 2, ell]]_q."""
    return qudis.bivariate_bicycle_code(
        ell, ell, A=[(0, 0), (1, 0)], B=[(0, 0), (0, 1)],
        qudit=q, factor_A=[1, q - 1], factor_B=[1, q - 1],
    )


def brute_force_distance(stab, logicals, q, max_weight):
    """Smallest weight of x with stab @ x = 0 and logicals @ x != 0 (mod q)."""
    n = stab.shape[1]
    for w in range(1, max_weight + 1):
        for support in itertools.combinations(range(n), w):
            for vals in itertools.product(range(1, q), repeat=w):
                x = np.zeros(n, dtype=np.int64)
                x[list(support)] = vals
                if not ((stab @ x) % q).any() and ((logicals @ x) % q).any():
                    return w
    return None


@pytest.mark.parametrize("q", [2, 3, 5])
def test_exact_matches_brute_force(q):
    code = toric(q, 3)
    result = qudis.exact_distance(code)
    assert result.exact
    expected_x = brute_force_distance(code.hz, code.logical_z, q, 3)
    expected_z = brute_force_distance(code.hx, code.logical_x, q, 3)
    assert (result.x.distance, result.z.distance) == (expected_x, expected_z)
    assert result.distance == 3


def test_estimate_is_valid_upper_bound_with_valid_witness():
    code = toric(3, 4)
    est = qudis.estimate_distance(code, seed=0)
    assert not est.exact or est.distance == 4
    assert est.upper_bound >= 4
    w = est.z.witness
    assert not ((code.hx @ w) % 3).any()
    assert ((code.logical_x @ w) % 3).any()
    assert np.count_nonzero(w) == est.z.upper_bound


def test_bposd_is_reproducible_with_seed():
    code = toric(3, 4)
    a = qudis.bposd_distance(code.hx, code.logical_x[0], 3, seed=7)
    b = qudis.bposd_distance(code.hx, code.logical_x[0], 3, seed=7)
    assert a.upper_bound == b.upper_bound
    assert np.array_equal(a.witness, b.witness)


@pytest.mark.parametrize("q", [2, 3])
def test_ilp_upper_bound_cutoff(q):
    code = toric(q, 4)
    stab, op = code.hx, code.logical_x[0]
    d = qudis.ilp_distance(stab, op, q)
    assert d.exact and d.distance == 4

    tight = qudis.ilp_distance(stab, op, q, upper_bound=d.upper_bound)
    assert tight.distance == 4
    loose = qudis.ilp_distance(stab, op, q, upper_bound=9)
    assert loose.distance == 4

    too_low = qudis.ilp_distance(stab, op, q, upper_bound=3)
    assert too_low.lower_bound == 4 and too_low.upper_bound in (None, 4)

    warm = qudis.ilp_distance(stab, op, q, upper_bound=4, witness=d.witness)
    assert warm.distance == 4


def test_ilp_rejects_trivial_logical():
    code = toric(3, 3)
    with pytest.raises(ValueError, match="trivial"):
        qudis.ilp_distance(code.hx, code.hx[0], 3)


def test_known_qutrit_code_24_4_4():
    code = qudis.bivariate_bicycle_code(
        4, 3, A=[(1, 0), (2, 0)], B=[(3, 0), (0, 1), (0, 2)], qudit=3, factor_B=[1, 2, 2]
    )
    assert (code.n, code.k) == (24, 4)
    result = code.exact_distance()
    assert result.distance == 4
    assert code.estimate_distance(seed=0).upper_bound >= 4


def test_time_limit_gives_valid_bounds_without_claiming_exactness():
    code = toric(3, 4)
    result = qudis.exact_distance(code, time_limit=0)
    assert not result.exact
    assert result.lower_bound <= 4 <= result.upper_bound


def test_custom_method_registration():
    def trivial(stab, logical, qudit, upper_bound=None, witness=None, max_time=None):
        return qudis.DistanceResult("trivial", stab.shape[1], 1, None, "heuristic")

    qudis.register_method("trivial", trivial)
    assert "trivial" in qudis.available_methods()
    assert qudis.code_distance(toric(2, 3), "trivial").upper_bound == 18
    with pytest.raises(ValueError, match="unknown method"):
        qudis.code_distance(toric(2, 3), "nope")


def test_non_prime_qudit_rejected():
    with pytest.raises(ValueError, match="prime"):
        qudis.bposd_distance(np.eye(2, 4, dtype=int), [1, 0, 0, 0], 4)
    with pytest.raises(ValueError, match="prime"):
        qudis.ilp_distance(np.eye(2, 4, dtype=int), [1, 0, 0, 0], 4)
