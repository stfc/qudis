import numpy as np
import pytest

import qudis


def test_bicycle_code_parameters():
    gross_like = qudis.bivariate_bicycle_code(
        6, 6, A=[(3, 0), (0, 1), (0, 2)], B=[(0, 3), (1, 0), (2, 0)]
    )
    assert (gross_like.n, gross_like.k) == (72, 12)


def test_logical_operators_are_a_dual_pair():
    code = qudis.bivariate_bicycle_code(
        4, 3, A=[(1, 0), (2, 0)], B=[(3, 0), (0, 1), (0, 2)], qudit=3, factor_B=[1, 2, 2]
    )
    q = code.qudit
    assert not ((code.hz @ code.logical_x.T) % q).any()
    assert not ((code.hx @ code.logical_z.T) % q).any()
    assert code.logical_x.shape == code.logical_z.shape == (code.k, code.n)


def test_trivariate_bicycle_code_is_valid_css():
    code = qudis.trivariate_bicycle_code(
        3, 3, 2, A=[(1, 0, 0), (0, 1, 0), (0, 0, 1)], B=[(2, 0, 0), (0, 2, 0), (0, 0, 1)], qudit=3
    )
    assert code.n == 36 and code.k > 0


def test_dict_interface_matches_keyword_interface():
    kwargs = dict(A=[(1, 0), (2, 0)], B=[(3, 0), (0, 1), (0, 2)], qudit=3, factor_B=[1, 2, 2])
    code = qudis.bivariate_bicycle_code(4, 3, **kwargs)
    hx, hz = qudis.get_bicycle_code(
        dict(ell=4, m=3, A=kwargs["A"], B=kwargs["B"], qudit=3, factorB=[1, 2, 2])
    )
    assert np.array_equal(hx, code.hx) and np.array_equal(hz, code.hz)


def test_legacy_string_terms():
    a = qudis.bivariate_bicycle_code(5, 3, A=["x1", "y2"], B=["x2", "y1"], qudit=5)
    b = qudis.bivariate_bicycle_code(5, 3, A=[(1, 0), (0, 2)], B=[(2, 0), (0, 1)], qudit=5)
    assert np.array_equal(a.hx, b.hx)


def test_non_commuting_checks_rejected():
    with pytest.raises(ValueError, match="commute"):
        qudis.CSSCode([[1, 0]], [[1, 0]], 3)


def test_zero_logical_code_has_no_distance():
    code = qudis.CSSCode(np.eye(2, dtype=int), np.zeros((0, 2), dtype=int), 3)
    assert code.k == 0
    with pytest.raises(ValueError, match="no logical"):
        qudis.estimate_distance(code)


def test_is_connected():
    connected = qudis.bivariate_bicycle_code(3, 3, A=[(0, 0), (1, 0)], B=[(0, 0), (0, 1)])
    assert connected.is_connected()
    disconnected = qudis.CSSCode(np.eye(2, dtype=int), np.zeros((0, 2), dtype=int), 3)
    assert not disconnected.is_connected()
