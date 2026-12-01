"""CSS codes over GF(q) (q prime) and bicycle-code constructors.

Logical-operator extraction is adapted from https://pypi.org/project/bposd/
(extended to qudits with the ``galois`` package) and from
https://github.com/txhaug/QuditLDPCCodes/blob/main/DecodeQuditMIP.py
"""
from functools import cached_property

import galois
import numpy as np

from ._validation import as_mod_matrix, check_prime


class CSSCode:
    """A qudit CSS code with X-check matrix ``hx`` and Z-check matrix ``hz``.

    Both matrices have ``n`` columns (one per qudit) with entries mod
    ``qudit``, which must be prime. ``hx @ hz.T = 0 (mod qudit)`` is required.

    Conventions: X-type logical operators lie in ``ker(hz)`` and Z-type
    logical operators lie in ``ker(hx)``. The distances reported by
    :meth:`estimate_distance` / :meth:`exact_distance` are therefore the
    minimum weights of X-type (``d_x``) and Z-type (``d_z``) logicals.
    """

    def __init__(self, hx, hz, qudit):
        check_prime(qudit)
        self.qudit = int(qudit)
        self.hx = as_mod_matrix(hx, self.qudit, "hx")
        self.hz = as_mod_matrix(hz, self.qudit, "hz")
        if self.hx.shape[1] != self.hz.shape[1]:
            raise ValueError("hx and hz must have the same number of columns")
        if ((self.hx @ self.hz.T) % self.qudit).any():
            raise ValueError("hx and hz do not commute: hx @ hz.T != 0 (mod qudit)")

    @property
    def n(self):
        """Number of physical qudits."""
        return self.hx.shape[1]

    @cached_property
    def _field(self):
        return galois.GF(self.qudit)

    @cached_property
    def k(self):
        """Number of logical qudits."""
        GF = self._field
        rank = np.linalg.matrix_rank
        return int(self.n - rank(GF(self.hx)) - rank(GF(self.hz)))

    @cached_property
    def _logicals(self):
        GF = self._field
        HX, HZ = GF(self.hx), GF(self.hz)

        def logicals(kernel_of, row_space_of):
            kernel = kernel_of.null_space()
            row_space = (row_space_of.T).column_space()
            stack = np.vstack([row_space, kernel])
            reduced = (stack.T).row_reduce()
            # pivot columns of the reduced transpose = independent rows of `stack`
            pivots = np.argmax(reduced != 0, axis=1)
            pivots = pivots[: np.argmax(pivots) + 1]
            keep = [i for i in range(row_space.shape[0], stack.shape[0]) if i in pivots]
            return stack[keep]

        if self.k == 0:
            empty = np.zeros((0, self.n), dtype=np.int64)
            return empty, empty
        lz = logicals(HX, HZ)
        lx = logicals(HZ, HX)
        if not (lx.shape[0] == lz.shape[0] == self.k):
            raise RuntimeError("failed to compute a full set of logical operators")
        if (HZ @ lx.T).any() or (HX @ lz.T).any():
            raise RuntimeError("computed logical operators violate the checks")
        if np.linalg.matrix_rank(lx @ lz.T) != self.k:
            raise RuntimeError("logical X and Z operators are not a dual pair")
        return np.array(lx, dtype=np.int64), np.array(lz, dtype=np.int64)

    @property
    def logical_x(self):
        """``(k, n)`` array: basis of X-type logical operators (in ``ker(hz)``)."""
        return self._logicals[0]

    @property
    def logical_z(self):
        """``(k, n)`` array: basis of Z-type logical operators (in ``ker(hx)``)."""
        return self._logicals[1]

    def is_connected(self):
        """Whether the Tanner graph of all X and Z checks is connected."""
        mx, n = self.hx.shape
        mz = self.hz.shape[0]
        parent = list(range(n + mx + mz))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for offset, H in ((n, self.hx), (n + mx, self.hz)):
            for check, qudit in zip(*np.nonzero(H)):
                parent[find(int(qudit))] = find(offset + int(check))
        return len({find(a) for a in range(n + mx + mz)}) == 1

    def estimate_distance(self, **options):
        """BP-OSD upper bound on the distance; see :func:`qudis.estimate_distance`."""
        from .distance import estimate_distance

        return estimate_distance(self, **options)

    def exact_distance(self, **options):
        """Exact distance via ILP; see :func:`qudis.exact_distance`."""
        from .distance import exact_distance

        return exact_distance(self, **options)

    def __repr__(self):
        return f"CSSCode(n={self.n}, k={self.k}, qudit={self.qudit})"


# --------------------------------------------------------------------------
# Bicycle codes
# --------------------------------------------------------------------------

_AXIS_LETTERS = "xyz"


def _monomial_matrix(dims, shifts):
    """Product of cyclic shifts: ``x^a y^b ...`` on the group Z_l0 x Z_l1 x ..."""
    mat = np.ones((1, 1), dtype=np.int64)
    for size, shift in zip(dims, shifts):
        mat = np.kron(mat, np.roll(np.identity(size, dtype=np.int64), shift, axis=1))
    return mat


def _parse_terms(terms, ndim):
    parsed = []
    for term in terms:
        if isinstance(term, str):
            # legacy single-variable format: "x2", "y3", ...
            axis = _AXIS_LETTERS.find(term[:1])
            if axis < 0 or axis >= ndim or not term[1:].lstrip("-").isdigit():
                raise ValueError(f"cannot parse polynomial term {term!r}")
            shifts = [0] * ndim
            shifts[axis] = int(term[1:])
            parsed.append(tuple(shifts))
        else:
            term = tuple(int(t) for t in term)
            if len(term) != ndim:
                raise ValueError(f"term {term} must have {ndim} exponents")
            parsed.append(term)
    return parsed


def _polynomial_matrix(dims, terms, factors, qudit):
    size = int(np.prod(dims))
    mat = np.zeros((size, size), dtype=np.int64)
    for term, factor in zip(terms, factors):
        mat += factor * _monomial_matrix(dims, term)
    return mat % qudit


def _bicycle_matrices(dims, A, B, qudit, factor_A, factor_B, gamma, delta):
    check_prime(qudit)
    A_terms = _parse_terms(A, len(dims))
    B_terms = _parse_terms(B, len(dims))
    factor_A = [1] * len(A_terms) if not factor_A else list(factor_A)
    factor_B = [1] * len(B_terms) if not factor_B else list(factor_B)
    if len(factor_A) != len(A_terms) or len(factor_B) != len(B_terms):
        raise ValueError("factor_A / factor_B must have one coefficient per term")
    if (gamma[0] * delta[0] + gamma[1] * delta[1]) % qudit != 0:
        raise ValueError("gamma/delta violate the CSS condition gamma1*delta1 + gamma2*delta2 = 0 (mod q)")

    A_mat = _polynomial_matrix(dims, A_terms, factor_A, qudit)
    B_mat = _polynomial_matrix(dims, B_terms, factor_B, qudit)
    hx = np.hstack((gamma[0] * A_mat, gamma[1] * B_mat)) % qudit
    hz = np.hstack((delta[0] * B_mat.T, delta[1] * A_mat.T)) % qudit
    return hx, hz


def bivariate_bicycle_code(
    ell, m, A, B, qudit=2, factor_A=None, factor_B=None, gamma=(1, 1), delta=(1, -1)
):
    """Bivariate bicycle code on ``Z_ell x Z_m`` with ``n = 2*ell*m`` qudits.

    ``HX = [gamma1*A | gamma2*B]`` and ``HZ = [delta1*B^T | delta2*A^T]``.
    ``A`` and ``B`` are lists of monomials ``(a, b)`` meaning ``x^a y^b``
    (or the legacy strings ``"x2"``, ``"y3"``), with optional integer
    coefficients ``factor_A`` / ``factor_B``.
    """
    hx, hz = _bicycle_matrices((ell, m), A, B, qudit, factor_A, factor_B, gamma, delta)
    return CSSCode(hx, hz, qudit)


def trivariate_bicycle_code(
    ell, m, s, A, B, qudit=2, factor_A=None, factor_B=None, gamma=(1, 1), delta=(1, -1)
):
    """Trivariate bicycle code on ``Z_ell x Z_m x Z_s``, ``n = 2*ell*m*s``.

    Monomials are triples ``(a, b, c)`` meaning ``x^a y^b z^c``; otherwise as
    :func:`bivariate_bicycle_code`.
    """
    hx, hz = _bicycle_matrices((ell, m, s), A, B, qudit, factor_A, factor_B, gamma, delta)
    return CSSCode(hx, hz, qudit)


def _from_dict(code_dict, trivariate):
    d = code_dict
    kwargs = dict(
        qudit=d.get("qudit", 2),
        factor_A=d.get("factorA"),
        factor_B=d.get("factorB"),
        gamma=(d.get("gamma1", 1), d.get("gamma2", 1)),
        delta=(d.get("delta1", 1), d.get("delta2", -1)),
    )
    if trivariate:
        return trivariate_bicycle_code(d["ell"], d["m"], d.get("s", 1), d["A"], d["B"], **kwargs)
    return bivariate_bicycle_code(d["ell"], d["m"], d["A"], d["B"], **kwargs)


def get_bicycle_code(code_dict):
    """Dict-based interface: returns ``(HX, HZ)`` for a bivariate bicycle code.

    Keys: ``ell``, ``m``, ``A``, ``B`` and optionally ``qudit``, ``factorA``,
    ``factorB``, ``gamma1``, ``gamma2``, ``delta1``, ``delta2``.
    """
    code = _from_dict(code_dict, trivariate=False)
    return code.hx, code.hz


def get_trivariate_bicycle_code(code_dict):
    """Dict-based interface (extra key ``s``): ``(HX, HZ)`` of a trivariate bicycle code."""
    code = _from_dict(code_dict, trivariate=True)
    return code.hx, code.hz
