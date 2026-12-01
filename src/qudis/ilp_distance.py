"""Exact distance of a qudit code via integer linear programming.

A handwritten derivation of the formulation is given in
``resources/distances.pdf``. It can be warm-started (and pruned) with a
heuristic solution, typically from BP-OSD, which makes proofs much faster.
Originally based on
https://github.com/txhaug/QuditLDPCCodes/blob/main/DecodeQuditMIP.py
"""
import math
import time

import numpy as np

from ._validation import as_mod_matrix, as_mod_vector, check_prime
from .results import DistanceResult


def _num_ancillas(q, max_value):
    """Smallest k with q**k >= (q-1)**2 * max_value (see module docstring)."""
    bound = (q - 1) ** 2 * max_value
    k = 0
    while q ** k < bound:
        k += 1
    return k


def _base_q_digits(value, q, count):
    digits = []
    for _ in range(count):
        digits.append(value % q)
        value //= q
    return digits


def ilp_distance(
    stab,
    logical,
    qudit,
    *,
    upper_bound=None,
    witness=None,
    max_time=None,
    threads=1,
    verbose=False,
):
    """Exact minimum weight of a logical operator, by integer programming.

    Minimises the weight of ``x`` subject to ``stab @ x = 0`` and
    ``logical . x != 0`` (mod ``qudit``), with ``qudit`` prime. For a CSS code
    use :func:`qudis.exact_distance`, which handles every logical operator.

    Parameters
    ----------
    stab : (m, n) array
        Check matrix (entries mod ``qudit``).
    logical : (n,) array
        One representative of the dual logical operator.
    qudit : int
        Prime local dimension.
    upper_bound : int, optional
        Only solutions of weight ``<= upper_bound`` are of interest and the
        solver prunes heavier ones (a proven-optimal heavier solution may
        still be returned). If nothing that light exists, the result has
        ``upper_bound=None`` and ``lower_bound=upper_bound + 1``.
    witness : (n,) array, optional
        A known solution used as a warm start. Ignored unless it is a valid
        solution of weight ``<= upper_bound`` (when given).
    max_time : float, optional
        Time limit in seconds. If hit, the result carries proven lower and
        upper bounds that need not coincide (``exact`` is False).
    threads : int
        Solver threads. The default of 1 avoids a CBC race condition seen with
        pseudocost branching.
    verbose : bool
        Show solver output.

    Returns
    -------
    DistanceResult
        ``exact`` is True only when the solver proved optimality.
    """
    import mip

    check_prime(qudit)
    q = int(qudit)
    stab = as_mod_matrix(stab, q, "stab")
    m, n = stab.shape
    logical = as_mod_vector(logical, q, "logical", n)
    if not logical.any():
        raise ValueError("logical operator is zero")
    if upper_bound is not None and upper_bound < 0:
        raise ValueError("upper_bound must be non-negative")
    start_time = time.time()

    wstab = int(np.max(np.count_nonzero(stab, axis=1))) if m else 0
    wlog = int(np.count_nonzero(logical))
    num_anc_stab = _num_ancillas(q, wstab)
    num_anc_logical = _num_ancillas(q, wlog)

    model = mip.Model()
    model.verbose = 1 if verbose else 0
    model.threads = threads

    x = [model.add_var(var_type=mip.INTEGER, lb=0, ub=q - 1) for _ in range(n)]
    anc_stab = [
        [model.add_var(var_type=mip.INTEGER, lb=0, ub=q - 1) for _ in range(num_anc_stab)]
        for _ in range(m)
    ]
    anc_log = [model.add_var(var_type=mip.INTEGER, lb=0, ub=q - 1) for _ in range(num_anc_logical)]

    if q == 2:
        y = None
        weight_expr = mip.xsum(x)
    else:
        # y[i][j] = 1 iff x[i] == j + 1, so the objective counts nonzero entries
        y = [[model.add_var(var_type=mip.BINARY) for _ in range(q - 1)] for _ in range(n)]
        for i in range(n):
            model += x[i] - mip.xsum((j + 1) * y[i][j] for j in range(q - 1)) == 0
            model += mip.xsum(y[i]) <= 1
        weight_expr = mip.xsum(y[i][j] for i in range(n) for j in range(q - 1))
    model.objective = mip.minimize(weight_expr)

    # stab @ x = q * (sum_c q^(c-1) * a_c), so stab @ x = 0 mod q
    for r in range(m):
        cols = np.nonzero(stab[r])[0]
        expr = mip.xsum(int(stab[r, j]) * x[j] for j in cols)
        expr -= mip.xsum(q ** (c + 1) * anc_stab[r][c] for c in range(num_anc_stab))
        model += expr == 0

    # logical . x - q * (...) lies in [1, q-1], so logical . x != 0 mod q
    cols = np.nonzero(logical)[0]
    log_expr = mip.xsum(int(logical[j]) * x[j] for j in cols)
    log_expr -= mip.xsum(q ** (c + 1) * anc_log[c] for c in range(num_anc_logical))
    model += log_expr >= 1
    model += log_expr <= q - 1

    warm_weight = None
    if upper_bound is not None:
        # CBC prunes nodes at or above the cutoff, so +1 keeps weight ==
        # upper_bound feasible; an exactly-tight bound is then reported as
        # optimal instead of infeasible.
        model.cutoff = upper_bound + 1

    if witness is not None:
        w = np.asarray(witness).astype(np.int64) % q
        if w.shape == (n,):
            overlap = int(logical @ w)
            wt = int(np.count_nonzero(w))
            if (
                not ((stab @ w) % q).any()
                and overlap % q != 0
                and (upper_bound is None or wt <= upper_bound)
            ):
                warm_weight = wt
                start = [(x[i], int(w[i])) for i in range(n)]
                if y is not None:
                    start += [
                        (y[i][j], 1 if w[i] == j + 1 else 0)
                        for i in range(n)
                        for j in range(q - 1)
                    ]
                for r in range(m):
                    s_r = int(stab[r] @ w)
                    start += list(zip(anc_stab[r], _base_q_digits(s_r // q, q, num_anc_stab)))
                rem = overlap % q
                start += list(zip(anc_log, _base_q_digits((overlap - rem) // q, q, num_anc_logical)))
                model.start = start

    status = model.optimize(max_seconds=math.inf if max_time is None else max_time)
    seconds = time.time() - start_time

    if status in (mip.OptimizationStatus.OPTIMAL, mip.OptimizationStatus.FEASIBLE):
        sol = np.array([int(round(v.x)) % q for v in x], dtype=np.int64)
        weight = int(np.count_nonzero(sol))
        if status == mip.OptimizationStatus.OPTIMAL:
            return DistanceResult("ilp", weight, weight, sol, "optimal", seconds)
        lower = min(weight, max(1, math.ceil(model.objective_bound - 1e-6)))
        return DistanceResult("ilp", weight, lower, sol, "time_limit", seconds)

    if status in (
        mip.OptimizationStatus.INFEASIBLE,
        mip.OptimizationStatus.INT_INFEASIBLE,
        mip.OptimizationStatus.CUTOFF,
    ):
        if upper_bound is None:
            raise ValueError(
                "no operator with a nonzero overlap exists: `logical` is trivial "
                "(it lies in the stabilizer group)"
            )
        return DistanceResult("ilp", None, upper_bound + 1, None, "cutoff", seconds)

    if status == mip.OptimizationStatus.NO_SOLUTION_FOUND:
        bound = model.objective_bound
        lower = max(1, math.ceil(bound - 1e-6)) if bound is not None and math.isfinite(bound) else 1
        if warm_weight is not None:
            return DistanceResult("ilp", warm_weight, min(lower, warm_weight), np.asarray(witness) % q, "time_limit", seconds)
        return DistanceResult("ilp", None, lower, None, "time_limit", seconds)

    raise RuntimeError(f"ILP solver returned unexpected status {status}")
