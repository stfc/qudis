"""BP-OSD upper bound on the distance of a qudit code.

A handwritten derivation is given in ``resources/distances.pdf``. The idea is
simple: a nontrivial logical operator ``x`` for the dual logical ``l`` is any
solution of ``stab @ x = 0`` with ``l . x = 1`` (mod q). We append ``l`` to the
checks, set the syndrome to ``[0, ..., 0, 1]`` and ask BP-OSD for a low-weight
solution. Every solution found is a genuine logical operator, so its weight is
a valid *upper* bound on the distance; it never proves optimality.
"""
import time

import numpy as np

from ._validation import as_mod_matrix, as_mod_vector, check_prime
from .bp import bp_decode_qudit, symmetric_qudit_prior
from .osd import osd_decode_qudit
from .results import DistanceResult


def bposd_distance(
    stab,
    logical,
    qudit,
    *,
    num_trials=5,
    max_iter=30,
    osd_order=0,
    p_search=0.5,
    max_time=100,
    seed=None,
    upper_bound=None,
    witness=None,
    verbose=False,
):
    """BP-OSD upper bound on the minimum weight of a logical operator.

    Searches for a low-weight ``x`` with ``stab @ x = 0`` and
    ``logical . x != 0`` (mod ``qudit``), over GF(``qudit``) with ``qudit``
    prime. In a CSS code, with ``stab = HX`` and ``logical`` an X-type logical
    this bounds the weight of Z-type logicals (and vice versa); see
    :func:`qudis.estimate_distance` for the code-level wrapper.

    Parameters
    ----------
    stab : (m, n) array
        Check matrix (entries mod ``qudit``).
    logical : (n,) array
        One representative of the dual logical operator.
    qudit : int
        Prime local dimension.
    num_trials : int
        Random restarts (random stabilizer offset and random BP priors per
        trial). The best weight over all trials is returned.
    max_iter : int
        BP iterations per trial.
    osd_order : int
        OSD reprocessing order; cost grows like ``qudit ** osd_order``.
    p_search : float
        Mean of the random per-trial "error rate" used as the BP prior. It has
        no physical meaning (there is no channel); values around 0.3-0.6 give
        the most diverse candidates.
    max_time : float or None
        Wall-clock budget in seconds; remaining trials are skipped once it is
        exceeded.
    seed : int or None
        Seed for the trial randomness (for reproducible runs).
    upper_bound, witness :
        Accepted for interface compatibility with other methods; unused.
    verbose : bool
        Print per-trial progress.

    Returns
    -------
    DistanceResult
        ``upper_bound``/``witness`` are ``None`` if no trial produced a valid
        logical operator.
    """
    check_prime(qudit)
    qudit = int(qudit)
    if not isinstance(num_trials, (int, np.integer)) or num_trials < 0:
        raise ValueError("num_trials must be a non-negative integer")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not isinstance(osd_order, (int, np.integer)) or osd_order < 0:
        raise ValueError("osd_order must be a non-negative integer")
    if not np.isfinite(p_search) or not 0 <= p_search <= 1:
        raise ValueError("p_search must be between 0 and 1")
    if max_time is not None and (not np.isfinite(max_time) or max_time < 0):
        raise ValueError("max_time must be non-negative or None")

    stab = as_mod_matrix(stab, qudit, "stab")
    m, n = stab.shape
    logical = as_mod_vector(logical, qudit, "logical", n)

    start_time = time.time()
    best_weight = None
    best_e = None
    rng = np.random.default_rng(seed)

    for trial in range(num_trials):
        if max_time is not None and time.time() - start_time >= max_time:
            break

        # Randomise the logical representative by a random stabilizer so each
        # trial sees a different augmented matrix (the logical coset is large
        # and degenerate).
        ell = (logical + rng.integers(0, qudit, size=m) @ stab) % qudit

        # Augmented system [stab ; ell] with syndrome [0, ..., 0, 1].
        H_aug = np.vstack([stab, ell])
        s_aug = np.zeros(m + 1, dtype=int)
        s_aug[-1] = 1

        p_trial = rng.uniform(max(0.05, p_search - 0.25), min(0.9, p_search + 0.25))
        priors = symmetric_qudit_prior(n, qudit, p_trial)

        try:
            decoding, marginals, converged = bp_decode_qudit(
                H_aug, s_aug, priors, qudit, max_iter=max_iter
            )
        except Exception as exc:
            if verbose:
                print(f"[trial {trial}] BP raised {type(exc).__name__}: {exc}; skipping")
            continue

        if converged:
            e = decoding
        else:
            try:
                e, _ = osd_decode_qudit(
                    H_aug, s_aug, marginals.max(axis=1), qudit, order=osd_order
                )
            except Exception as exc:
                # The syndrome is unreachable if `logical` is a stabilizer
                # (i.e. not actually a nontrivial logical).
                if verbose:
                    print(f"[trial {trial}] OSD failed: {type(exc).__name__}: {exc}; skipping")
                continue

        if not np.array_equal((H_aug @ e) % qudit, s_aug):
            continue

        w = int(np.count_nonzero(e))
        if verbose:
            print(f"[trial {trial}] p={p_trial:.2f} converged={converged} weight={w}")
        if best_weight is None or w < best_weight:
            best_weight = w
            best_e = np.array(e, dtype=np.int64)

    return DistanceResult(
        method="bposd",
        upper_bound=best_weight,
        lower_bound=1,
        witness=best_e,
        status="heuristic" if best_weight is not None else "no_solution",
        seconds=time.time() - start_time,
    )
