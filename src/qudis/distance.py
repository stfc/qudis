"""Code-level distance finding.

Every distance method is a *kernel* with the signature::

    kernel(stab, logical, qudit, *, upper_bound=None, witness=None,
           max_time=None, **options) -> DistanceResult

which bounds the minimum weight of ``x`` with ``stab @ x = 0`` and
``logical . x != 0`` (mod ``qudit``). The drivers here run a kernel on every
logical operator of a :class:`~qudis.CSSCode` and take the minimum. New
methods only need to implement this signature and call
:func:`register_method`.

Why the minimum over a basis is the distance: every nontrivial Z-type
logical ``z`` pairs nontrivially with at least one element of a basis of
X-type logicals, so ``d_z = min_i min{wt(z) : z in ker(hx), l_i . z != 0}``;
likewise for ``d_x`` with the roles swapped.
"""
import math
import time

from .bposd_distance import bposd_distance
from .ilp_distance import ilp_distance
from .results import CodeDistance, DistanceResult

_METHODS = {"bposd": bposd_distance, "ilp": ilp_distance}


def register_method(name, kernel):
    """Make ``kernel`` available as ``method=name`` in :func:`code_distance`."""
    _METHODS[name] = kernel


def available_methods():
    return sorted(_METHODS)


def _resolve(method):
    if callable(method):
        return getattr(method, "__name__", "custom"), method
    try:
        return method, _METHODS[method]
    except KeyError:
        raise ValueError(f"unknown method {method!r}; available: {available_methods()}") from None


def _merge(prev, new):
    """Combine two results for the same logical operator (bounds from both hold)."""
    if prev is None:
        return new
    candidates = [r for r in (prev, new) if r.upper_bound is not None]
    best = min(candidates, key=lambda r: r.upper_bound) if candidates else None
    return DistanceResult(
        method=new.method,
        upper_bound=None if best is None else best.upper_bound,
        lower_bound=max(prev.lower_bound, new.lower_bound),
        witness=None if best is None else best.witness,
        status=new.status,
        seconds=prev.seconds + new.seconds,
    )


def _aggregate(name, results):
    """Minimum over logical operators: bounds on the sector's distance."""
    candidates = [r for r in results if r.upper_bound is not None]
    best = min(candidates, key=lambda r: r.upper_bound) if candidates else None
    upper = None if best is None else best.upper_bound
    lower = min(r.lower_bound for r in results)
    if upper is not None:
        lower = min(lower, upper)
    exact = upper is not None and lower == upper
    status = "optimal" if exact else ",".join(sorted({r.status for r in results}))
    return DistanceResult(
        method=name,
        upper_bound=upper,
        lower_bound=lower,
        witness=None if best is None else best.witness,
        status=status,
        seconds=sum(r.seconds for r in results),
    )


def _run_sector(name, kernel, stab, ops, q, deadline, initial, options):
    k = ops.shape[0]
    results = list(initial) if initial is not None else [None] * k
    known = [r.upper_bound for r in results if r is not None and r.upper_bound is not None]
    best = min(known) if known else None

    order = range(k)
    if initial is not None:
        # most promising operators first so `best` tightens early
        order = sorted(
            order,
            key=lambda i: math.inf if results[i].upper_bound is None else results[i].upper_bound,
        )

    for i in order:
        call = dict(options)
        if deadline is not None:
            remaining = deadline - time.time()
            if remaining <= 0:
                skipped = DistanceResult(name, None, 1, None, "skipped", 0.0)
                results[i] = _merge(results[i], skipped)
                continue
            call["max_time"] = min(remaining, call.get("max_time", math.inf))
        prev = results[i]
        res = kernel(
            stab,
            ops[i],
            q,
            upper_bound=best,
            witness=None if prev is None else prev.witness,
            **call,
        )
        results[i] = _merge(prev, res)
        if res.upper_bound is not None and (best is None or res.upper_bound < best):
            best = res.upper_bound
    return results


def code_distance(code, method="bposd", *, time_limit=None, initial=None, **options):
    """Run a distance ``method`` on every logical operator of ``code``.

    Parameters
    ----------
    code : CSSCode
    method : str or callable
        A registered method name (see :func:`available_methods`) or a kernel.
    time_limit : float, optional
        Total wall-clock budget in seconds. Operators not reached are
        reported with status ``"skipped"`` and trivial bounds.
    initial : CodeDistance, optional
        Earlier results (e.g. from BP-OSD) used as warm starts / cutoffs.
    **options
        Passed to the kernel (e.g. ``num_trials`` for BP-OSD, ``threads`` for
        the ILP).

    Returns
    -------
    CodeDistance
    """
    name, kernel = _resolve(method)
    if code.k == 0:
        raise ValueError("code encodes no logical qudits, so its distance is undefined")
    start = time.time()
    deadline = None if time_limit is None else start + time_limit

    # X-type logicals live in ker(hz) and are detected by the Z-type logicals.
    x_results = _run_sector(
        name, kernel, code.hz, code.logical_z, code.qudit, deadline,
        None if initial is None else list(initial.x_logicals), options,
    )
    z_results = _run_sector(
        name, kernel, code.hx, code.logical_x, code.qudit, deadline,
        None if initial is None else list(initial.z_logicals), options,
    )
    return CodeDistance(
        n=code.n,
        k=code.k,
        method=name,
        x=_aggregate(name, x_results),
        z=_aggregate(name, z_results),
        x_logicals=tuple(x_results),
        z_logicals=tuple(z_results),
        seconds=time.time() - start,
    )


def estimate_distance(code, **options):
    """BP-OSD upper bound on the distance of ``code`` (never a proof).

    Options are those of :func:`qudis.bposd_distance` (``num_trials``,
    ``max_iter``, ``osd_order``, ``seed``, ...) plus ``time_limit``.
    """
    return code_distance(code, "bposd", **options)


def exact_distance(code, *, warm_start=True, time_limit=None, bposd_options=None, **ilp_options):
    """Exact distance of ``code`` by integer linear programming.

    With ``warm_start`` (the default) BP-OSD is run first; its solutions seed
    the ILP and its best weight prunes the search, which usually makes proofs
    much faster.

    Parameters
    ----------
    time_limit : float, optional
        Total budget in seconds for the ILP phase. If it runs out the result
        holds proven lower/upper bounds with ``exact == False``.
    bposd_options : dict, optional
        Options for the warm-start BP-OSD run (see :func:`estimate_distance`).
    **ilp_options
        Passed to :func:`qudis.ilp_distance` (e.g. ``threads``, ``verbose``).
    """
    initial = estimate_distance(code, **(bposd_options or {})) if warm_start else None
    return code_distance(code, "ilp", time_limit=time_limit, initial=initial, **ilp_options)
