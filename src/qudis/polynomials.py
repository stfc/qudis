"""Helpers for writing and comparing bicycle-code polynomials."""


def format_polynomial(terms, factors=None, name=""):
    """Human-readable form, e.g. ``A: 1*x^3*y^0+1*x^0*y^1``.

    Terms are exponent tuples ``(a, b)`` meaning ``x^a y^b``.
    """
    factors = [1] * len(terms) if factors is None else factors
    body = "+".join(
        f"{f}*" + "*".join(f"{'xyz'[i]}^{e}" for i, e in enumerate(t))
        for f, t in zip(factors, terms)
    )
    return f"{name}: {body}"


def reduce_polynomial(terms):
    """Factor out the greatest monomial, shifting the minimum exponents to 0."""
    mins = [min(t[i] for t in terms) for i in range(len(terms[0]))]
    return [tuple(e - lo for e, lo in zip(t, mins)) for t in terms]


def same_polynomial(a, b):
    """Whether two polynomials have the same set of monomials."""
    return set(a) == set(b)
