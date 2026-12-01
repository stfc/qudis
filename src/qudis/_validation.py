"""Small shared input-validation helpers."""
import numpy as np


def is_prime(n):
    n = int(n)
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    f = 3
    while f * f <= n:
        if n % f == 0:
            return False
        f += 2
    return True


def check_prime(q):
    """Raise ``ValueError`` unless ``q`` is a prime integer."""
    if isinstance(q, bool) or not isinstance(q, (int, np.integer)) or q < 2:
        raise ValueError(f"q={q!r} must be a prime integer")
    if not is_prime(q):
        raise ValueError(
            f"q={q} is not prime. Only the case where GF(q) coincides with the "
            f"integers mod q is implemented; prime-power qudits (4, 8, 9, ...) "
            f"need GF(p^m) arithmetic."
        )


def as_mod_matrix(a, q, name):
    """Return ``a`` as a 2-D int64 array reduced mod ``q``."""
    a = np.asarray(a)
    if a.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional matrix")
    return a.astype(np.int64) % q


def as_mod_vector(a, q, name, length=None):
    """Return ``a`` as a 1-D int64 array reduced mod ``q``."""
    a = np.asarray(a)
    if a.ndim != 1 or (length is not None and a.shape[0] != length):
        raise ValueError(f"{name} must be a vector with one entry per qudit")
    return a.astype(np.int64) % q
