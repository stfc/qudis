"""Result containers returned by the distance finders."""
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class DistanceResult:
    """Outcome of a distance search.

    ``upper_bound`` is the weight of the lightest nontrivial logical operator
    found (``witness``), so it is always a valid upper bound on the distance.
    ``lower_bound`` is a proven lower bound. The distance is *known exactly*
    only when the two coincide (:attr:`exact`).

    ``upper_bound`` is ``None`` if the method found no logical operator (for
    example BP-OSD never produced a valid decode, or an ILP run restricted by
    an upper-bound cutoff proved that nothing that light exists).
    """

    method: str
    upper_bound: Optional[int]
    lower_bound: int = 1
    witness: Optional[np.ndarray] = field(default=None, repr=False, compare=False)
    status: str = ""
    seconds: float = 0.0

    @property
    def exact(self) -> bool:
        return self.upper_bound is not None and self.upper_bound == self.lower_bound

    @property
    def distance(self) -> Optional[int]:
        """The proven distance, or ``None`` if only bounds are known."""
        return self.upper_bound if self.exact else None

    def __str__(self):
        if self.exact:
            return f"d = {self.upper_bound} (exact, {self.method})"
        return f"{self.lower_bound} <= d <= {self.upper_bound} ({self.method}, {self.status})"


@dataclass(frozen=True)
class CodeDistance:
    """Distance of a CSS code, split into X-type and Z-type logical operators.

    ``x`` / ``z`` aggregate (take the minimum over) the per-logical-qudit
    searches stored in ``x_logicals`` / ``z_logicals``.
    """

    n: int
    k: int
    method: str
    x: DistanceResult
    z: DistanceResult
    x_logicals: Tuple[DistanceResult, ...] = field(default=(), repr=False)
    z_logicals: Tuple[DistanceResult, ...] = field(default=(), repr=False)
    seconds: float = 0.0

    @property
    def upper_bound(self) -> Optional[int]:
        ubs = [r.upper_bound for r in (self.x, self.z) if r.upper_bound is not None]
        return min(ubs) if ubs else None

    @property
    def lower_bound(self) -> int:
        return min(self.x.lower_bound, self.z.lower_bound)

    @property
    def exact(self) -> bool:
        return self.upper_bound is not None and self.upper_bound == self.lower_bound

    @property
    def distance(self) -> Optional[int]:
        """The proven code distance, or ``None`` if only bounds are known."""
        return self.upper_bound if self.exact else None

    def __str__(self):
        head = f"[[{self.n}, {self.k}]] via {self.method}: "
        if self.exact:
            return head + f"d = {self.upper_bound} (exact)"
        return head + f"{self.lower_bound} <= d <= {self.upper_bound}"
