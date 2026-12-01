"""qudis: distance finding for qudit CSS (LDPC) codes.

Quick start::

    from qudis import bivariate_bicycle_code, estimate_distance, exact_distance

    code = bivariate_bicycle_code(4, 3, A=[(1, 0), (2, 0)], B=[(3, 0), (0, 1), (0, 2)],
                                  qudit=3, factor_B=[1, 2, 2])
    print(estimate_distance(code))   # BP-OSD upper bound
    print(exact_distance(code))      # ILP, proven optimal
"""
from .bp import bp_decode_qudit, symmetric_qudit_prior
from .bposd_distance import bposd_distance
from .codes import (
    CSSCode,
    bivariate_bicycle_code,
    get_bicycle_code,
    get_trivariate_bicycle_code,
    trivariate_bicycle_code,
)
from .decoder import quditBPOSD
from .distance import (
    available_methods,
    code_distance,
    estimate_distance,
    exact_distance,
    register_method,
)
from .ilp_distance import ilp_distance
from .osd import osd_decode_qudit
from .results import CodeDistance, DistanceResult

__version__ = "0.1.0"

__all__ = [
    "CSSCode",
    "CodeDistance",
    "DistanceResult",
    "available_methods",
    "bivariate_bicycle_code",
    "bp_decode_qudit",
    "bposd_distance",
    "code_distance",
    "estimate_distance",
    "exact_distance",
    "get_bicycle_code",
    "get_trivariate_bicycle_code",
    "ilp_distance",
    "osd_decode_qudit",
    "quditBPOSD",
    "register_method",
    "symmetric_qudit_prior",
    "trivariate_bicycle_code",
]
