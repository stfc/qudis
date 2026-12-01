# qudis

Distance finding and code construction (WIP) for qudit CSS / LDPC codes over prime-dimensional qudits (`q = 2, 3, 5, 7, ...`). This repository aims to help with the characterisation and construction of qudit CSS codes, with the aim of finding faster exact and approximate qudit CSS code distances. Other libraries, such as qLDPC, already do some of this, however I would like to experiment with more distance finding methods and make it faster (e.g it doesn't currently include qudit BP-OSD or ILP). I would like to use this to search for good qudit code constructions, perhaps with AI agents or otherwise, and also just use it as a way to experiment and teach myself GPU programming. 

Here's a summary of its current feature set: 
* Estimate the distance with BP-OSD (fast; gives an upper bound and a witness logical operator).
* Exact distance finding, optionally warm-started by BP-OSD (this uses both the upper bound and witness operator).
* Build bivariate or trivariate bicycle codes (to be extended)

Handwritten derivations of the BP-OSD estimator and the ILP are in [`resources/distances.pdf`](resources/distances.pdf). The ILP code was borrowed with heavy modification from [Qudit LDPC codes](https://arxiv.org/abs/2510.06495), the warm-started version is significantly faster.  
This was built by Aditya Khanna as part of a project done with Dr. Benjamin Symons while doing an internship at the STFC Hartree centre with Emre Sahin in the summer of 2026. I would like to continue extending it and experimenting.

## Install

```bash
pip install -e .          # for repo * add todo
pip install -e ".[dev]"   # plus pytest
```

Requires Python >= 3.9, `numpy`, `galois`, and `mip` (which bundles the CBC solver).

## Quickstart

```python
import qudis

# The [[24, 4, 4]]_3 bivariate bicycle code
code = qudis.bivariate_bicycle_code(
    4, 3,
    A=[(1, 0), (2, 0)],            # x + x^2
    B=[(3, 0), (0, 1), (0, 2)],    # x^3 + y + y^2
    qudit=3,
    factor_B=[1, 2, 2],            # coefficients: x^3 + 2y + 2y^2
)
print(code)                        # CSSCode(n=24, k=4, qudit=3)

est = qudis.estimate_distance(code, seed=0)   # BP-OSD: an upper bound
print(est)                         # [[24, 4]] via bposd: 1 <= d <= 4

exact = qudis.exact_distance(code)            # ILP: a proof
print(exact)                       # [[24, 4]] via ilp: d = 4 (exact)
print(exact.distance, exact.exact) # 4 True
```

The same calls are available as methods: `code.estimate_distance()` and `code.exact_distance()`.

### Reading results

Every result has:

| attribute | meaning |
|---|---|
| `upper_bound` | weight of the lightest nontrivial logical operator found |
| `lower_bound` | proven lower bound (always `1` for BP-OSD) |
| `exact` | `True` iff the two bounds coincide, i.e. the distance is proven |
| `distance` | the distance if `exact`, otherwise `None` (so a heuristic is never mistaken for a proof) |
| `witness` | the logical operator achieving `upper_bound` |

Functions that take a whole code return a `CodeDistance`, with `.x` and `.z` results for X-type and
Z-type logical operators, and `.x_logicals` / `.z_logicals` holding one result per logical qudit.
Its own `upper_bound` / `lower_bound` / `distance` are the minimum over X and Z.

```python
est.x.upper_bound, est.z.upper_bound   # X-type and Z-type distance estimates
est.z.witness                          # the lightest Z-type logical operator found
```

## Estimating distances with BP-OSD

```python
est = qudis.estimate_distance(
    code,
    num_trials=50,   # random restarts per logical operator; more trials -> tighter bound
    max_iter=30,     # BP iterations per trial
    osd_order=0,     # OSD reprocessing order (cost grows like q**osd_order)
    seed=1,          # reproducible runs
)
```

BP-OSD finds genuine logical operators, so the result is a valid upper bound. It can't prove optimality though, and certain codes are more confounding for it (e.g. if there are cycles). There is more experimentation to be done here. 

## Exact distances with the ILP

```python
exact = qudis.exact_distance(code)                          # BP-OSD warm start, then ILP
exact = qudis.exact_distance(code, warm_start=False)        # cold ILP
exact = qudis.exact_distance(code, bposd_options=dict(num_trials=50, seed=0))
```

Exact distance is NP-hard, so large codes can take a long time. Use `time_limit` (seconds, for the
ILP phase) to get *bounds* instead of waiting:

```python
res = qudis.exact_distance(code, time_limit=60)
if res.exact:
    print("d =", res.distance)
else:
    print(f"{res.lower_bound} <= d <= {res.upper_bound}")
```

## Other CSS codes with a given HX and HZ (parity check matrices)

Any CSS code with prime `q` and commuting checks, `HX @ HZ.T = 0 (mod q)`:

```python
import numpy as np

# the [[4, 2, 2]] code
hx = np.array([[1, 1, 1, 1]])
hz = np.array([[1, 1, 1, 1]])
small = qudis.CSSCode(hx, hz, qudit=2)

small.n, small.k          # (4, 2)
small.logical_x           # (k, n) basis of X-type logical operators, in ker(HZ)
small.logical_z           # (k, n) basis of Z-type logical operators, in ker(HX)
small.is_connected()      # connectivity of the Tanner graph
small.exact_distance()    # [[4, 2]] via ilp: d = 2 (exact)
```

## Trivariate bicycle codes

```python
code3 = qudis.trivariate_bicycle_code(
    3, 3, 2,
    A=[(1, 0, 0), (0, 1, 0), (0, 0, 1)],
    B=[(2, 0, 0), (0, 2, 0), (0, 0, 1)],
    qudit=3,
)
```

The old dict-based interface is still available:
`qudis.get_bicycle_code({"ell": 4, "m": 3, "A": [...], "B": [...], "qudit": 3})` returns `(HX, HZ)`
(`get_trivariate_bicycle_code` additionally takes `"s"`).

## Low-level API: one logical operator at a time

Both methods find the lightest `x` with `stab @ x = 0` and `logical . x != 0 (mod q)`. For a
CSS code, `stab=code.hx` with an X-type logical (`code.logical_x[i]`) bounds Z-type logical
operators, and vice versa; the code-level functions do this for every logical operator and take the minimum.

```python
r = qudis.bposd_distance(code.hx, code.logical_x[0], code.qudit, num_trials=20, seed=0)
r.upper_bound, r.witness

r = qudis.ilp_distance(code.hx, code.logical_x[0], code.qudit,
                       upper_bound=r.upper_bound, witness=r.witness,  # warm start
                       max_time=30)
r.exact, r.lower_bound, r.upper_bound
```

## Adding your own distance method

A method is a function with the signature
`kernel(stab, logical, qudit, *, upper_bound=None, witness=None, max_time=None, **options) -> DistanceResult`.
Register it and it works at the code level, including `time_limit` and cutoffs:

```python
def my_method(stab, logical, qudit, *, upper_bound=None, witness=None, max_time=None, **options):
    ...
    return qudis.DistanceResult("my_method", upper_bound=w, lower_bound=1, witness=x, status="heuristic")

qudis.register_method("my_method", my_method)
qudis.code_distance(code, "my_method")
```

## Notes and limitations

* `q` must be prime (prime-power qudits need GF(p^m) arithmetic and are rejected with an error).
* BP and OSD are pure Python/NumPy for now, so large codes are slow; the exact ILP is usually the
  bottleneck for big codes.
* The ILP uses `threads=1` by default to avoid a CBC race condition.

## Running the tests

```bash
pip install -e ".[dev]"
pytest
```

## Research papers referenced and used here

[Sequences of Bivariate Bicycle Codes from Covering Graphs](https://arxiv.org/abs/2511.13560)

[Qudit LDPC codes](https://arxiv.org/abs/2510.06495)

[Decoding Algorithms for Nonbinary LDPC Codes Over GF(q)](https://www.researchgate.net/publication/3162248_Decoding_Algorithms_for_Nonbinary_LDPC_Codes_Over_GFq)

## Todo in order of priority
-> Rewrite BP-OSD and ILP in Rust.
-> Add MaxSAT based decoder. 
-> Add ISD based distance estimator (similar to QDistRnd)
-> Potentially add GPU acceleration for ISD (similar to yarn)

## AI use disclosure
GitHub Copilot was used to package this into a Python package. ILP and BP-OSD code were written line by line but with some assistance (and checking) from Claude. Tests were written by AI. Better error handling was also added by AI (mostly GitHub Copilot).

## Some interesting experiments 
### Speeding up exact ILP 
Warm starting ILP makes it faster, another thing I tried was reformulating in terms of feasibility ILP instead of optimisation ILP and doing a binary search over weights upto the bound given by BP-OSD. This unfortunately made things slower.
### Are qudit bivariate-bicycle codes any better than qubit ones in terms of operational efficiency?
This was a problem I briefly posed to Dr. Pradeep Niroula of Magic State Labs. He used his custom fine-tuned AI agents to conclude that the answer was _probably not_. 