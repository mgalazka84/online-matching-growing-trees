# Online matching in growing random trees

Numerical code and data · **v2.0** · Marek Gałązka and Hanna Wdowicka

This repository accompanies *Online matching in growing random trees: how attachment shapes optimal decisions*. The revision adds exact checks for parent-label and degree-based models and a numerical evaluation of the limiting optimal matching density in a plane-oriented recursive tree (PORT).

## Reproduce the results

Use a fresh copy of the repository and a Python environment with the packages listed in [requirements.txt](requirements.txt). The reference calculations used Python 3.12.16 on Linux. Run these commands in the repository root with Python assertions enabled.

```sh
python -m pip install -r requirements.txt
python reproduce.py
python audit.py --full
python revision_checks.py
```

All inputs are included. The scripts use deterministic calculations. They overwrite their output files, so keep a separate copy of the published files for comparison. The audit reads the finite-horizon results from the preceding step. Floating-point results may vary in the last digits across platforms.

To reproduce only Table 3 and the small examples, run `python revision_checks.py` after installing the dependencies. For the finite-horizon study, `python reproduce.py` generates the two figures, all eight rows of Table 2, the threshold sequence at N = 10,000 and the integral for the three-phase policy.

## Index of results

| Manuscript location | Method and outputs |
| --- | --- |
| Sections 4 and 6.1 | `revision_exact.csv` compares exact optima with the corresponding Bellman recursions, alongside Greedy and the gain. |
| Section 5 | `deferral_exact_checks.csv` compares rational forward and backward expectations. `numerical_verification.json` includes the 60- and 80-digit quadratures. |
| Section 6 | `age_bias_checks.csv` contains finite-horizon expectations for the two age kernels. |
| Table 2 and Figure 1 | `finite_horizon_density.csv` and `policy_comparison.pdf` report the three online policies for eight horizons from 100 to 80,000. The offline line is a limiting benchmark. |
| Figure 2 | `thresholds_N10000.csv`, `threshold_first_admission.csv` and `pa_threshold.pdf` give the threshold sequence and the first ten admission times. |
| Table 3 | `revision_ode.csv` records truncation levels, boundary values, integration settings, computed values and analytic tail bounds. |
| Additional checks | `small_horizon_exact.csv` covers the original PORT tests. `audit_results.json` records the independent audit. |

Both figures are supplied in PDF, EPS and PNG.

## Exact small instances

`revision_checks.py` uses exact fractions for all N from 1 through 7. It enumerates labeled states and feasible actions independently of the coefficient recursion. The eight settings are uniform, recent-label bias (`young`, Model N), age-proportional bias (`old`, Model O), ordinary degree and rooted α = 0, 1/2, 1, 2. Uniform attachment is included through both recursions as a consistency check. All 56 comparisons agree. For ordinary degree, the deterministic first edge is offered once and later parents are sampled proportionally to their ordinary degrees. For rooted affine attachment, a vertex with k − 1 children has weight 1 + α(k − 1). In Model O at N = 4 the gain is 2/9. Under ordinary degree the first strict gain is 1/120 at N = 7.

## Limiting PORT density and Table 3

The script `revision_checks.py` integrates the first L equations of Theorem 4.4 and the discounted first coordinate to T = 24. It uses DOP853 with relative tolerance 1e-11 and absolute tolerance 1e-13 at L = 200, 1,000 and 4,000. For each level the omitted coordinate is held at either zero or one. Table 3 uses these first six rows. The last two rows repeat L = 4,000 with both tolerances divided by five.

| L | Boundary 0 | Boundary 1 | Upper bound on class truncation error |
| ---: | ---: | ---: | ---: |
| 200 | 0.256919009 | 0.256931605 | 4.93 × 10⁻⁵ |
| 1,000 | 0.256930229 | 0.256930737 | 2.00 × 10⁻⁶ |
| 4,000 | 0.256930699 | 0.256930731 | 1.25 × 10⁻⁷ |

The analytic bounds 2/((L + 1)(L + 2)) and exp(−T) cover the class and time tails, respectively. They exclude roundoff and numerical integration error. The two boundary choices test sensitivity and need not bracket the limit. The estimate 0.2569307 is numerical. Theorem 4.4 proves existence of the limit.

For a quick check, `python revision_checks.py --quick` repeats all 56 exact tests and only uses L = 100 for the differential equations. It writes `quick_ode.csv` and leaves `revision_ode.csv` intact.

## Finite-horizon calculations

The default horizons can also be given explicitly.

```sh
python reproduce.py --horizons 100 500 1000 5000 10000 20000 40000 80000
```

Choose a different figure horizon with `--threshold-horizon N`, or a different
output directory with `--output-dir PATH`. Output files in that directory are
overwritten. Choosing a custom horizon list replaces the density table with that selection. No random sampling is used. Phase boundaries use exact integer floors, computed from rational parameters.

### PORT model and indices

PORT starts with one unmatched root with attachment weight 1. Each new
vertex has weight 1 and chooses its parent with probability proportional to
the parent's current weight. The parent's weight then increases by 1. Thus
the weight of a vertex is 1 plus its number of children, and the total weight
with n vertices present is 2n − 1. Accepting an arriving feasible edge makes
its two endpoints matched permanently; rejecting it is irreversible.

The horizon N is the total number of vertices. The index n denotes the time
**before arrival n + 1**. In the manuscript's notation the additional-reward
value is

    V_n(x) = c_n + sum_k beta[n,k] x_k,

with c_N = 0 and beta[N,k] = 0. The code implements

    c_n = c_(n+1) + beta[n+1,1],
    beta[n,k] = beta[n+1,k]
                + k/(2n-1) * (max(1-beta[n+1,1], beta[n+1,k+1])
                              - beta[n+1,k]).

The optimal expectation from the initial root is c_1 + beta[1,1]. A feasible
edge arriving at n + 1 is accepted when

    beta[n+1,k+1] + beta[n+1,1] <= 1.

Consequently K_n is the number of weights k in {1,...,n} satisfying this
inequality. Acceptance is chosen on exact ties. `thresholds_N10000.csv`
contains the integer K_n values obtained with floating-point coefficients,
together with n and n/N. It is a complete finite-horizon table, not samples
from a limiting curve. Floating-point decisions near ties are not certified
using interval arithmetic.

The implementation uses a coefficient vector, a temporary vector, a vector
of weights, and optionally an array of thresholds. Its storage is O(N) and
its number of arithmetic operations is O(N²). NumPy evaluates each row using
vectorized operations. This is arithmetic complexity, not a bound on the
bit complexity of exact rational evaluation.

### Independent checks and numerical accuracy

For N = 1,...,6, `exhaustive_value` enumerates the labeled vertex weights,
matched-vertex mask, parent choices, and legal accept/reject actions. It
uses Python's exact `Fraction` arithmetic. It does not assume the affine
Bellman representation or a threshold policy. The computed optimum equals
the rational affine recurrence at each checked horizon. Forced greedy
enumeration also equals the separate closed formula. In particular,

    OPT_4 = 19/15,     E[M_4^Greedy] = 6/5.

For larger N, the reported optimal expectations are float64 evaluations of
the exact Bellman recurrence. The phrase “exact dynamic program” describes
the recurrence, not the rounding of the reported decimal values.

The greedy expectation is evaluated from its exact formula (N >= 3):

    E[M_N^Greedy] = N/4 + (1/8) * (1 + 3/(2N-3)).

The special cases N = 1 and N = 2 give 0 and 1 respectively. The limiting
greedy density is 1/4.

`deferred_density` evaluates the displayed one-dimensional formula for
Gamma(3/20,9/20) with `mpmath` at 60 and 80 decimal working digits. The
values must agree within 10^(-45). This stability check is numerical and
does not replace the manuscript's analytic strict-improvement proof. The
stored result is approximately 0.2553816838760049420547.

Theorem 4.4 establishes convergence of the optimal density, and Corollary 4.5 describes the switching times. The finite-horizon plots show the values computed for each horizon.

### Three-phase policy comparison

`deferred_value` evaluates DG(3/20,9/20) at the same finite horizons as the
optimum. It replaces the maximum in the affine backward recurrence with
the prescribed action: reject all feasible edges for n < floor(3N/20),
accept only weight-1 unmatched parents until n = floor(9N/20), and then
accept every feasible edge. The root state and time convention are the
same as for the optimal-policy calculation.

`deferred_forward_exact` independently evolves expected unmatched counts
using the forward weight-class equations. Exact forward and backward
rational expectations agree for every N = 1,...,40, both for (a,b) =
(3/20,9/20) and (1/3,2/3); the latter exercises all three phases at small
horizons. Float64 backward values are also compared with these rational
values to absolute tolerance 1e-11. Larger-horizon fixed-policy expectations
are checked not to exceed the computed optimum.

`policy_comparison.pdf` plots the finite-horizon optimal, deferral and greedy
expectations per vertex on logarithmic horizon axes. The upper panel adds
the offline limiting density exp(-2*pi/(3*sqrt(3))) as a reference. This is
not the finite-horizon offline expectation and is not an error bound.
The lower panel enlarges the three online curves. The plot does not add an
extrapolated optimal limit. Connecting lines guide the eye between computed
horizons. PDF and EPS are vector output; PNG previews use 300 dpi.

## Extended audit

```sh
python audit.py --full
```

This adds independent forward calculations and exact algebraic checks. It writes
`audit_results.json` and `age_bias_checks.csv`. Omitting `--full` limits the
recomputation of stored PA table rows to N <= 10000; the other checks still run.
The original six-horizon checks in `reproduce.py` remain available. The audit
extends labeled-state enumeration to N = 7 for preferential attachment and to
N = 8 for uniform and both age-biased models. It also checks rational threshold
monotonicity through N = 50, forward/backward policy values at five horizons
through N = 10000, all stored thresholds, and 490 exact affine greedy means.

The five-class certificate is reconstructed in the exact ring
Q[sqrt(3), sqrt(5)], including coefficients obtained by a separate power-series
expansion. Rational square and logarithm bounds imply

    Gamma(3/20,9/20) > 157867192519/630000000000 > 0.2505828.

This is an exact algebraic check of the certificate in the proof. It is distinct
from the high-precision numerical estimate 0.255381683876... .
The age-bias CSV gives deterministic marginal-probability calculations through
N = 20000. These finite values approach the proved limits; they do not prove
convergence by themselves. No formal proof assistant is used.

## Citation

Marek Gałązka and Hanna Wdowicka (2026). *Online matching in growing random trees: Numerical code and data*, version 2.0. GitHub. See [CITATION.cff](CITATION.cff) for citation metadata.
