"""Checks added for the revision of 'Online matching in growing random trees'.

Run python revision_checks.py [--quick]. No random inputs are used.
Exact tests use labeled histories with memoization and rational arithmetic.
The ODE calculation is numerical. The analytic tail estimates bound truncation,
not floating-point or integration error. Outputs are written next to this file.
"""
import os
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
import argparse
import csv
from fractions import Fraction as F
from functools import lru_cache
from math import exp
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp

OUT = Path(__file__).resolve().parent


def probs(n, law):
    if law == 'uniform':
        return [F(1, n)] * n
    assert law in ('young', 'old')
    return [F(2 * (i if law == 'young' else n+1-i), n*(n+1))
            for i in range(1, n+1)]


def enumerate_labeled(N, law, greedy=False):
    """Branch on the parent and both feasible actions, with no price ansatz.

    The tuple records child counts, the mask marks matched vertices.
    For ordinary degree the edge (1,2) is deterministic and is offered.
    A numeric law is the rooted affine parameter alpha.
    """
    @lru_cache(None)
    def visit(children, mask):
        n = len(children)
        if n == N:
            return F(0)
        if law == 'degree':
            weights = [d + int(i > 0) for i, d in enumerate(children)]
            if n == 1:
                weights[0] = 1
        elif isinstance(law, str):
            weights = probs(n, law)
        else:
            weights = [1 + law*d for d in children]
        total = sum(weights)
        result = F(0)
        for i, w in enumerate(weights):
            after = list(children) + [0]
            after[i] += 1
            state = tuple(after)
            if mask & (1 << i):
                payoff = visit(state, mask)
            else:
                accept = 1 + visit(state, mask | (1 << i) | (1 << n))
                payoff = accept if greedy else max(accept, visit(state, mask))
            result += F(w, total) * payoff
        return result
    result = visit((0,), 0)
    visit.cache_clear()
    return result


def label_dp(N, law):
    q = [F(0)] * N
    c = F(0)
    cutoffs = []
    for n in range(N-1, 0, -1):
        p = probs(n, law)
        c += q[-1]
        a = 1-q[-1]
        ok = [i+1 for i in range(n) if q[i] <= a]
        if law != 'old':
            assert len(ok) == n
        else:
            assert ok == list(range(n+1-len(ok), n+1))
        cutoffs.append(min(ok, default=n+1))
        q = [v + r * max(F(0), a-v) for v, r in zip(q, p)]
        assert all(0 <= v <= 1 for v in q)
        assert sorted(q, reverse=(law == 'old')) == q
        if n > 1 and law != 'old':
            assert q[-1] + q[-2] <= 1
    return c+q[0], cutoffs[::-1]


def affine_dp(N, law):
    """Class k means k-1 children in the rooted model, degree in the seed model."""
    if N == 1:
        return F(0)
    ordinary = (law == 'degree')
    q = [F(0)] * (N+1)
    c = F(0)
    later = N
    for n in range(N-1, int(ordinary), -1):
        top = n-int(ordinary)
        c += q[1]
        a = 1-q[1]
        w = [F(k,2*(n-1)) if ordinary else F(1+law*(k-1), n+law*(n-1))
             for k in range(1, top+1)]
        K = sum(q[k+1] <= a for k in range(1,top+1))
        assert K <= later
        later = K
        row = [F(0)] + [q[k]+r*(max(a, q[k+1])-q[k]) for k,r in enumerate(w,1)]
        assert all(q[k] <= row[k] <= 1 for k in range(1,top+1))
        assert row == sorted(row)
        q = row
    if ordinary:
        return c + max(F(1), 2*q[1])
    return c + q[1]


def exact_tests():
    rows = []
    for law in ('uniform', 'young', 'old', 'degree', F(0), F(1,2), F(1), F(2)):
        for N in range(1,8):
            opt = enumerate_labeled(N,law)
            greedy = enumerate_labeled(N,law,True)
            if law in ('uniform', 'young', 'old'):
                dp, cutoffs = label_dp(N,law)
                if law != 'old':
                    assert opt == greedy
                if N == 4 and law == 'old':
                    assert (opt,greedy,cutoffs) == (F(25,18),F(21,18),[2,1,1])
            else:
                dp = affine_dp(N,law)
            assert dp == opt
            if law == 'degree':
                assert (greedy < opt) == (N == 7)
            if N == 4 and not isinstance(law,str):
                assert (opt-greedy) == law/((2+law)*(3+2*law))
            if N == 4 and law == F(1):
                assert (opt, greedy) == (F(19,15), F(6,5))
            rows.append([law if isinstance(law,str) else 'alpha='+str(law),
                         N,opt,dp,greedy,opt-greedy])
    with (OUT/'revision_exact.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['law','N','opt_enumeration','opt_recursion','greedy','gain'])
        writer.writerows(rows)
    print('Exact enumeration and independent recursions agree for all',len(rows),'cases.')


def density(L, boundary, T=24., tol=1e-11):
    """Integrate the PORT equations and the discounted first coordinate."""
    rates = np.arange(1,L+1,dtype=float)*0.5
    def rhs(t,y):
        d = np.empty_like(y)
        d[:L-1] = np.maximum(1.-y[0], y[1:L])
        d[L-1] = max(1.-y[0], boundary)
        d[:L] -= y[:L]
        d[:L] *= rates
        d[L] = exp(-t)*y[0]
        return d
    sol = solve_ivp(rhs,(0.,T),np.zeros(L+1),method='DOP853',
                    rtol=tol,atol=tol/100.,t_eval=[T])
    assert sol.success
    return [L,boundary,T,tol,sol.y[L,-1],2/((L+1)*(L+2)),exp(-T)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true')
    args=parser.parse_args()
    exact_tests()
    levels = (100,) if args.quick else (200,1000,4000)
    with (OUT/('quick_ode.csv' if args.quick else 'revision_ode.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['L','boundary','T','rtol','density_estimate','class_bound','time_bound'])
        for L in levels:
            for boundary in (0,1):
                row=density(L,boundary)
                print(row,flush=True)
                w.writerow(row)
        if not args.quick:
            for boundary in (0,1):
                row=density(4000,boundary,tol=2e-12)
                print(row,flush=True)
                w.writerow(row)


if __name__ == '__main__':
    main()
