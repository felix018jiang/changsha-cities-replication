"""Small instances of the seating model verified without the component reduction.
For each feasible subset of sites, solve continuous transport from homes to sites.
Compare the best total and the best common district rate with the main code.
"""

from itertools import combinations
import numpy as np
from scipy.sparse import csr_matrix
from scipy.optimize import linprog
from seat_bounds import parts, solve


def by_enumeration(A, w, h, pop, cap, allowed, K):
    value = rate = 0.0
    for n in range(1, K + 1):
        for selected in combinations(np.flatnonzero(allowed), n):
            S = np.array(selected)
            i, j = A[:, S].nonzero()
            if not len(i):
                continue
            # Last variable is the common rate, measured as a proportion.
            x = np.zeros((len(w) + n + len(pop), len(i) + 1))
            arc = np.arange(len(i))
            x[i, arc] = 1.0
            x[len(w) + j, arc] = 1.0
            x[len(w) + n + h[i], arc] = -1.0
            x[-len(pop) :, -1] = pop
            b = np.r_[w, cap[S], np.zeros(len(pop))]
            calc = linprog(np.r_[-np.ones(len(i)), 0.0], A_ub=x, b_ub=b, method="highs")
            common = linprog(np.r_[np.zeros(len(i)), -1.0], A_ub=x, b_ub=b, method="highs")
            assert calc.success and common.success
            value = max(value, -calc.fun)
            rate = max(rate, -100 * common.fun)
    return value, rate


def check():
    rng = np.random.default_rng(6812)
    count = 0
    for coupling in ["separate", "one_crossing", "many"]:
        for rep in range(10):
            n = 6
            A = rng.random((18, n)) < 0.32
            home = np.arange(len(A)) % 3
            if coupling != "many":
                A &= home[:, None] == np.arange(n) % 3
            if coupling == "one_crossing":
                A[0, 1] = A[1, 1] = True
            weights = rng.uniform(0.2, 30.0, len(A))
            demand = np.bincount(home, weights=weights) + rng.uniform(0.0, 60.0, 3)
            capacity = rng.integers(1, 30, n).astype(float)
            locations = rng.random(n) < 0.8
            K = 1 + rep % 4
            ref = by_enumeration(A, weights, home, demand, capacity, locations, K)
            matrix = csr_matrix(A)
            info = parts(matrix, weights, home, capacity)
            candidate = solve(info, matrix, weights, home, demand, capacity, locations, K)
            np.testing.assert_allclose(candidate, ref, atol=1.0e-7, rtol=0.0)
            count += 2
    return count


if __name__ == "__main__":
    print(check(), "seating objectives matched exhaustive choices with continuous assignment.")
