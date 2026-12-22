"""Exact maximum-coverage comparisons with residential non-displacement.

Siting outcomes are always recomputed on the uncompressed incidence matrix.
Only feasible reach sets enter the model. Sites have unit counts, not costs.
"""

import itertools
import warnings
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix, eye, hstack, vstack


class Cover:
    def __init__(self, a, w):
        self.a = csr_matrix(a, dtype=bool)
        self.w = np.asarray(w, dtype=float)
        assert len(w) == self.a.shape[0] and (self.w >= 0).all()
        # Rows sharing the same site set can be kept together under union coverage.
        rows = np.flatnonzero(self.a.getnnz(axis=1) > 0)
        patterns = {}
        self.idx = np.full(len(w), -1, int)
        for i in rows:
            links = tuple(self.a.indices[self.a.indptr[i] : self.a.indptr[i + 1]])
            self.idx[i] = patterns.setdefault(links, len(patterns))
        flat = [(i, k) for keys, i in patterns.items() for k in keys]
        self.n = self.a.shape[1]
        self.p = len(patterns)
        self.hit = csr_matrix(
            (np.ones(len(flat)), ([v[0] for v in flat], [v[1] for v in flat])),
            shape=(self.p, self.n),
        )
        self.coverage = hstack([-self.hit, eye(self.p)], format="csr")
        self.count = csr_matrix(np.r_[np.ones(self.n), np.zeros(self.p)][None, :])
        self.integrality = np.r_[np.ones(self.n), np.zeros(self.p)]

    def group(self, w):
        return np.bincount(self.idx + 1, weights=w, minlength=self.p + 1)[1:]

    def reach(self, sites):
        return self.a[:, np.asarray(sites, dtype=int)].getnnz(axis=1) > 0

    def solve(
        self,
        k,
        allowed=None,
        protect=None,
        score=None,
        floor=None,
        minimum=False,
        quotas=None,
        site_cost=None,
    ):
        if allowed is None:
            allowed = np.ones(self.n, bool)
        if protect is None:
            protect = np.zeros(len(self.w), bool)
        if score is None:
            score = self.w
        assert not np.any(protect & (self.idx < 0))
        demand = self.group(protect) > 0
        obj = self.group(score)
        if not (np.any(obj) or demand.any() or floor is not None):
            return np.array([], int), np.zeros(len(score), bool), 0.0
        lower = np.r_[np.zeros(self.n), demand.astype(float)]
        upper = np.r_[np.asarray(allowed, float), np.ones(self.p)]
        block = [self.count, self.coverage]
        lo = [np.r_[0.0], np.full(self.p, -np.inf)]
        hi = [np.r_[k], np.zeros(self.p)]
        if np.any(obj < 0):
            # When minimising incidental coverage we must also enforce y_i >= x_j
            # on each reachable pair. Otherwise a reached origin could go uncounted.
            profile, site = self.hit.nonzero()
            size = len(site)
            pairs = csr_matrix(
                (
                    np.tile([1.0, -1.0], size),
                    (
                        np.repeat(np.arange(size), 2),
                        np.column_stack([site, self.n + profile]).ravel(),
                    ),
                ),
                shape=(size, self.n + self.p),
            )
            block.append(pairs)
            lo.append(np.full(size, -np.inf))
            hi.append(np.zeros(size))
        if quotas is not None:
            for sites, n in quotas:
                block.append(csr_matrix(np.r_[np.asarray(sites, float), np.zeros(self.p)][None, :]))
                lo.append(np.r_[n])
                hi.append(np.r_[n])
        floors = [] if floor is None else (floor if isinstance(floor, list) else [floor])
        for weight, b in floors:
            block.append(csr_matrix(np.r_[np.zeros(self.n), self.group(weight)][None, :]))
            lo.append(np.r_[max(0, b - 1e-7)])
            hi.append(np.r_[np.inf])
        costs = np.ones(self.n) if site_cost is None else np.asarray(site_cost, float)
        assert costs.shape == (self.n,) and (costs >= 0).all()
        assert site_cost is None or minimum
        c = np.r_[costs, np.zeros(self.p)] if minimum else np.r_[np.zeros(self.n), -obj]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Unrecognized options detected.*",
                category=RuntimeWarning,
            )
            problem = dict(
                c=c,
                integrality=self.integrality,
                bounds=Bounds(lower, upper),
                constraints=LinearConstraint(
                    vstack(block, format="csr"), np.concatenate(lo), np.concatenate(hi)
                ),
                options={
                    "mip_rel_gap": 0.0,
                    "time_limit": 90,
                    "mip_feasibility_tolerance": 1e-9,
                    "primal_feasibility_tolerance": 1e-9,
                    "mip_abs_gap": 1e-8,
                },
            )
            res = milp(**problem)
            if not res.success and res.status == 2:
                # With tight weighted floors, independently recheck an infeasibility
                # report before interpreting it. Keep the original absolute tolerance.
                problem["options"]["presolve"] = False
                res = milp(**problem)
        if not res.success:
            raise RuntimeError(res.message)
        x = np.flatnonzero(res.x[: self.n] > 0.5)
        y = self.reach(x)
        assert len(x) <= k and np.all(allowed[x]) and np.all(y[protect])
        if quotas is not None:
            for sites, n in quotas:
                assert sites[x].sum() == n
        for weight, b in floors:
            assert weight[y].sum() >= b - 2e-5
        value = costs[x].sum() if minimum else score[y].sum()
        assert abs(value - (res.fun if minimum else -res.fun)) < 2e-5, (
            value,
            res.fun,
            res.message,
            np.max(np.abs(res.x[: self.n] - np.round(res.x[: self.n]))),
        )
        assert res.mip_gap is None or res.mip_gap <= 1e-7
        return x, y, float(value)


def self_test():
    rng = np.random.default_rng(937)
    tests = 0
    for n in range(2, 10):
        for k in range(1, min(4, n) + 1):
            a = rng.uniform(size=(25, n)) < 0.22
            w = rng.random(25)
            m = Cover(a, w)
            allowed = rng.random(n) > 0.4
            if not allowed.any():
                allowed[0] = 1
            keep = a[:, np.flatnonzero(allowed)[0]]
            combos = [x for j in range(k + 1) for x in itertools.combinations(range(n), j)]
            for mask, required in [
                (allowed, np.zeros(len(w), bool)),
                (np.ones(n, bool), keep),
            ]:
                options = []
                for x in combos:
                    if not mask[list(x)].all():
                        continue
                    y = np.any(a[:, list(x)], axis=1)
                    if np.all(y[required]):
                        options.append((w[y].sum(), len(x)))
                sol = m.solve(k, mask, required)
                assert abs(max(v for v, j in options) - sol[2]) < 1e-6
                assert m.solve(k, mask, required, minimum=True)[2] == min(j for v, j in options)
                tests += 2
    return tests
