"""Capacitated assignments by small connected components.

For a chosen set S, service in one sitting is the minimum, over T contained
in S, of the seats in S outside T plus the weight of homes reaching T.
This is the capacity of a minimum cut in the bipartite assignment graph.
Enumeration gives attainable weights for every site count. District-local
components reduce to one curve. Cross-district components keep explicit
sites and flows in the common-rate calculation.
"""

from collections import defaultdict
import warnings
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, diags, hstack, vstack


def parts(A, w, home, seats):
    groups = defaultdict(float)
    root = {}

    def find(i):
        if i not in root:
            root[i] = i
        if root[i] != i:
            root[i] = find(root[i])
        return root[i]

    for i, h in enumerate(home):
        site_set = tuple(A.indices[A.indptr[i] : A.indptr[i + 1]])
        if not site_set:
            continue
        groups[h, site_set] += w[i]
        for j in site_set:
            root[find(j)] = find(site_set[0])
    components = defaultdict(list)
    for (h, s), mass in groups.items():
        components[find(s[0])].append((h, s, mass))
    output = []
    for records in components.values():
        sites = sorted({j for h, s, v in records for j in s})
        zones = set(h for h, s, v in records)
        assert len(sites) <= 16
        bit = {j: 1 << k for k, j in enumerate(sites)}
        codes = np.arange(1 << len(sites))
        factors = (codes[:, None] & (1 << np.arange(len(sites)))) > 0
        seatsum = factors @ seats[sites]
        cover = np.zeros(len(codes))
        for h, s, v in records:
            cover[(codes & sum(bit[j] for j in s)) != 0] += v
        # Subset minimum of cover(T) minus seats(T).
        bound = cover - seatsum
        for j in range(len(sites)):
            include = codes[(codes & (1 << j)) != 0]
            bound[include] = np.minimum(bound[include], bound[include ^ (1 << j)])
        value = np.maximum(0.0, seatsum + bound)
        output.append((sites, zones, factors, factors.sum(axis=1), value))
    return output


def merge(curve, top):
    out = curve.copy()
    for count in range(1, len(top)):
        out[count:] = np.maximum(out[count:], curve[:-count] + top[count])
    return out


def solve(parts_, A, w, home, denom, capacity, allowed, K):
    n = len(denom)
    curves = np.zeros((n, K + 1))
    shared = np.zeros(len(allowed), bool)
    all_sites = np.zeros(K + 1)
    for sites, zones, factors, sizes, value in parts_:
        active = allowed[sites]
        num = active.sum()
        if not num:
            continue
        valid = ~factors[:, ~active].any(axis=1)
        top = np.zeros(num + 1)
        np.maximum.at(top, sizes[valid], value[valid])
        all_sites = merge(all_sites, top)
        if len(zones) == 1:
            h = next(iter(zones))
            curves[h] = merge(curves[h], top)
        else:
            shared[sites] = active
    individual = 100 * curves / denom[:, None]
    if not shared.any():
        # Cover the currently least-served district with one more site.
        # All curves are monotone, including across a plateau.
        counts = np.zeros(n, dtype=int)
        for _ in range(K):
            h = np.argmin(individual[np.arange(n), counts])
            counts[h] += 1
        return all_sites[K], individual[np.arange(n), counts].min()
    common = A[:, shared]
    active = common.getnnz(axis=1) > 0
    common = common[active]
    group = home[active]
    mass = w[active]
    seats = capacity[shared]
    upper = np.min(100 * (curves[:, -1] + np.bincount(group, weights=mass, minlength=n)) / denom)
    if upper < 1.0e-12:
        return all_sites[K], 0.0
    # One binary choice per district and count on its local response curve.
    # Options beyond the first reaching the global upper bound are dominated.
    district = []
    count = []
    values = []
    for h, row in enumerate(curves):
        for j, v in enumerate(row):
            if j and v <= row[j - 1]:
                continue
            district.append(h)
            count.append(j)
            values.append(v)
            if 100 * v >= upper * denom[h]:
                break
    t = len(values)
    i, j = common.nonzero()
    b = common.shape[1]
    m = len(i)

    def zeros(k, l):
        return csr_matrix((k, l))

    def incidence(vector, k):
        return csr_matrix(
            (np.ones(len(vector)), (vector, np.arange(len(vector)))), shape=(k, len(vector))
        )

    choose = incidence(district, n)
    origin = incidence(i, len(mass))
    venue = incidence(j, b)
    geography = incidence(group[i], n)
    score = choose @ diags(values)
    arc = np.minimum(mass[i], seats[j])
    Aeq = hstack([choose, zeros(n, b + m + 1)])
    constraints = [
        hstack([csr_matrix(np.array(count)[None, :]), np.ones((1, b)), zeros(1, m + 1)]),
        hstack([zeros(len(mass), t + b), origin, zeros(len(mass), 1)]),
        hstack([zeros(b, t), -diags(seats), venue, zeros(b, 1)]),
        hstack([zeros(m, t), -diags(arc) @ venue.T, diags(np.ones(m)), zeros(m, 1)]),
        hstack([-score, zeros(n, b), -geography, csr_matrix(denom[:, None] / 100)]),
    ]
    rhs = np.r_[K, mass, np.zeros(b + m + n)]
    limits = (np.zeros(t + b + m + 1), np.r_[np.ones(t + b), arc, upper])
    opts = dict(
        mip_rel_gap=0.0,
        mip_abs_gap=1.0e-10,
        primal_feasibility_tolerance=1.0e-9,
        mip_feasibility_tolerance=1.0e-9,
        time_limit=90,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*", category=RuntimeWarning
        )
        r = milp(
            c=np.r_[np.zeros(t + b + m), -1.0],
            integrality=np.r_[np.ones(t + b), np.zeros(m + 1)],
            bounds=Bounds(*limits),
            constraints=[
                LinearConstraint(Aeq, 1.0, 1.0),
                LinearConstraint(vstack(constraints), -np.inf, rhs),
            ],
            options=opts,
        )
    if not r.success:
        raise RuntimeError(r.message)
    chosen = r.x[:t] > 0.5
    used = r.x[t : t + b] > 0.5
    x = r.x[t + b : -1]
    assert (choose @ chosen == 1).all() and np.dot(chosen, count) + used.sum() <= K
    assert (
        (x >= -1.0e-7).all()
        and (origin @ x <= mass + 2.0e-5).all()
        and (venue @ x <= seats * used + 2.0e-5).all()
    )
    rate = (100 * (score @ chosen + geography @ x) / denom).min()
    assert abs(rate + r.fun) < 1.0e-7
    return all_sites[K], max(0.0, float(rate))
