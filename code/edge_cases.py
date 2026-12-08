#!/usr/bin/env python3
"""Validation of the forest program of Theorem 5 on degenerate single-product instances (Section 6).

A seeded family of small instances (|I|<=7, |J|<=3, |K|<=6) is generated class by class, 15 classes with
100 instances each (instance t of class number ci uses random.Random(90000 + 1000 ci + t)). Every instance is solved by
  (1) the C++ forest program (code/build/mp_forest_dp; an absent arc is a negative cost in the PSC file;
      with MPDP_TRACE set it prints the value of every mode vector it runs),
  (2) complete enumeration of all designs (Y,Z), including Y and Z empty, each priced by an integral
      successive-shortest-path min-cost flow in exact integer arithmetic (independent code, no LP solver),
  (3) complete enumeration of all designs priced by a HiGHS transport LP (scipy.optimize.linprog, presolve off),
  (4) the HiGHS MILP (C1)-(C4) with aggregated linking, absent arcs fixed to zero by their upper bound.
Values are compared as integers: (1) and (2) are exact integers, (3) and (4) are floats that must lie within TOL
of an integer (the largest deviation is recorded) and are then rounded; infeasibility must be reported by all four.
Ground-truth modes: for every optimal design found by (2), each depot is labelled closed / saturated (flow = p_j) /
free (0 < flow < p_j) / idle (open, flow 0) from the min-cost flow of that design.
DP modes: the mode vectors (s = saturated, f = free) whose traced value equals the DP optimum.
Output: data/edge_cases.csv (one row per instance; override with EDGE_OUT), PSC files in data/instances/edge/.
Usage: python3 code/edge_cases.py [n_per_class]   (the paper uses 100, the default)"""
import os, sys, random, subprocess, csv, time, itertools
from collections import deque
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BIN = os.environ.get('MPDP_BIN', os.path.join(HERE, 'build', 'mp_forest_dp'))
OUT = os.environ.get('EDGE_OUT', os.path.join(ROOT, 'data', 'edge_cases.csv'))
INST_DIR = os.path.join(ROOT, 'data', 'instances', 'edge')
MODES_BASE = 2      # modes per depot of the program (Theorem 5): saturated or free
INF = None          # absent arc marker in Python instances
BASE_SEED = 90000
TOL = 1e-4        # a HiGHS float is accepted as the integer it rounds to if it lies within TOL of it; max deviations are recorded

# ----------------------------------------------------------------------------------------------- generators
def _costs(rng, I, J, K, rI, rK, vals):
    """rows/cols with at most rI distinct factory rows and rK distinct customer columns drawn from vals."""
    rows = [tuple(rng.choice(vals) for _ in range(J)) for _ in range(rI)]
    cols = [tuple(rng.choice(vals) for _ in range(J)) for _ in range(rK)]
    c = [list(rows[rng.randrange(rI)]) for _ in range(I)]
    cc = [cols[rng.randrange(rK)] for _ in range(K)]
    d = [[cc[k][j] for k in range(K)] for j in range(J)]
    return c, d

def base(rng, general=False, vals=None):
    J = rng.choice([1, 2, 2, 3, 3]); I = rng.randint(1, 7); K = rng.randint(1, 6)
    vals = vals or list(range(1, 10))
    if general and J <= 2:
        rI, rK = I, K
    else:
        rI, rK = rng.randint(1, min(I, 3)), rng.randint(1, min(K, 3))
    c, d = _costs(rng, I, J, K, rI, rK, vals)
    q = [rng.randint(1, 3) for _ in range(K)]; D = sum(q)
    b = [rng.randint(1, max(1, D)) for _ in range(I)]
    p = [rng.randint(max(1, D // 3), max(1, D)) for _ in range(J)]
    f = [rng.randint(0, 20) for _ in range(I)]; g = [rng.randint(0, 30) for _ in range(J)]
    return dict(f=f, g=g, b=b, p=p, q=q, c=c, d=d)

def make(cls, rng):
    if cls == 'base_profiles':
        ins = base(rng)
    elif cls == 'general_costs':
        ins = base(rng, general=True)
    elif cls == 'absent_arcs':                       # random absent arcs (infinity) in both stages
        ins = base(rng, general=rng.random() < 0.5, vals=[INF, INF] + list(range(1, 10)))
    elif cls == 'absent_full_row_or_col':            # a factory with no outgoing arc or a customer with no incoming arc
        ins = base(rng, vals=[INF] + list(range(1, 10)))
        if rng.random() < 0.5: ins['c'][rng.randrange(len(ins['c']))] = [INF] * len(ins['g'])
        else:
            k = rng.randrange(len(ins['q']))
            for j in range(len(ins['g'])): ins['d'][j][k] = INF
    elif cls == 'zero_unit_costs':
        ins = base(rng, general=rng.random() < 0.5, vals=[0, 0, 0, 1, 2, 5, 9])
        if rng.random() < 0.3:
            ins['c'] = [[0] * len(r) for r in ins['c']]; ins['d'] = [[0] * len(r) for r in ins['d']]
    elif cls == 'costs_0_inf':                       # Exact-Hall-Selection-like data: costs in {0, inf}, f = b
        ins = base(rng, vals=[0, INF])
        if rng.random() < 0.5: ins['f'] = list(ins['b'])
    elif cls == 'zero_opening':
        ins = base(rng, general=rng.random() < 0.3)
        ins['f'] = [0 if rng.random() < 0.6 else x for x in ins['f']]
        ins['g'] = [0 if rng.random() < 0.6 else x for x in ins['g']]
        if rng.random() < 0.3: ins['f'] = [0] * len(ins['f']); ins['g'] = [0] * len(ins['g'])
    elif cls == 'zero_capacity':
        ins = base(rng)
        ins['b'] = [0 if rng.random() < 0.35 else x for x in ins['b']]
        ins['p'] = [0 if rng.random() < 0.35 else x for x in ins['p']]
    elif cls == 'zero_demand':
        ins = base(rng)
        ins['q'] = [0 if rng.random() < 0.4 else x for x in ins['q']]
        if rng.random() < 0.25: ins['q'] = [0] * len(ins['q'])      # D = 0
    elif cls == 'idle_depot':                        # depots with g_j = 0, some of them useless (absent or costly arcs)
        ins = base(rng)
        J = len(ins['g'])
        for j in range(J):
            if rng.random() < 0.7: ins['g'][j] = 0
        j = rng.randrange(J)
        if rng.random() < 0.5:
            for i in range(len(ins['f'])): ins['c'][i][j] = INF
        else:
            for i in range(len(ins['f'])): ins['c'][i][j] = 50
    elif cls == 'forced_saturation':                 # total open depot capacity equals D, or depots much smaller than D
        ins = base(rng)
        D = sum(ins['q']); J = len(ins['g'])
        if J >= 2 and D >= J and rng.random() < 0.6:
            cuts = sorted(rng.sample(range(1, D), J - 1)) if D > J - 1 else list(range(1, J))
            ins['p'] = [y - x for x, y in zip([0] + cuts, cuts + [D])]
        else:
            ins['p'] = [max(1, D // max(1, J) + rng.randint(0, 1)) for _ in range(J)]
        ins['d'] = [[rng.randint(1, 9) for _ in r] for r in ins['d']]   # keep cheap and costly depots apart
    elif cls == 'free_mode':                         # one depot or capacities >= D: a free (unsaturated) depot is optimal
        ins = base(rng)
        D = sum(ins['q'])
        if rng.random() < 0.5:
            J = 1; ins['g'] = ins['g'][:1]; ins['p'] = ins['p'][:1]; ins['d'] = ins['d'][:1]; ins['c'] = [r[:1] for r in ins['c']]
        ins['p'] = [D + rng.randint(0, 3) for _ in ins['p']]
    elif cls == 'infeasible':                        # capacity or connectivity makes the instance infeasible
        ins = base(rng)
        D = sum(ins['q']); u = rng.random()
        if u < 0.4: ins['b'] = [max(0, (D - 1) // len(ins['b'])) for _ in ins['b']]
        elif u < 0.8: ins['p'] = [max(0, (D - 1) // len(ins['p'])) for _ in ins['p']]
        else:
            ins['c'] = [[INF] * len(r) for r in ins['c']]
    elif cls == 'capacity_above_D':                  # capping of b and p at D is triggered
        ins = base(rng)
        D = sum(ins['q'])
        ins['b'] = [D + rng.randint(1, 20) if rng.random() < 0.6 else x for x in ins['b']]
        ins['p'] = [D + rng.randint(1, 20) if rng.random() < 0.6 else x for x in ins['p']]
    elif cls == 'mixed':                             # several edge features at once
        ins = base(rng, general=rng.random() < 0.3, vals=[INF, 0, 0, 1, 3, 9])
        ins['f'] = [0 if rng.random() < 0.3 else x for x in ins['f']]
        ins['g'] = [0 if rng.random() < 0.3 else x for x in ins['g']]
        ins['b'] = [0 if rng.random() < 0.15 else (sum(ins['q']) + 5 if rng.random() < 0.2 else x) for x in ins['b']]
        ins['p'] = [0 if rng.random() < 0.15 else x for x in ins['p']]
        ins['q'] = [0 if rng.random() < 0.2 else x for x in ins['q']]
    else:
        raise ValueError(cls)
    return ins

CLASSES = ['base_profiles', 'general_costs', 'absent_arcs', 'absent_full_row_or_col', 'zero_unit_costs', 'costs_0_inf',
           'zero_opening', 'zero_capacity', 'zero_demand', 'idle_depot', 'forced_saturation', 'free_mode', 'infeasible',
           'capacity_above_D', 'mixed']

def write_psc(ins, path):
    I, J, K = len(ins['f']), len(ins['g']), len(ins['q'])
    w = lambda x: '-1' if x is None else str(x)
    L = ['%d %d %d 1' % (I, J, K)] + [str(x) for x in ins['q']]
    L += ['%d %d' % (ins['b'][i], ins['f'][i]) for i in range(I)]
    L += [' '.join(w(x) for x in ins['c'][i]) for i in range(I)]
    L += ['%d %d' % (ins['p'][j], ins['g'][j]) for j in range(J)]
    L += [' '.join(w(x) for x in ins['d'][j]) for j in range(J)]
    open(path, 'w').write('\n'.join(L) + '\n')

# ----------------------------------------------------------------------------------------------- solvers
def run_dp(path):
    env = dict(os.environ, MPDP_TRACE='1')
    p = subprocess.run([BIN, path, '120'], capture_output=True, text=True, env=env)
    st, val, rI, rK, D, modes, maxN, sec = p.stdout.strip().split(',')
    tr = [l.split(',')[1:] for l in p.stderr.splitlines() if l.startswith('mode,')]
    return dict(status=st, val=None if val == 'inf' else int(val), rI=int(rI), rK=int(rK), modes=int(modes), maxN=int(maxN),
                sec=float(sec), trace=[(m, None if v == 'inf' else int(v)) for m, v in tr])

class MCF:
    """Successive shortest paths (Bellman-Ford/SPFA), integer capacities and costs, exact."""
    def __init__(self, n): self.g = [[] for _ in range(n)]
    def add(self, u, v, cap, cost):
        self.g[u].append([v, cap, cost, len(self.g[v])]); self.g[v].append([u, 0, -cost, len(self.g[u]) - 1])
        return (u, len(self.g[u]) - 1)
    def run(self, s, t, need):
        n = len(self.g); flow = cost = 0
        while flow < need:
            dist = [None] * n; dist[s] = 0; inq = [False] * n; prev = [None] * n; dq = deque([s])
            while dq:
                u = dq.popleft(); inq[u] = False
                for ei, e in enumerate(self.g[u]):
                    if e[1] > 0 and (dist[e[0]] is None or dist[u] + e[2] < dist[e[0]]):
                        dist[e[0]] = dist[u] + e[2]; prev[e[0]] = (u, ei)
                        if not inq[e[0]]: inq[e[0]] = True; dq.append(e[0])
            if dist[t] is None: return None
            f = need - flow; v = t
            while v != s: u, ei = prev[v]; f = min(f, self.g[u][ei][1]); v = u
            v = t
            while v != s: u, ei = prev[v]; e = self.g[u][ei]; e[1] -= f; self.g[v][e[3]][1] += f; v = u
            flow += f; cost += f * dist[t]
        return cost

def route_exact(ins, Y, Z):
    """Exact integer routing cost of design (Y,Z) and depot throughputs; None if infeasible."""
    b, p, q, c, d = (ins[k] for k in ('b', 'p', 'q', 'c', 'd'))
    D = sum(q); K = len(q)
    if D == 0: return 0, {j: 0 for j in Z}
    nY, nZ = len(Y), len(Z); S, T = 0, 1
    G = MCF(2 + nY + 2 * nZ + K)
    fi = {i: 2 + a for a, i in enumerate(Y)}; ji = {j: 2 + nY + a for a, j in enumerate(Z)}; jo = {j: 2 + nY + nZ + a for a, j in enumerate(Z)}
    ko = 2 + nY + 2 * nZ; arc = {}
    for i in Y:
        G.add(S, fi[i], b[i], 0)
        for j in Z:
            if c[i][j] is not None: G.add(fi[i], ji[j], D, c[i][j])
    for j in Z:
        arc[j] = G.add(ji[j], jo[j], p[j], 0)
        for k in range(K):
            if d[j][k] is not None: G.add(jo[j], ko + k, D, d[j][k])
    for k in range(K): G.add(ko + k, T, q[k], 0)
    v = G.run(S, T, D)
    if v is None: return None
    thr = {j: p[j] - G.g[arc[j][0]][arc[j][1]][1] for j in Z}
    return v, thr

def enum_exact(ins):
    """Complete enumeration; returns (opt or None, list of depot-label tuples over all optimal designs, #designs)."""
    f, g, b, p, q = (ins[k] for k in ('f', 'g', 'b', 'p', 'q'))
    I, J = len(f), len(g); D = sum(q)
    res = []
    for ym in range(1 << I):
        Y = [i for i in range(I) if ym >> i & 1]
        if sum(b[i] for i in Y) < D: continue
        for zm in range(1 << J):
            Z = [j for j in range(J) if zm >> j & 1]
            if sum(p[j] for j in Z) < D: continue
            r = route_exact(ins, Y, Z)
            if r is None: continue
            res.append((sum(f[i] for i in Y) + sum(g[j] for j in Z) + r[0], Z, r[1]))
    if not res: return None, [], 0
    opt = min(x[0] for x in res)
    labels = []
    for v, Z, thr in res:
        if v != opt: continue
        lab = []
        for j in range(J):
            if j not in Z: lab.append('c')
            elif thr[j] == 0: lab.append('i')
            elif thr[j] == p[j]: lab.append('s')
            else: lab.append('f')
        labels.append(''.join(lab))
    return opt, labels, len(res)

def enum_lp(ins):
    """Complete enumeration with HiGHS transport LPs (scipy linprog, presolve off)."""
    from scipy.optimize import linprog
    f, g, b, p, q, c, d = (ins[k] for k in ('f', 'g', 'b', 'p', 'q', 'c', 'd'))
    I, J, K = len(f), len(g), len(q); D = sum(q); best = None; maxdev = 0.0
    for ym in range(1 << I):
        Y = [i for i in range(I) if ym >> i & 1]
        if sum(b[i] for i in Y) < D: continue
        for zm in range(1 << J):
            Z = [j for j in range(J) if zm >> j & 1]
            if sum(p[j] for j in Z) < D: continue
            tot = sum(f[i] for i in Y) + sum(g[j] for j in Z)
            if best is not None and tot >= best: continue
            if D == 0: best = tot; continue
            xs = [(i, j) for i in Y for j in Z if c[i][j] is not None]; ws = [(j, k) for j in Z for k in range(K) if d[j][k] is not None]
            nv = len(xs) + len(ws)
            if nv == 0: continue
            cost = np.array([c[i][j] for i, j in xs] + [d[j][k] for j, k in ws], float)
            Aeq = np.zeros((K, nv))
            for t, (j, k) in enumerate(ws): Aeq[k, len(xs) + t] = 1
            Au = []; bu = []
            for j in Z:
                r_ = np.zeros(nv)
                for t, (jj, k) in enumerate(ws):
                    if jj == j: r_[len(xs) + t] = 1
                for t, (i, jj) in enumerate(xs):
                    if jj == j: r_[t] = -1
                Au.append(r_); bu.append(0)
                r2 = np.zeros(nv)
                for t, (jj, k) in enumerate(ws):
                    if jj == j: r2[len(xs) + t] = 1
                Au.append(r2); bu.append(p[j])
            for i in Y:
                r_ = np.zeros(nv)
                for t, (ii, j) in enumerate(xs):
                    if ii == i: r_[t] = 1
                Au.append(r_); bu.append(b[i])
            res = linprog(cost, A_ub=np.array(Au), b_ub=np.array(bu, float), A_eq=Aeq, b_eq=np.array(q, float),
                          bounds=(0, None), method='highs', options={'presolve': False})
            if res.status == 0:
                maxdev = max(maxdev, abs(res.fun - round(res.fun)))
                v = tot + int(round(res.fun))
                if best is None or v < best: best = v
    return best, maxdev

def milp(ins, time_limit=120.0):
    from scipy.optimize import milp as _milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    f, g, b, p, q, c, d = (ins[k] for k in ('f', 'g', 'b', 'p', 'q', 'c', 'd'))
    I, J, K = len(f), len(g), len(q); nx, nw = I * J, J * K; nv = I + J + nx + nw
    X = lambda i, j: I + J + i * J + j; W = lambda j, k: I + J + nx + j * K + k
    z = lambda v: 0 if v is None else v
    cost = np.array(list(f) + list(g) + [z(c[i][j]) for i in range(I) for j in range(J)] + [z(d[j][k]) for j in range(J) for k in range(K)], float)
    ub = np.array([1] * (I + J) + [0 if c[i][j] is None else np.inf for i in range(I) for j in range(J)]
                  + [0 if d[j][k] is None else np.inf for j in range(J) for k in range(K)], float)
    A = lil_matrix((K + 2 * J + I, nv)); lo = []; hi = []; row = 0
    for k in range(K):
        for j in range(J): A[row, W(j, k)] = 1
        lo.append(q[k]); hi.append(np.inf); row += 1
    for j in range(J):
        for i in range(I): A[row, X(i, j)] = 1
        for k in range(K): A[row, W(j, k)] = -1
        lo.append(0); hi.append(np.inf); row += 1
    for i in range(I):
        for j in range(J): A[row, X(i, j)] = 1
        A[row, i] = -b[i]; lo.append(-np.inf); hi.append(0); row += 1
    for j in range(J):
        for k in range(K): A[row, W(j, k)] = 1
        A[row, I + j] = -p[j]; lo.append(-np.inf); hi.append(0); row += 1
    r = _milp(cost, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=np.array([1] * (I + J) + [0] * (nx + nw)),
              bounds=Bounds(0, ub), options={'presolve': False, 'mip_rel_gap': 0.0, 'time_limit': time_limit, 'disp': False})
    if r.status == 0: return 'optimal', r.fun
    if r.status == 2: return 'infeasible', None
    return 'status%d' % r.status, None

# ----------------------------------------------------------------------------------------------- driver
def features(ins):
    D = sum(ins['q']); allc = [x for r in ins['c'] for x in r] + [x for r in ins['d'] for x in r]
    return dict(D=D, has_absent=int(any(x is None for x in allc)), has_zero_cost=int(any(x == 0 for x in allc)),
                has_zero_f=int(any(x == 0 for x in ins['f'])), has_zero_g=int(any(x == 0 for x in ins['g'])),
                has_zero_b=int(any(x == 0 for x in ins['b'])), has_zero_p=int(any(x == 0 for x in ins['p'])),
                has_zero_q=int(any(x == 0 for x in ins['q'])), D_zero=int(D == 0),
                cap_above_D=int(any(x > D for x in ins['b'] + ins['p'])))

def main():
    n_per = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    os.makedirs(INST_DIR, exist_ok=True)
    rows = []; t0 = time.time()
    for ci, cls in enumerate(CLASSES):
        for t in range(n_per):
            seed = BASE_SEED + 1000 * ci + t
            rng = random.Random(seed); ins = make(cls, rng)
            path = os.path.join(INST_DIR, '%s_%03d.psc' % (cls, t)); write_psc(ins, path)
            dp = run_dp(path)
            ex, labels, nfeas = enum_exact(ins)
            lp, lpdev = enum_lp(ins)
            ms, mv = milp(ins)
            mvi = None if mv is None else int(round(mv)); mdev = 0.0 if mv is None else abs(mv - round(mv))
            vals = [dp['val'], ex, lp, mvi]
            agree = int(len(set(vals)) == 1 and lpdev < TOL and mdev < TOL and ((ex is None) == (ms == 'infeasible')))
            opt_modes = [m for m, v in dp['trace'] if v is not None and v == dp['val']]
            J = len(ins['g'])
            row = dict(cls=cls, idx=t, seed=seed, I=len(ins['f']), J=J, K=len(ins['q']), rI=dp['rI'], rK=dp['rK'],
                       maxN=dp['maxN'], modes_run=dp['modes'], modes_pruned=MODES_BASE ** J - dp['modes'], **features(ins),
                       dp_status=dp['status'], dp_val=dp['val'], enum_mcf_val=ex, enum_lp_val=lp, milp_status=ms, milp_val=mv,
                       lp_int_dev=lpdev, milp_int_dev=mdev, feasible=int(ex is not None), agree=agree,
                       dp_opt_modes='|'.join(opt_modes), enum_opt_labels='|'.join(sorted(set(labels))),
                       dp_has_c=int(any('c' in m for m in opt_modes)), dp_has_s=int(any('s' in m for m in opt_modes)),
                       dp_has_f=int(any('f' in m for m in opt_modes)),
                       dp_needs_s=int(bool(opt_modes) and all('s' in m for m in opt_modes)),
                       dp_needs_f=int(bool(opt_modes) and all('f' in m for m in opt_modes)),
                       gt_closed=int(any('c' in l for l in labels)), gt_saturated=int(any('s' in l for l in labels)),
                       gt_free=int(any('f' in l for l in labels)), gt_idle=int(any('i' in l for l in labels)),
                       dp_sec=dp['sec'])
            rows.append(row)
            if not agree: print('MISMATCH', cls, t, vals, ms, lpdev, mdev, flush=True)
        print(cls, 'done', len(rows), 'instances', round(time.time() - t0, 1), 's', flush=True)
    F = list(rows[0].keys())
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=F); w.writeheader(); w.writerows(rows)
    print('total', len(rows), 'agree', sum(r['agree'] for r in rows))

if __name__ == '__main__':
    main()
