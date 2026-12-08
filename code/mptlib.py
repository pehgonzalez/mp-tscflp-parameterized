"""Shared helpers: PSC reader and writer (single product), the seeded instance generators of Section 6,
and the enumeration of all designs priced by HiGHS transport LPs.

PSC layout (whitespace-separated integers):
  header nI nJ nK nL; then nK rows q_k1..q_kL; nI rows b_i1..b_iL f_i; nL blocks of nI x nJ unit costs c;
  nJ rows p_j1..p_jL g_j; nL blocks of nJ x nK unit costs d.
All instances of this repository have nL = 1.
"""
import hashlib
import random

import numpy as np


def write_psc(ins, path):
    I, J, K = len(ins['f']), len(ins['g']), len(ins['q'])
    L = ["%d %d %d 1" % (I, J, K)]
    L += [str(x) for x in ins['q']]
    L += ["%d %d" % (ins['b'][i], ins['f'][i]) for i in range(I)]
    L += [" ".join(map(str, ins['c'][i])) for i in range(I)]
    L += ["%d %d" % (ins['p'][j], ins['g'][j]) for j in range(J)]
    L += [" ".join(map(str, ins['d'][j])) for j in range(J)]
    data = ("\n".join(L) + "\n").encode()
    if path is not None:
        open(path, 'wb').write(data)
    return hashlib.md5(data).hexdigest()


def read_psc1(path):
    """Read a PSC file (all products)."""
    t = iter(int(x) for x in open(path).read().split())
    I, J, K, L = next(t), next(t), next(t), next(t)
    q = [[next(t) for _ in range(L)] for _ in range(K)]
    b = []; f = []
    for _ in range(I):
        b.append([next(t) for _ in range(L)]); f.append(next(t))
    c = [[[next(t) for _ in range(J)] for _ in range(I)] for _ in range(L)]
    p = []; g = []
    for _ in range(J):
        p.append([next(t) for _ in range(L)]); g.append(next(t))
    d = [[[next(t) for _ in range(K)] for _ in range(J)] for _ in range(L)]
    return dict(I=I, J=J, K=K, L=L, q=q, b=b, f=f, c=c, p=p, g=g, d=d)


def read_single(path):
    r = read_psc1(path)
    assert r['L'] == 1
    return dict(f=r['f'], g=r['g'], b=[x[0] for x in r['b']], p=[x[0] for x in r['p']],
                q=[x[0] for x in r['q']], c=r['c'][0], d=r['d'][0])


def gen_profiles(J, r, I, K, seed, vmax=9):
    """Single-product instance with exactly r distinct factory cost rows and r distinct customer
    columns (r_I = r_K = r), unary data. Capacities: factories b_i in [1,12], sum ~ 1.35 D;
    depots p_j in [0.4D, 0.75D] with sum >= 1.2 D, so that several depots are needed.
    Every datum is drawn from one random.Random with seed 10^6 J + 10^4 r + 10 seed + 7 I + 13 K."""
    rng = random.Random(10**6 * J + 10**4 * r + 10 * seed + I * 7 + K * 13)
    def distinct(n, dim):
        S = set()
        while len(S) < n:
            S.add(tuple(rng.randint(1, vmax) for _ in range(dim)))
        return sorted(S)
    rows = distinct(r, J); cols = distinct(r, J)
    q = [rng.randint(1, 3) for _ in range(K)]
    D = sum(q)
    b = [rng.randint(3, 10) for _ in range(I)]
    s = sum(b); target = int(1.35 * D)
    b = [max(1, min(12, round(x * target / s))) for x in b]
    while sum(b) < D + 2:
        b[rng.randrange(I)] += 1
    f = [rng.randint(10, 20) + 3 * bi for bi in b]
    cls_i = [i % r for i in range(I)]; rng.shuffle(cls_i)
    cls_k = [k % r for k in range(K)]; rng.shuffle(cls_k)
    c = [list(rows[cls_i[i]]) for i in range(I)]
    d = [[cols[cls_k[k]][j] for k in range(K)] for j in range(J)]
    for _ in range(1000):
        p = [rng.randint(int(0.4 * D), int(0.75 * D)) for _ in range(J)]
        if sum(p) >= 1.2 * D: break
    else:                       # only for tiny D: fall back to depots that can each carry everything
        p = [D] * J
    g = [rng.randint(30, 90) for _ in range(J)]
    return dict(f=f, g=g, b=b, p=p, q=q, c=c, d=d)


def gen_tiny(t):
    """Tiny validation instance number t (t = 0..119): |I| <= 7, |J| <= 3, |K| <= 6.
    A second generator random.Random(5000 + t) draws the sizes, and on every third instance (t % 3 == 0)
    it replaces the profile costs by general costs in {1..9}."""
    rng = random.Random(5000 + t)
    J = rng.choice([2, 2, 3]); I = rng.randint(3, 7); K = rng.randint(2, 6); r = rng.choice([1, 2, 3])
    ins = gen_profiles(J, min(r, I, K), I, K, 5000 + t)
    if t % 3 == 0:
        ins['c'] = [[rng.randint(1, 9) for _ in range(J)] for _ in range(I)]
        ins['d'] = [[rng.randint(1, 9) for _ in range(K)] for _ in range(J)]
    return ins


def timing_grid():
    """The 75 timed instances of Table 4 as tuples (J, r, I, K, s), r = r_I = r_K, I = |I| = |K|.
    |I| = 60: |J| in {2,3,4}, r in {2,3,4,5}; |I| = 20: |J| in {2,3,4}, r in {2,3,4};
    |J| = r = 3: |I| in {40, 80, 160, 320}; three instances s = 1, 2, 3 per configuration."""
    cells = []
    for J in (2, 3, 4):
        for r in (2, 3, 4, 5):
            cells.append((J, r, 60))
    for J in (2, 3, 4):
        for r in (2, 3, 4):
            cells.append((J, r, 20))
    for n in (40, 80, 160, 320):
        cells.append((3, 3, n))
    return [(J, r, n, n, s) for (J, r, n) in cells for s in (1, 2, 3)]


def instance_id(J, r, I, K, s):
    return 'J%d_r%d_I%d_K%d_s%d' % (J, r, I, K, s)


def brute(ins):
    """Enumerate all designs (Y,Z); transport LP by HiGHS through scipy.optimize.linprog."""
    from scipy.optimize import linprog
    f, g, b, p, q, c, d = (ins[k] for k in ('f', 'g', 'b', 'p', 'q', 'c', 'd'))
    I, J, K = len(f), len(g), len(q)
    best = float('inf')
    for ym in range(1 << I):
        Y = [i for i in range(I) if ym >> i & 1]
        if sum(b[i] for i in Y) < sum(q): continue
        fy = sum(f[i] for i in Y)
        for zm in range(1, 1 << J):
            Z = [j for j in range(J) if zm >> j & 1]
            if sum(p[j] for j in Z) < sum(q): continue
            tot = fy + sum(g[j] for j in Z)
            if tot >= best: continue
            xs = [(i, j) for i in Y for j in Z]; ws = [(j, k) for j in Z for k in range(K)]
            nv = len(xs) + len(ws)
            cost = np.array([c[i][j] for i, j in xs] + [d[j][k] for j, k in ws], float)
            Aeq = np.zeros((K, nv)); beq = np.array(q, float)
            for t, (j, k) in enumerate(ws): Aeq[k, len(xs) + t] = 1
            Au = []; bu = []
            for j in Z:
                r_ = np.zeros(nv)
                for t, (jj, k) in enumerate(ws):
                    if jj == j: r_[len(xs) + t] = 1
                for t, (i, jj) in enumerate(xs):
                    if jj == j: r_[t] = -1
                Au.append(r_); bu.append(0)
            for i in Y:
                r_ = np.zeros(nv)
                for t, (ii, j) in enumerate(xs):
                    if ii == i: r_[t] = 1
                Au.append(r_); bu.append(b[i])
            for j in Z:
                r_ = np.zeros(nv)
                for t, (jj, k) in enumerate(ws):
                    if jj == j: r_[len(xs) + t] = 1
                Au.append(r_); bu.append(p[j])
            res = linprog(cost, A_ub=np.array(Au), b_ub=np.array(bu, float), A_eq=Aeq, b_eq=beq,
                          bounds=(0, None), method='highs', options={'presolve': False})
            if res.status == 0 and tot + res.fun < best: best = tot + res.fun
    return best
