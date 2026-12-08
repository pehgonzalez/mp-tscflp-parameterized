#!/usr/bin/env python3
"""compute_profile_counts.py -- structural parameters of MP-TSCFLP instances in PSC format.

Used for the counts of the benchmark of Mauri et al. (2021) quoted in Section 6: |L|, |J|, r_I versus |I| and
r_K versus |K|, with r_I and r_K counted jointly over the products as in Definition 2 of the paper.

Usage: python3 compute_profile_counts.py FILE.psc [FILE2.psc ...] [--csv out.csv]

Reads the PSC layout (header nI nJ nK nL; nK rows q_k1..q_kL; nI rows b_i1..b_iL f_i; nL blocks of
nI x nJ unit costs c; nJ rows p_j1..p_jL g_j; nL blocks of nJ x nK unit costs d), accepting only nonnegative
decimal integers and nothing trailing, and reports, per instance:
  |I|,|J|,|K|,|L|
  sigma1, sigma2 : numbers of distinct finite unit costs in the first-stage (c) and second-stage (d)
                   data; sigma = size of their union (all PSC arcs are present, so all are finite)
  rI  : distinct factory cost rows  (c[l][i][.])_{l,j}  among factories with positive capacity in some
        product (jointly over products)
  rK  : distinct customer cost columns (d[l][.][k])_{l,j} among customers with q_kl > 0 for some l
  rI_l, rK_l : the same counts computed product by product (max over l); for |L|=1 they equal rI, rK
  Delta_Sigma : sum over products with D_l>0 of (Delta_I,l + Delta_J,l) after capping every capacity at
                D_l, where Delta_I,l = sum_i min(b_il,D_l) - D_l and Delta_J,l = sum_j min(p_jl,D_l) - D_l.
"""
import sys, csv

def read_psc(path):
    tok = open(path).read().split()
    pos = [0]
    def nxt():
        if pos[0] >= len(tok): raise ValueError('%s: missing datum' % path)
        s = tok[pos[0]]; pos[0] += 1
        if not s.isdigit(): raise ValueError('%s: non-integral/negative token %r' % (path, s))
        v = int(s)
        if v > 10**9: raise ValueError('%s: datum exceeds 1e9' % path)
        return v
    I, J, K, L = nxt(), nxt(), nxt(), nxt()
    if min(I, J, K, L) <= 0: raise ValueError('non-positive dimension')
    q = [[nxt() for _ in range(L)] for _ in range(K)]
    b = []; f = []
    for _ in range(I):
        b.append([nxt() for _ in range(L)]); f.append(nxt())
    c = [[[nxt() for _ in range(J)] for _ in range(I)] for _ in range(L)]
    p = []; g = []
    for _ in range(J):
        p.append([nxt() for _ in range(L)]); g.append(nxt())
    d = [[[nxt() for _ in range(K)] for _ in range(J)] for _ in range(L)]
    if pos[0] != len(tok): raise ValueError('%s: trailing data' % path)
    return dict(I=I, J=J, K=K, L=L, q=q, b=b, f=f, c=c, p=p, g=g, d=d)

def profile_counts(ins):
    I, J, K, L = ins['I'], ins['J'], ins['K'], ins['L']
    q, b, p, c, d = ins['q'], ins['b'], ins['p'], ins['c'], ins['d']
    D = [sum(q[k][l] for k in range(K)) for l in range(L)]
    s1 = {c[l][i][j] for l in range(L) for i in range(I) for j in range(J)}
    s2 = {d[l][j][k] for l in range(L) for j in range(J) for k in range(K)}
    fac = [i for i in range(I) if any(min(b[i][l], D[l]) > 0 for l in range(L))]
    cus = [k for k in range(K) if any(q[k][l] > 0 for l in range(L))]
    rI = len({tuple(c[l][i][j] for l in range(L) for j in range(J)) for i in fac})
    rK = len({tuple(d[l][j][k] for l in range(L) for j in range(J)) for k in cus})
    rIl = max(len({tuple(c[l][i][j] for j in range(J)) for i in range(I) if min(b[i][l], D[l]) > 0}) for l in range(L) if D[l] > 0)
    rKl = max(len({tuple(d[l][j][k] for j in range(J)) for k in range(K) if q[k][l] > 0}) for l in range(L) if D[l] > 0)
    dS = 0
    for l in range(L):
        if D[l] <= 0: continue
        dS += sum(min(b[i][l], D[l]) for i in range(I)) - D[l]
        dS += sum(min(p[j][l], D[l]) for j in range(J)) - D[l]
    return dict(I=I, J=J, K=K, L=L, sigma1=len(s1), sigma2=len(s2), sigma=len(s1 | s2), rI=rI, rK=rK,
                rI_l=rIl, rK_l=rKl, Delta_Sigma=dS)

if __name__ == '__main__':
    args = sys.argv[1:]; out = None
    if '--csv' in args:
        k = args.index('--csv'); out = args[k + 1]; args = args[:k] + args[k + 2:]
    rows = []
    for a in args:
        r = profile_counts(read_psc(a)); r = dict(file=a.split('/')[-1], **r); rows.append(r)
        if not out: print(r)
    if out:
        with open(out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
