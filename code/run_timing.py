#!/usr/bin/env python3
"""Timing campaign of Section 6 (Table 4): the forest program and the HiGHS reference on the 75 timed instances.

* Instances: data/instances/timing/*.psc (regenerate with generate_instances.py); the MD5 of every file is checked
  against data/instances/timing/MD5SUMS before it is run.
* One job at a time: the forest program (subprocess code/build/mp_forest_dp, sequential code; its time is its internal
  wall clock without reading the file; peak RSS by wait4), then HiGHS through highspy with threads = 1, presolve = off,
  mip_rel_gap = 0, time_limit = limit and all other options at their defaults, on the model (C1)-(C4) of the paper
  (the time is the wall clock of run(), model build excluded).
  Limits: 300 s for both methods, 1800 s for both in the cell |J| = 4, r_I = r_K = 5.
* Recorded for HiGHS: status, objective, dual bound and relative gap at termination, node count, time.
* Status categories: 'solved_both' requires DP status ok AND HiGHS status Optimal. A DP timeout ('timeout_own') or a
  HiGHS limit ('limit_highs') is its own category and never counts as an agreement.
* Optima are compared as exact integers (HiGHS objective within 1e-6 of an integer, then rounded); the HiGHS design (y, z)
  is priced again by the exact integer min-cost flow edge_cases.route_exact (column milp_design_exact).
* Optional budget: with --budget B a job is started only if batch elapsed + 2 * limit <= B. The recorded campaign used
  B = 9600 s and every job was started.
Outputs results_forest.csv and results_highs.csv in --out-dir (default runs/, so that the recorded data/ files are not
overwritten). Resumable: rows already in the output CSV are skipped.
Usage: python3 code/run_timing.py [--out-dir DIR] [--only ID ...] [--budget SECONDS]"""
import argparse
import csv
import hashlib
import os
import subprocess
import sys
import time

import numpy as np
import highspy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mptlib import read_single, timing_grid, instance_id  # noqa: E402
from edge_cases import route_exact  # noqa: E402

BIN = os.environ.get('MPDP_BIN', os.path.join(HERE, 'build', 'mp_forest_dp'))
INST = os.path.join(ROOT, 'data', 'instances', 'timing')
FF = ['id', 'J', 'r', 'I', 'K', 'seed', 'blocks', 'md5', 'D', 'rI_found', 'rK_found', 'limit_s',
      'dp_status', 'dp_val', 'dp_incumbent', 'dp_sec', 'modes', 'maxN', 'peak_rss_mb',
      'category', 'agree', 'design_agree', 'batch_elapsed']
FH = ['id', 'J', 'r', 'I', 'K', 'seed', 'blocks', 'md5', 'limit_s', 'highs_version', 'threads', 'presolve', 'mip_rel_gap',
      'milp_status', 'milp_obj', 'milp_int_dev', 'milp_val', 'milp_dual_bound', 'milp_gap', 'milp_nodes', 'milp_sec',
      'milp_design_exact', 'batch_elapsed']
T0 = time.perf_counter()


def md5(path): return hashlib.md5(open(path, 'rb').read()).hexdigest()


def done(path): return {r['id'] for r in csv.DictReader(open(path))} if os.path.exists(path) else set()


def append(path, fields, row):
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new: w.writeheader()
        w.writerow(row)


def compare(own_status, own_val, h):
    if own_status != 'ok': cat = 'timeout_own'
    elif h['milp_status'] != 'optimal': cat = 'limit_highs'
    else: cat = 'solved_both'
    if cat != 'solved_both': return cat, '', ''
    return cat, int(own_val == h['milp_val']), int(own_val == h['milp_design_exact'])


def jobs():
    """(id, J, r, I, K, s, limit, blocks); block A is |J| = r = 3, block B20 / B60 the grids with |I| = 20 / 60.
    The cell |J| = 4, r = 5 runs last."""
    out = []
    for (J, r, I, K, s) in timing_grid():
        b = []
        if J == 3 and r == 3: b.append('A')
        if I == 60: b.append('B60')
        if I == 20: b.append('B20')
        lim = 1800.0 if (J, r) == (4, 5) else 300.0
        out.append((instance_id(J, r, I, K, s), J, r, I, K, s, lim, '+'.join(b)))
    out.sort(key=lambda t: (t[6], t[1], t[2], t[3], t[5]))
    return out


def highs_solve(ins, time_limit):
    f, g, b, p, q, c, d = (ins[k] for k in ('f', 'g', 'b', 'p', 'q', 'c', 'd'))
    I, J, K = len(f), len(g), len(q)
    nx, nw = I * J, J * K; nv = I + J + nx + nw
    X = lambda i, j: I + J + i * J + j
    W = lambda j, k: I + J + nx + j * K + k
    cost = np.array(list(f) + list(g) + [c[i][j] for i in range(I) for j in range(J)]
                    + [d[j][k] for j in range(J) for k in range(K)], float)
    rows = []; lo = []; hi = []
    for k in range(K):                       # (C1)
        rows.append([(W(j, k), 1.0) for j in range(J)]); lo.append(q[k]); hi.append(highspy.kHighsInf)
    for j in range(J):                       # (C2)
        rows.append([(X(i, j), 1.0) for i in range(I)] + [(W(j, k), -1.0) for k in range(K)]); lo.append(0); hi.append(highspy.kHighsInf)
    for i in range(I):                       # (C3)
        rows.append([(X(i, j), 1.0) for j in range(J)] + [(i, -float(b[i]))]); lo.append(-highspy.kHighsInf); hi.append(0)
    for j in range(J):                       # (C4)
        rows.append([(W(j, k), 1.0) for k in range(K)] + [(I + j, -float(p[j]))]); lo.append(-highspy.kHighsInf); hi.append(0)
    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    h.setOptionValue('threads', 1)
    h.setOptionValue('presolve', 'off')
    h.setOptionValue('mip_rel_gap', 0.0)
    h.setOptionValue('time_limit', float(time_limit))
    ub = [1.0] * (I + J) + [highspy.kHighsInf] * (nx + nw)
    h.addVars(nv, np.zeros(nv), np.array(ub))
    h.changeColsCost(nv, np.arange(nv, dtype=np.int32), cost)
    h.changeColsIntegrality(I + J, np.arange(I + J, dtype=np.int32),
                            np.array([highspy.HighsVarType.kInteger] * (I + J)))
    start = [0]; idx = []; val = []
    for r in rows:
        for a, v in r: idx.append(a); val.append(v)
        start.append(len(idx))
    h.addRows(len(rows), np.array(lo, float), np.array(hi, float), len(idx),
              np.array(start[:-1], dtype=np.int32), np.array(idx, dtype=np.int32), np.array(val, float))
    assert h.getOptionValue('threads')[1] == 1 and h.getOptionValue('presolve')[1] == 'off'
    t0 = time.perf_counter(); h.run(); dt = time.perf_counter() - t0
    ms = h.getModelStatus(); info = h.getInfo()
    st = h.modelStatusToString(ms)
    x = np.array(h.getSolution().col_value) if info.primal_solution_status == 2 else None
    return dict(status=st, obj=info.objective_function_value if x is not None else None, dual=info.mip_dual_bound,
                gap=info.mip_gap, nodes=info.mip_node_count, sec=dt, x=x, I=I, J=J)


def run(out_dir, only, budget):
    os.makedirs(out_dir, exist_ok=True)
    OUTF = os.path.join(out_dir, 'results_forest.csv'); OUTH = os.path.join(out_dir, 'results_highs.csv')
    sums = dict(line.split()[::-1] for line in open(os.path.join(INST, 'MD5SUMS')))
    d = done(OUTF)
    for iid, J, r, I, K, s, lim, blk in jobs():
        if iid in d or (only and iid not in only): continue
        path = os.path.join(INST, iid + '.psc'); hsh = md5(path)
        assert hsh == sums[iid + '.psc'], ('MD5 mismatch', iid)
        el = time.perf_counter() - T0
        base = dict(id=iid, J=J, r=r, I=I, K=K, seed=s, blocks=blk, md5=hsh, limit_s=lim)
        if budget is not None and el + 2 * lim > budget:
            append(OUTF, FF, dict(base, dp_status='not_run_budget', category='not_run', batch_elapsed=round(el, 1)))
            print(iid, 'not run (budget)', flush=True); continue
        pr = subprocess.Popen([BIN, path, str(lim)], stdout=subprocess.PIPE, text=True)
        out = pr.stdout.read().strip(); _, _, ru = os.wait4(pr.pid, 0)
        st, val, rI, rK, D, modes, maxN, sec = out.split(',')
        ins = read_single(path)
        hs = highs_solve(ins, lim)
        hp = dict(milp_status='optimal' if hs['status'] == 'Optimal' else hs['status'], milp_sec=round(hs['sec'], 4),
                  milp_obj='', milp_int_dev='', milp_val='', milp_design_exact='',
                  milp_dual_bound=repr(hs['dual']), milp_gap='%.6g' % hs['gap'], milp_nodes=hs['nodes'])
        if hs['status'] == 'Optimal':
            v = int(round(hs['obj'])); dev = abs(hs['obj'] - v); assert dev <= 1e-6, (hs['obj'], dev)
            x, nI, nJ = hs['x'], hs['I'], hs['J']
            Y = [i for i in range(nI) if x[i] > 0.5]; Z = [j for j in range(nJ) if x[nI + j] > 0.5]
            rt = route_exact(ins, Y, Z)
            ex = None if rt is None else sum(ins['f'][i] for i in Y) + sum(ins['g'][j] for j in Z) + rt[0]
            hp.update(milp_obj=repr(hs['obj']), milp_int_dev='%.3g' % dev, milp_val=v, milp_design_exact=ex)
        elif hs['obj'] is not None:
            hp.update(milp_obj=repr(hs['obj']))
        dval = int(val) if (st == 'ok' and val != 'inf') else ''
        cat, ag, dag = compare(st, dval, hp)
        be = round(time.perf_counter() - T0, 1)
        append(OUTF, FF, dict(base, D=D, rI_found=rI, rK_found=rK, dp_status=st, dp_val=dval,
                              dp_incumbent=(val if st != 'ok' else ''), dp_sec=sec, modes=modes, maxN=maxN,
                              peak_rss_mb=round(ru.ru_maxrss / 1024, 1), category=cat, agree=ag,
                              design_agree=dag, batch_elapsed=be))
        append(OUTH, FH, dict(base, highs_version=highspy.Highs().version(), threads=1, presolve='off', mip_rel_gap=0,
                              **hp, batch_elapsed=be))
        print(iid, st, val, sec, modes, maxN, hp['milp_status'], hp['milp_val'], hp['milp_dual_bound'], hp['milp_gap'],
              hp['milp_sec'], cat, ag, dag, be, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=os.path.join(ROOT, 'runs'))
    ap.add_argument('--only', nargs='*', default=None, help='instance ids to run (default all 75)')
    ap.add_argument('--budget', type=float, default=None)
    a = ap.parse_args()
    run(a.out_dir, set(a.only) if a.only else None, a.budget)
