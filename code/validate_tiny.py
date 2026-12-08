#!/usr/bin/env python3
"""Validation of the forest program on the 120 tiny instances data/instances/tiny/tiny_000.psc .. tiny_119.psc
(Section 6; regenerate them with generate_instances.py tiny). Each instance is solved by code/build/mp_forest_dp
and compared with
  (a) enumeration of all designs (Y, Z), each priced by the integral successive-shortest-path min-cost flow
      edge_cases.enum_exact (exact integer arithmetic, no LP solver),
  (b) enumeration of all designs with HiGHS transport LPs, mptlib.brute.
Values are compared as integers ((b) must lie within 1e-6 of an integer).
Output: data/validate_tiny.csv (override with TINY_OUT).
Usage: python3 code/validate_tiny.py"""
import csv
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mptlib import read_single, brute  # noqa: E402
from edge_cases import enum_exact  # noqa: E402

BIN = os.environ.get('MPDP_BIN', os.path.join(HERE, 'build', 'mp_forest_dp'))
INST = os.path.join(ROOT, 'data', 'instances', 'tiny')
OUT = os.environ.get('TINY_OUT', os.path.join(ROOT, 'data', 'validate_tiny.csv'))

rows = []
for t in range(120):
    path = os.path.join(INST, 'tiny_%03d.psc' % t)
    out = subprocess.run([BIN, path, '300'], capture_output=True, text=True).stdout.strip()
    st, val, rI, rK, D, modes, maxN, sec = out.split(',')
    assert st == 'ok'
    dp = None if val == 'inf' else int(val)
    ins = read_single(path)
    ex, _, _ = enum_exact(ins)
    bf = brute(ins)
    bfi = None if bf == float('inf') else int(round(bf))
    assert bf == float('inf') or abs(bf - bfi) <= 1e-6
    agree = int(dp == ex == bfi)
    rows.append(dict(instance='tiny_%03d' % t, md5=hashlib.md5(open(path, 'rb').read()).hexdigest(), J=len(ins['g']),
                     rI=rI, rK=rK, D=D, modes_run=modes, maxN=maxN, dp=dp, enum_mcf=ex, enum_lp=bfi,
                     agree=agree, dp_sec=sec))
    if not agree: print('MISMATCH', t, dp, ex, bfi, flush=True)
with open(OUT, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('tiny instances:', len(rows), 'agree:', sum(r['agree'] for r in rows))
