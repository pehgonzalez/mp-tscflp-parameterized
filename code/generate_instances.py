#!/usr/bin/env python3
"""Regenerates the instance files of Section 6 and checks them against data/instances/*/MD5SUMS.

  timing : the 75 timed instances of Table 4, file J{J}_r{r}_I{|I|}_K{|K|}_s{s}.psc = gen_profiles(J, r, |I|, |K|, s)
  tiny   : the 120 tiny instances tiny_000.psc .. tiny_119.psc = gen_tiny(t)
  edge   : the 1500 degenerate instances {class}_{t:03d}.psc of edge_cases.py (15 classes, 100 each)

Usage: python3 code/generate_instances.py [timing|tiny|edge|all] [--out DIR] [--only ID ...]
Without --out the files are written to data/instances/<set>/. The MD5 of every generated file is compared with
the MD5SUMS file of its set, and the script exits with status 1 on any mismatch."""
import argparse
import hashlib
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mptlib import gen_profiles, gen_tiny, timing_grid, instance_id, write_psc  # noqa: E402


def read_sums(path):
    sums = {}
    if os.path.exists(path):
        for line in open(path):
            h, name = line.split()
            sums[name] = h
    return sums


def gen_set(name, out, only):
    os.makedirs(out, exist_ok=True)
    files = []
    if name == 'timing':
        for (J, r, I, K, s) in timing_grid():
            iid = instance_id(J, r, I, K, s)
            if only and iid not in only: continue
            path = os.path.join(out, iid + '.psc'); write_psc(gen_profiles(J, r, I, K, s), path); files.append(path)
    elif name == 'tiny':
        for t in range(120):
            iid = 'tiny_%03d' % t
            if only and iid not in only: continue
            path = os.path.join(out, iid + '.psc'); write_psc(gen_tiny(t), path); files.append(path)
    elif name == 'edge':
        import edge_cases as E
        for ci, cls in enumerate(E.CLASSES):
            for t in range(100):
                iid = '%s_%03d' % (cls, t)
                if only and iid not in only: continue
                ins = E.make(cls, random.Random(E.BASE_SEED + 1000 * ci + t))
                path = os.path.join(out, iid + '.psc'); E.write_psc(ins, path); files.append(path)
    sums = read_sums(os.path.join(ROOT, 'data', 'instances', name, 'MD5SUMS'))
    bad = 0
    for path in files:
        h = hashlib.md5(open(path, 'rb').read()).hexdigest()
        if sums.get(os.path.basename(path)) != h:
            bad += 1; print('MD5 mismatch:', path)
    print('%s: %d files written to %s, %d match the recorded MD5' % (name, len(files), out, len(files) - bad))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('which', nargs='?', default='all', choices=['timing', 'tiny', 'edge', 'all'])
    ap.add_argument('--out', default=None, help='output directory (default data/instances/<set>)')
    ap.add_argument('--only', nargs='*', default=None, help='instance ids to generate (default all)')
    a = ap.parse_args()
    bad = 0
    for name in (['timing', 'tiny', 'edge'] if a.which == 'all' else [a.which]):
        out = a.out or os.path.join(ROOT, 'data', 'instances', name)
        bad += gen_set(name, out, set(a.only) if a.only else None)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
