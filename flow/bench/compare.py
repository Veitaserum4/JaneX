#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""How far two builds' fields are apart: compare.py a_90.vol b_90.vol (nvflowbench ... dump=90)."""
import struct
import sys

import numpy as np


def read(path):
    data = open(path, 'rb').read()
    head = struct.unpack('6i', data[:24])
    lo, n = np.array(head[:3]), np.array(head[3:])
    cells = int(np.prod(n))
    fields = np.frombuffer(data, np.float32, 2 * cells, 24).reshape(2, n[2], n[1], n[0])
    return lo, n, fields


def main():
    (la, na, a), (lb, nb, b) = read(sys.argv[1]), read(sys.argv[2])
    lo, hi = np.minimum(la, lb), np.maximum(la + na, lb + nb)

    def place(l, n, f):
        out = np.zeros((2, *(hi - lo)[::-1]), np.float32)
        o = l - lo
        out[:, o[2]:o[2] + n[2], o[1]:o[1] + n[1], o[0]:o[0] + n[0]] = f
        return out
    a, b = place(la, na, a), place(lb, nb, b)
    for name, x, y in zip(('smoke', 'temperature'), a, b):
        total = max(float(x.sum()), 1e-9)
        print(f'{name}: total {x.sum():.1f} and {y.sum():.1f} ({100 * (float(y.sum()) / total - 1):+.3f}%), '
              f'mean difference {100 * float(np.abs(x - y).sum()) / total:.3f}% of it, largest {np.abs(x - y).max():.4f} of {x.max():.3f}')


main()
