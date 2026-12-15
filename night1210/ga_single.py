# -*- coding: utf-8 -*-
"""Single-element finite-difference check (debug companion to grad_audit.py).

The scope-level audit gives cos ~ 0.05 with a stable ratio across step sizes, which means the
dumped gradient is uniformly ~20x larger than the derivative of the reported (mean) loss *or*
the scope perturbation is not doing what we think. This isolates one element: pick the element
with the largest |g| in one tensor, move it by +-delta, and compare (L+ - L-) / (2 delta g).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grad_audit as ga  # noqa: E402

ROOT = ga.ROOT
ADAPTER = os.path.join(ROOT, 'out_al_a2.gguf')
DUMP = os.path.join(ga.HERE, 'gradaudit_vk')
TENSOR = 'blk.23.ffn_down.weight.lora_b'


def main():
    backend = sys.argv[1] if len(sys.argv) > 1 else 'vk'
    ad = ga.Adapter(ADAPTER)
    g = np.fromfile(os.path.join(DUMP, TENSOR + '.grad.f32'), dtype='<f4')
    p = np.fromfile(os.path.join(DUMP, TENSOR + '.param.f32'), dtype='<f4')
    k = int(np.argmax(np.abs(g)))
    gk, pk = float(g[k]), float(p[k])
    delta = 0.02 / abs(gk)
    delta = min(delta, 1e-3)
    print('tensor=%s idx=%d  g=%.6g  theta=%.6g  delta=%.3g  predicted dL=%.4g' % (
        TENSOR, k, gk, pk, delta, delta * gk), flush=True)
    p_plus = {TENSOR: p.copy()}
    p_minus = {TENSOR: p.copy()}
    p_plus[TENSOR][k] = np.float32(pk + delta)
    p_minus[TENSOR][k] = np.float32(pk - delta)
    fa = os.path.join(ga.HERE, '_gs_plus.gguf')
    fm = os.path.join(ga.HERE, '_gs_minus.gguf')
    ad.write(fa, p_plus)
    ad.write(fm, p_minus)
    L0 = ga.run(backend, ADAPTER, 'single0')
    Lp = ga.run(backend, fa, 'single_plus')
    Lm = ga.run(backend, fm, 'single_minus')
    for f in (fa, fm):
        if os.path.exists(f):
            os.remove(f)
    print('L0=%.9g L+=%.9g L-=%.9g' % (L0, Lp, Lm))
    cos = (Lp - Lm) / (2 * delta * gk)
    print('cos = (L+ - L-) / (2*delta*g) = %.6f   (1 = exact)' % cos)


if __name__ == '__main__':
    main()
