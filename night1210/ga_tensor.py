# -*- coding: utf-8 -*-
"""Per-tensor finite-difference check: perturb every element of ONE tensor along its gradient."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grad_audit as ga  # noqa: E402

ADAPTER = os.path.join(ga.ROOT, 'out_al_a2.gguf')
DUMP = os.path.join(ga.HERE, 'gradaudit_vk')


def check(backend, tensor, target=0.05, cap=0.002):
    ad = ga.Adapter(ADAPTER)
    g = np.fromfile(os.path.join(DUMP, tensor + '.grad.f32'), dtype='<f4')
    p = np.fromfile(os.path.join(DUMP, tensor + '.param.f32'), dtype='<f4')
    gn = float(np.linalg.norm(g))
    t = target / (gn * gn)
    if t * float(np.abs(g).max()) > cap:
        t = cap / float(np.abs(g).max())
    pred = t * gn * gn
    d = (t * g).astype(np.float32)
    fa = os.path.join(ga.HERE, '_gt_plus.gguf')
    fm = os.path.join(ga.HERE, '_gt_minus.gguf')
    ad.write(fa, {tensor: p + d})
    ad.write(fm, {tensor: p - d})
    L0 = ga.run(backend, ADAPTER, 't0')
    Lp = ga.run(backend, fa, 'tplus')
    Lm = ga.run(backend, fm, 'tminus')
    for f in (fa, fm):
        if os.path.exists(f):
            os.remove(f)
    print('%-42s |g|=%9.4g t=%9.3g max|d|=%.3g  L0=%.9g L+=%.9g L-=%.9g  cos=%.4f' % (
        tensor, gn, t, t * float(np.abs(g).max()), L0, Lp, Lm, (Lp - Lm) / (2 * pred)),
        flush=True)


if __name__ == '__main__':
    backend = sys.argv[1] if len(sys.argv) > 1 else 'vk'
    for name in ('blk.23.ffn_down.weight.lora_b',
                 'blk.20.ffn_down.weight.lora_b',
                 'blk.23.attn_qkv.weight.lora_b',
                 'blk.0.ssm_alpha.weight.lora_b'):
        check(backend, name)
