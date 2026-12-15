# -*- coding: utf-8 -*-
"""Finite-difference audit of the training graph's backward pass.

The only gradient check so far compared CPU with Vulkan (blk.23 0.04% ... blk.0 99.99%). Both
backends run the same graph, so an error shared by both is invisible to that comparison. This
script asks the question directly: is the computed gradient the gradient?

Method (directional central difference, per scope = a group of LoRA tensors):
  1. one training step from a saved adapter (LLAMA_TRAIN_INIT_LORA, lr ~ 0), dumping the gradients
     and values of every LoRA tensor (GGML_OPT_GRAD_RAW) and the scalar loss L0 (TOKCE_LOSS);
  2. write two adapter copies, theta + t*g and theta - t*g, where g is the computed gradient of
     the scope's tensors (others untouched), t chosen so the predicted change t*|g|^2 equals a
     target that is far above the loss resolution but keeps the parameter moves small;
  3. rerun the forward on each copy: L+ and L-.
Then  cos = (L+ - L-) / (2 t |g|^2)  =  (g_true . g) / |g|^2 : 1 for an exact backward pass;
     otherwise the cosine between the computed and the true gradient (x |g_true|/|g|).
A random direction of the same norm is the control (cos ~ 0).

Usage:
  python -I grad_audit.py --adapter out_al_a2.gguf --backend vk [--groups 4] [--target 0.05]
Backends: vk = build-vk/bin/llama-finetune.exe, cpu = build-cpu/bin/llama-finetune.exe.
The iGPU serves one llama process at a time: refuse to start if another is running.
"""
import argparse
import glob
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LLAMA = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp'
BIN = {'vk': os.path.join(LLAMA, 'build-vk', 'bin', 'llama-finetune.exe'),
       'cpu': os.path.join(LLAMA, 'build-cpu', 'bin', 'llama-finetune.exe')}
sys.path.insert(0, os.path.join(LLAMA, 'gguf-py'))
import gguf  # noqa: E402

CTX = '32'
OUT = 'night1210/_tmp_ga_out.gguf'


def busy():
    out = subprocess.run(['ps', '-W'], capture_output=True, text=True, errors='replace').stdout
    return bool(re.search(r'llama-(finetune|server|perplexity)', out))


def wait_idle(limit=30):
    for _ in range(limit):
        if not busy():
            return
        time.sleep(1)
    raise SystemExit('GPU busy: another llama process is running')


def read_loss(log):
    """(scalar loss, 9 significant digits; sum of the per-token CE) of the last step."""
    if not os.path.exists(log):
        return None, None
    t = open(log, encoding='utf-8', errors='replace').read().replace('\r', '\n')
    m = re.findall(r'TOKCE_LOSS iter=\d+ loss=(\S+)', t)
    return (float(m[-1]) if m else None), None


def run(backend, adapter, tag, env_extra=None):
    """One forward(+backward) step on gradaudit.txt from `adapter` (train mode, lr ~ 0)."""
    wait_idle()
    log = os.path.join(HERE, 'ga_%s_%s.log' % (tag, backend))
    tok = os.path.join(HERE, 'ga_%s_%s.tokce.txt' % (tag, backend))
    for p in (log, tok):
        if os.path.exists(p):
            os.remove(p)
    env = dict(os.environ)
    for k in list(env):
        if k.startswith(('GGML_OPT_', 'GGML_FT_', 'LLAMA_', 'GGML_VK_', 'GGML_DUMP_')):
            del env[k]
    env.update({'LLAMA_TRAIN_INIT_LORA': adapter, 'LLAMA_CTX_PAD': CTX, 'GGML_OPT_TOKCE': tok})
    if backend == 'vk':
        env.update({'GGML_VK_FORCE_F32_ACC': '1', 'GGML_VK_OUT_PROD_F16': '0'})
    if env_extra:
        env.update(env_extra)
    cmd = [BIN[backend], '-m', 'qwen35-08b-f16.gguf', '-f', 'night1210/gradaudit.txt',
           '-c', CTX, '-b', CTX, '-ub', CTX, '--epochs', '1', '--val-split', '0', '-lr', '1e-9',
           '-t', '8', '-ngl', '99', '--lora-r', '8', '-o', OUT]
    with open(log, 'wb') as fo:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fo, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise SystemExit('run %s/%s failed rc=%d, see %s' % (tag, backend, rc, log))
    return read_loss(log)[0]


class Adapter:
    """Byte-level access to the F32 tensors of a LoRA GGUF (tensor data is stored raw in the file)."""

    def __init__(self, path):
        self.path = path
        self.r = gguf.GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}

    def get(self, name):
        t = self.t[name]
        return np.array(t.data, dtype=np.float32).reshape(tuple(int(x) for x in t.shape))

    def write(self, dst, changes):
        ba = bytearray(open(self.path, 'rb').read())
        for name, arr in changes.items():
            t = self.t[name]
            a = np.ascontiguousarray(arr, dtype='<f4').reshape(tuple(int(x) for x in t.shape))
            assert a.nbytes == int(t.data.nbytes), name
            off = int(t.data_offset)
            ba[off:off + a.nbytes] = a.tobytes()
        with open(dst, 'wb') as f:
            f.write(ba)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', default='out_al_a2.gguf')
    ap.add_argument('--backend', choices=('vk', 'cpu'), default='vk')
    ap.add_argument('--groups', type=int, default=4, help='layers per scope')
    ap.add_argument('--target', type=float, default=0.05, help='predicted |dL| on the scalar loss')
    ap.add_argument('--max-move', type=float, default=0.01, help='cap on the largest |dtheta|')
    ap.add_argument('--scopes', default='', help='optional comma list: all, rand, L0-3, L4-7, ...')
    args = ap.parse_args()

    outdir = os.path.join(HERE, 'gradaudit_%s' % args.backend)
    os.makedirs(outdir, exist_ok=True)
    for p in glob.glob(os.path.join(outdir, '*.f32')):
        os.remove(p)
    base_adapter = os.path.join(ROOT, args.adapter)
    ad = Adapter(base_adapter)
    names = sorted(n for n in ad.t if n.endswith(('.lora_a', '.lora_b')))

    # ---- 1. gradients at the audit point ----
    t0 = time.time()
    L0 = run(args.backend, base_adapter, 'grad', {'GGML_OPT_GRAD_RAW': outdir + '|lora_a,lora_b'})
    grad, param = {}, {}
    for n in names:
        gp, pp = (os.path.join(outdir, n + s) for s in ('.grad.f32', '.param.f32'))
        if os.path.exists(gp) and os.path.exists(pp):
            grad[n] = np.fromfile(gp, dtype='<f4')
            param[n] = np.fromfile(pp, dtype='<f4')
    names = sorted(grad)
    assert names, 'no gradient files dumped'
    assert L0 is not None, 'no TOKCE_LOSS in the gradient run log'
    print('backend=%s adapter=%s  L0=%.9g  tensors with grad=%d  |g_all|=%.6g  (%.0fs)' % (
        args.backend, args.adapter, L0, len(names),
        float(np.linalg.norm(np.concatenate(list(grad.values())))), time.time() - t0), flush=True)
    np.save(os.path.join(outdir, 'grad_all.npy'),
            np.concatenate([grad[n] for n in names]))

    layer_of = lambda n: int(n.split('.')[1])                 # noqa: E731
    n_layers = 1 + max(layer_of(n) for n in names)

    scopes = []
    if args.scopes:
        for s in args.scopes.split(','):
            if s in ('all', 'rand'):
                scopes.append((s, list(range(n_layers))))
            else:
                m = re.match(r'L(\d+)-(\d+)$', s)
                scopes.append((s, list(range(int(m.group(1)), int(m.group(2)) + 1))))
    else:
        scopes.append(('all', list(range(n_layers))))
        scopes.append(('rand', list(range(n_layers))))
        for lo in range(0, n_layers, args.groups):
            scopes.append(('L%d-%d' % (lo, min(lo + args.groups, n_layers) - 1),
                           list(range(lo, min(lo + args.groups, n_layers)))))

    rng = np.random.default_rng(12345)
    print('%-7s %6s %10s %9s %8s %10s %10s %10s %8s' % (
        'scope', 'ntens', '|g|', 't', 'max|dth|', 'pred dL', 'L+', 'L-', 'cos'))
    results = []
    fa, fm = (os.path.join(HERE, '_ga_%s.gguf' % s) for s in ('plus', 'minus'))
    for label, layers in scopes:
        sn = [n for n in names if layer_of(n) in layers]
        g = np.concatenate([grad[n] for n in sn])
        gn = float(np.linalg.norm(g))
        if label == 'rand':
            u = rng.standard_normal(g.shape).astype(np.float32)
            g = u * (gn / float(np.linalg.norm(u)))     # same norm, random direction
        t = args.target / (gn * gn) if gn > 0 else 0.0
        move = t * float(np.abs(g).max())
        if move > args.max_move:
            t *= args.max_move / move
        pred = t * gn * gn                                 # predicted (L+ - L-) / 2
        if pred < 1e-6:
            print('%-7s %6d %10.3g  gradient too small for finite differences' % (label, len(sn), gn))
            continue
        d = (t * g).astype(np.float32)
        plus, minus, off = {}, {}, 0
        for n in sn:
            k = grad[n].size
            plus[n] = param[n] + d[off:off + k]
            minus[n] = param[n] - d[off:off + k]
            off += k
        ad.write(fa, plus)
        ad.write(fm, minus)
        Lp = run(args.backend, fa, 'plus_%s' % label)
        Lm = run(args.backend, fm, 'minus_%s' % label)
        if Lp is None or Lm is None:
            print('%-7s  loss unreadable' % label)
            continue
        cos = (Lp - Lm) / (2 * pred)
        print('%-7s %6d %10.4g %9.3g %8.4f %10.6f %10.6f %10.6f %8.4f' % (
            label, len(sn), gn, t, t * float(np.abs(g).max()), pred, Lp, Lm, cos), flush=True)
        results.append('%s ntens=%d gnorm=%.6g pred=%.6g Lp=%.9g Lm=%.9g cos=%.6f' % (
            label, len(sn), gn, pred, Lp, Lm, cos))
    with open(os.path.join(outdir, 'audit_%s.txt' % os.path.splitext(args.adapter)[0]), 'w',
              encoding='utf-8', newline='\n') as f:
        f.write('backend=%s adapter=%s L0=%.9g\n' % (args.backend, args.adapter, L0))
        f.write('\n'.join(results) + '\n')
    for p in (fa, fm, os.path.join(ROOT, OUT)):
        if os.path.exists(p):
            os.remove(p)
    print('done in %.0fs -> %s' % (time.time() - t0, outdir))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
