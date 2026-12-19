# -*- coding: utf-8 -*-
import array, glob, math, os, subprocess, sys, time

ROOT = r'C:\MyData\Development\ZCode\gdn-backward-spike'
HERE = os.path.join(ROOT, 'night1210')
LLAMA = r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp'
TGT = 'attn_qkv,attn_gate,attn_q,attn_k,attn_v,attn_output,ffn_'
corp = os.path.join(HERE, '_diag_b4.txt')

def load_grads(od):
    g = {}
    for p in glob.glob(os.path.join(od, '*.grad.f32')):
        a = array.array('f')
        a.frombytes(open(p, 'rb').read())
        g[os.path.basename(p)] = a
    return g

def run_vk(tag, skip_ops):
    od = os.path.join(HERE, f'_diag_op_{tag}')
    os.makedirs(od, exist_ok=True)
    for p in glob.glob(os.path.join(od, '*.f32')):
        os.remove(p)
    out = os.path.join(HERE, f'_diag_op_{tag}.gguf')
    log = os.path.join(HERE, f'_diag_op_{tag}.log')
    env = dict(os.environ)
    for k in list(env):
        if k.startswith(('GGML_OPT_', 'GGML_FT_', 'LLAMA_', 'GGML_VK_', 'GGML_DUMP_')):
            del env[k]
    env['PATH'] = ROOT + ';' + os.path.join(ROOT, 'vk_finetune_pkg') + ';' + r'C:\winlibs-x86_64-posix-seh-gcc-16.2.0-llvm-23.1.3-mingw-w64ucrt-14.0.0-r3\mingw64\bin;' + env.get('PATH', '')
    env.update({
        'LLAMA_CTX_PAD': '64',
        'GGML_OPT_MASK_PROMPT': '1',
        'GGML_OPT_SANITIZE_GRAD': '0',
        'GGML_OPT_GRAD_RAW': od + '|lora_b',
        'GGML_VK_FORCE_F32_ACC': '1',
        'GGML_VK_OUT_PROD_F16': '0',
    })
    if skip_ops:
        env['GGML_VK_SKIP_OPS'] = skip_ops
    exe = os.path.join(LLAMA, 'build-vk', 'bin', 'llama-finetune.exe')
    cmd = [
        exe, '-m', 'qwen35-08b-f16.gguf', '-f', corp,
        '-c', '192', '-b', '192', '-ub', '192',
        '--epochs', '1', '--val-split', '0', '-lr', '1e-9',
        '-t', '8', '-ngl', '99',
        '--lora-r', '8', '--lora-targets', TGT, '-o', out,
    ]
    t0 = time.time()
    with open(log, 'wb') as fo:
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fo, stderr=subprocess.STDOUT).returncode
    dt = time.time() - t0
    if os.path.exists(out):
        os.remove(out)
    return rc, dt, load_grads(od)

def score(ref, g):
    def blk_cos(b):
        sc = sv = sd = 0.0
        for k, a in ref.items():
            if not k.startswith(f'blk.{b}.'):
                continue
            x = g[k]
            sc += sum(u * u for u in a)
            sv += sum(u * u for u in x)
            sd += sum(u * w for u, w in zip(a, x))
        return sd / (math.sqrt(sc * sv) + 1e-30)
    tc = tv = td = 0.0
    for k, a in ref.items():
        x = g[k]
        tc += sum(u * u for u in a)
        tv += sum(u * u for u in x)
        td += sum(u * w for u, w in zip(a, x))
    return blk_cos(23), blk_cos(22), blk_cos(18), blk_cos(10), blk_cos(0), td / (math.sqrt(tc * tv) + 1e-30), math.sqrt(tv / tc)

ref = load_grads(os.path.join(HERE, '_diag_b_cpu'))
assert len(ref) == 132, f'missing cpu ref: {len(ref)}'

groups = [
    ('gdn_spec',  'SOLVE_TRI,CUMSUM,SSM_CONV,SSM_CONV_BACK,L2_NORM,TRI,PAD,CONCAT'),
    ('norm_back', 'RMS_NORM,RMS_NORM_BACK,SILU_BACK,ROPE,ROPE_BACK,SOFT_MAX,SOFT_MAX_BACK'),
    ('acc_rep',   'ACC,SET,REPEAT,REPEAT_BACK,SUM_ROWS,SUM'),
    ('matmul',    'MUL_MAT,OUT_PROD'),
    ('elemwise',  'ADD,SUB,MUL,DIV,SCALE,UNARY,SQR,SQRT,LOG,CLAMP'),
    ('copy_cont', 'CONT,CPY'),
]
print(f'{"tag":12s} {"dt":>5s} {"b23":>8s} {"b22":>8s} {"b18":>8s} {"b10":>8s} {"b0":>8s} {"tot_cos":>8s} {"rat":>7s}', flush=True)
for tag, ops in groups:
    rc, dt, g = run_vk(tag, ops)
    if rc != 0:
        print(f'{tag:12s} FAIL rc={rc}', flush=True)
        continue
    b23, b22, b18, b10, b0, tc, rat = score(ref, g)
    print(f'{tag:12s} {dt:5.1f} {b23:8.5f} {b22:8.5f} {b18:8.5f} {b10:8.5f} {b0:8.5f} {tc:8.5f} {rat:7.4f}', flush=True)
