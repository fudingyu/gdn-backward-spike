import sys, numpy as np
sys.path.insert(0, r'C:\MyData\Development\QoderTest\lsa_stage2_gpu\llama.cpp\gguf-py')
import gguf

def tensor_rms(path):
    r = gguf.GGUFReader(path)
    out = {}
    for t in r.tensors:
        a = t.data.view(np.float32).astype(np.float64)
        out[str(t.name)] = float(np.sqrt(np.mean(a**2))) if a.size else 0.0
    return out

base = tensor_rms(sys.argv[1])
others = [(n, tensor_rms(p)) for n, p in (a.split('=', 1) for a in sys.argv[2:])]

print(f'{"tensor":44s} ' + ' '.join(f'{n:>14s}' for n, _ in others))
for k in sorted(base):
    if base[k] < 1e-9 and all(o.get(k, 0) < 1e-9 for _, o in others):
        continue
    row = f'{k:44s} ' + ' '.join(f'{o.get(k, float("nan")):14.5f}' for _, o in others)
    print(row)
