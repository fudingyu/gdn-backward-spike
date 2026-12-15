"""Compare two gdn_back_probe logs (cpu vs vk): analytic-vs-FD and analytic-vs-analytic."""
import re
import sys

KEYS = ('forward out', 'analytic q', 'analytic k', 'analytic v', 'analytic g',
        'analytic b', 'analytic s', 'fd q', 'fd k', 'fd v', 'fd g', 'fd b', 'fd s')

def load(path):
    d = {}
    for line in open(path, errors='ignore'):
        for key in KEYS:
            if line.startswith(key + ':'):
                d[key] = [float(x) for x in line[len(key) + 1:].split()]
    return d

def maxerr(a, b):
    if not a or not b or len(a) != len(b):
        return float('nan')
    return max(abs(x - y) for x, y in zip(a, b))

def main(p1, p2=None):
    d1 = load(p1)
    print(f"{p1}:")
    for pfx in 'qkv gbs'.replace(' ', ''):
        a = d1.get('analytic ' + pfx, [])
        f = d1.get('fd ' + pfx, [])
        print(f"  {pfx}: analytic-vs-FD max={maxerr(a, f):.3e}")
    if p2:
        d2 = load(p2)
        print(f"{p2} vs {p1}:")
        for pfx in 'qkv gbs'.replace(' ', ''):
            a1 = d1.get('analytic ' + pfx, [])
            a2 = d2.get('analytic ' + pfx, [])
            print(f"  {pfx}: analytic-vs-analytic max={maxerr(a1, a2):.3e}")

if __name__ == '__main__':
    main(*sys.argv[1:])
