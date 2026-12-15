# -*- coding: utf-8 -*-
"""Build a fixed permutation of the n = 20 lookup corpus (12-13 review).

Why: item 0 (the first record in the file) is answered correctly in all four scheduled n = 20
runs, while 8 of the 20 items are never learned by any of them. Two explanations fit:
  (a) item effect   - that particular answer is easier to store;
  (b) position effect - the first record of the stream / the first window is special (c = 32
      windows start on record boundaries, so record 0 is always at a clean start and is the only
      record in the window that never appears "with context").
A rotation separates them: with item 12 first (never learned by any run) and item 0 moved to
position 8, a position effect turns 12 correct and can break 0; an item effect leaves 0 correct
and 12 wrong at position 0.

usage: python -I night1210/make_rot.py <in.txt> <out.txt> <shift>
"""
import re
import sys

REC = re.compile(r'<\|im_start\|>user\n.*?<\|im_end\|>\n<\|im_start\|>assistant\n.*?<\|im_end\|>\n', re.S)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    # 3rd arg: a shift (rotation) or an explicit comma-separated order "12,5,17,..."
    if ',' in sys.argv[3]:
        order = [int(x) for x in sys.argv[3].split(',')]
        shift = None
    else:
        shift = int(sys.argv[3])
    text = open(src, encoding='utf-8').read()
    recs = REC.findall(text)
    assert ''.join(recs) == text, 'corpus is not a clean concatenation of records'
    n = len(recs)
    if shift is not None:
        k = shift % n
        order = list(range(k, n)) + list(range(k))
    assert sorted(order) == list(range(n)), 'order must be a permutation of 0..%d' % (n - 1)
    out = ''.join(recs[i] for i in order)
    open(dst, 'w', encoding='utf-8', newline='\n').write(out)
    qs = [re.search(r'<\|im_start\|>user\n(.*?)<\|im_end\|>', r, re.S).group(1) for r in recs]
    ns = [re.search(r'<\|im_start\|>assistant\n(.*?)<\|im_end\|>', r, re.S).group(1) for r in recs]
    print('%s: %d records, %s' % (dst, n, 'rotation by %d' % k if shift is not None else 'explicit order'))
    print('new position -> original item -> (question, answer)')
    for pos, old in enumerate(order):
        print('  %2d -> %2d  %s %s%s' % (pos, old, qs[old], ns[old],
                                        '   <-- moved off position 0' if old == 0 else
                                        ('   <-- new position 0' if pos == 0 else '')))


if __name__ == '__main__':
    main()
