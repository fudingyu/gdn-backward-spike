# -*- coding: utf-8 -*-
"""Infer the corpus generator's BFS tie-breaking by re-solving grid-nav records."""
import re, sys, itertools, collections

v = open('data_sft_v8.txt', 'rb').read().decode('utf-8')
pat = re.compile(r'<\|im_start\|>user\n(.*?)<\|im_end\|>\n<\|im_start\|>assistant\n(.*?)<\|im_end\|>\n', re.S)
recs = pat.findall(v)

grid = [(p, a) for (p, a) in recs if p.startswith('机器人在')]
print('grid records', len(grid), file=sys.stderr)

DIRS = {'U': (-1, 0), 'D': (1, 0), 'L': (0, -1), 'R': (0, 1)}
DIRCH = {(-1, 0): 'U', (1, 0): 'D', (0, -1): 'L', (0, 1): 'R'}


def parse(p):
    m = re.search(r'在 (\d+)×(\d+) 网格的位置 \((\d+),(\d+)\)，要去 \((\d+),(\d+)\)。', p)
    if not m:
        return None
    W, H, sr, sc, gr, gc = map(int, m.groups())
    obs = set()
    seg = p.split('障碍格：')
    if len(seg) > 1:
        for a, b in re.findall(r'\((\d+),(\d+)\)', seg[1].split('。')[0]):
            obs.add((int(a), int(b)))
    door = sw = None
    md = re.search(r'格 \((\d+),(\d+)\) 是锁着的门，必须先经过开关格 \((\d+),(\d+)\)', p)
    if md:
        door = (int(md.group(1)), int(md.group(2)))
        sw = (int(md.group(3)), int(md.group(4)))
    return W, H, (sr, sc), (gr, gc), obs, door, sw


def bfs(W, H, start, goal, obs, door, sw, order):
    """order: sequence of move chars tried in this priority."""
    # state: (r, c, unlocked)
    init = (start[0], start[1], 0)
    dist = {init: 0}
    prev = {init: None}
    q = collections.deque([init])
    while q:
        st = q.popleft()
        r, c, un = st
        if (r, c) == goal:
            # reconstruct
            path = []
            s = st
            while prev[s] is not None:
                path.append(s)
                s = prev[s]
            path.append(s)
            path.reverse()
            return [(x[0], x[1]) for x in path]
        for ch in order:
            dr, dc = DIRS[ch]
            nr, nc = r + dr, c + dc
            if not (0 <= nr < H and 0 <= nc < W):
                continue
            if (nr, nc) in obs:
                continue
            nun = un
            if door is not None and (nr, nc) == door:
                if not un:
                    continue
            if sw is not None and (nr, nc) == sw:
                nun = 1
            nst = (nr, nc, nun)
            if nst in dist:
                continue
            dist[nst] = dist[st] + 1
            prev[nst] = st
            q.append(nst)
    return None


def fmt(path):
    moves = ''.join(DIRCH[(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])] for i in range(len(path) - 1))
    return moves + ' ; ' + ' '.join('(%d,%d)' % p for p in path)


# sample
import random
random.seed(7)
sample = random.sample(grid, 240)
best = None
for order in itertools.permutations('UDLR'):
    ok = 0
    bad = []
    for p, a in sample:
        pr = parse(p)
        if pr is None:
            continue
        W, H, s, g, obs, door, sw = pr
        path = bfs(W, H, s, g, obs, door, sw, order)
        if path is None:
            bad.append((p, 'nopath'))
            continue
        if fmt(path) == a:
            ok += 1
        else:
            bad.append((p, fmt(path), a))
    print('order=%s ok=%d/%d' % (''.join(order), ok, len(sample)), file=sys.stderr)
    if best is None or ok > best[0]:
        best = (ok, order, bad)
print('BEST order', ''.join(best[1]), best[0], '/', len(sample), file=sys.stderr)
for b in best[2][:3]:
    print('MISMATCH', file=sys.stderr)
    print('  P:', b[0][:150], file=sys.stderr)
    if len(b) == 3:
        print('  MINE:', b[1], file=sys.stderr)
        print('  CORP:', b[2], file=sys.stderr)
