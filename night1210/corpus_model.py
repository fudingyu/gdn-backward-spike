# -*- coding: utf-8 -*-
"""Exact parser + formatter for the three corpus task families.

Purpose: if format(parse(rec)) == rec for every corpus record, the formatter is a
faithful inverse of the generator's template, so generated records are in-distribution
by construction (text-wise), not merely "similar".

Families
  grid   : BFS shortest path on a W x H grid with obstacles, optional locked door that
           requires passing a switch cell first. Tie-break order UDLR (verified
           1833/1833 against the corpus).
  cont   : n containers on a chain graph c0->c1->...->c{n-1}; capacities; optional rule
           "c_k may only send when amount >= K"; answer is a transfer sequence as JSON.
  prog   : straight-line register program with repeat / if, answer is one variable's
           final value as JSON.
"""
import re
import json
import collections

REC_RE = re.compile(
    r'<\|im_start\|>user\n(.*?)<\|im_end\|>\n<\|im_start\|>assistant\n(.*?)<\|im_end\|>\n',
    re.S)

DIRS = {'U': (-1, 0), 'D': (1, 0), 'L': (0, -1), 'R': (0, 1)}
DIRCH = {(-1, 0): 'U', (1, 0): 'D', (0, -1): 'L', (0, 1): 'R'}
BFS_ORDER = 'UDLR'


# --------------------------------------------------------------------------- grid
GRID_RE = re.compile(
    r'^机器人在 (\d+)×(\d+) 网格的位置 \((\d+),(\d+)\)，要去 \((\d+),(\d+)\)。'
    r'障碍格：([^。]*)。'
    r'(?:格 \((\d+),(\d+)\) 是锁着的门，必须先经过开关格 \((\d+),(\d+)\) 才能进门。)?'
    r'每步可 上\(U\)/下\(D\)/左\(L\)/右\(R\) 移动一格，不能出界或进障碍格。'
    r'请给出最短移动序列（如 RRDLLU）。$')


def parse_grid(p):
    m = GRID_RE.match(p)
    if not m:
        return None
    W, H, sr, sc, gr, gc = (int(m.group(i)) for i in range(1, 7))
    obs = [tuple(int(x) for x in t) for t in re.findall(r'\((\d+),(\d+)\)', m.group(7))]
    door = sw = None
    if m.group(8) is not None:
        door = (int(m.group(8)), int(m.group(9)))
        sw = (int(m.group(10)), int(m.group(11)))
    return dict(W=W, H=H, start=(sr, sc), goal=(gr, gc), obs=obs, door=door, switch=sw)


def fmt_grid(g):
    obs = '、'.join('(%d,%d)' % o for o in g['obs'])
    s = '机器人在 %d×%d 网格的位置 (%d,%d)，要去 (%d,%d)。障碍格：%s。' % (
        g['W'], g['H'], g['start'][0], g['start'][1], g['goal'][0], g['goal'][1], obs)
    if g['door'] is not None:
        s += '格 (%d,%d) 是锁着的门，必须先经过开关格 (%d,%d) 才能进门。' % (
            g['door'][0], g['door'][1], g['switch'][0], g['switch'][1])
    s += '每步可 上(U)/下(D)/左(L)/右(R) 移动一格，不能出界或进障碍格。请给出最短移动序列（如 RRDLLU）。'
    return s


def solve_grid(g, order=BFS_ORDER):
    """Shortest path as a list of cells, honouring obstacles + the door/switch rule."""
    W, H = g['W'], g['H']
    obs = set(g['obs'])
    door, sw = g['door'], g['switch']
    start, goal = g['start'], g['goal']
    init = (start[0], start[1], 0)
    prev = {init: None}
    q = collections.deque([init])
    while q:
        st = q.popleft()
        if (st[0], st[1]) == goal:
            path = []
            while st is not None:
                path.append((st[0], st[1]))
                st = prev[st]
            return path[::-1]
        for ch in order:
            dr, dc = DIRS[ch]
            nr, nc = st[0] + dr, st[1] + dc
            if not (0 <= nr < H and 0 <= nc < W):
                continue
            if (nr, nc) in obs:
                continue
            nun = st[2]
            if door is not None and (nr, nc) == door and not st[2]:
                continue
            if sw is not None and (nr, nc) == sw:
                nun = 1
            nst = (nr, nc, nun)
            if nst in prev:
                continue
            prev[nst] = st
            q.append(nst)
    return None


def fmt_grid_answer(path):
    moves = ''.join(DIRCH[(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])]
                    for i in range(len(path) - 1))
    return moves + ' ; ' + ' '.join('(%d,%d)' % p for p in path)


# ----------------------------------------------------------------------- container
CONT_RE = re.compile(
    r'^有 (\d+) 个容器 c0\.\.c(\d+)。初始量 = \(([^)]*)\)，容量 = \(([^)]*)\)。'
    r'允许转移方向：([^。]*)。'
    r'(?:规则：(c\d+) (?:的当前量 ≥ (\d+) 时才允许从 c\d+ 转出|至少接收过一次转移后，才允许从 c\d+ 转出)。)?'
    r'每次转移需指定源、目标与数量；转出后源不为负，转入后不超过容量。'
    r'目标是最终各容器量达到 = \(([^)]*)\)，步数不超过 (\d+)。'
    r'请给出操作序列（如 c0→c1:3）。$')


def parse_cont(p):
    m = CONT_RE.match(p)
    if not m:
        return None
    n = int(m.group(1))
    if int(m.group(2)) != n - 1:
        return None
    init = [int(x) for x in m.group(3).split(', ')]
    cap = [int(x) for x in m.group(4).split(', ')]
    edges = [tuple(int(y) for y in t) for t in re.findall(r'c(\d+)→c(\d+)', m.group(5))]
    rule = None
    if m.group(6) is not None:
        k = int(m.group(6)[1:])
        # 'amount' rule carries a threshold; 'receive' rule has no number
        rule = ('amount', k, int(m.group(7))) if m.group(7) is not None else ('receive', k, None)
    tgt = [int(x) for x in m.group(8).split(', ')]
    return dict(n=n, init=init, cap=cap, edges=edges, rule=rule, target=tgt,
                step_cap=int(m.group(9)))


def fmt_cont(c):
    n = c['n']
    s = '有 %d 个容器 c0..c%d。初始量 = (%s)，容量 = (%s)。允许转移方向：%s。' % (
        n, n - 1, ', '.join(map(str, c['init'])), ', '.join(map(str, c['cap'])),
        '、'.join('c%d→c%d' % e for e in c['edges']))
    if c['rule'] is not None:
        kind, k, thr = c['rule']
        if kind == 'amount':
            s += '规则：c%d 的当前量 ≥ %d 时才允许从 c%d 转出。' % (k, thr, k)
        else:
            s += '规则：c%d 至少接收过一次转移后，才允许从 c%d 转出。' % (k, k)
    s += '每次转移需指定源、目标与数量；转出后源不为负，转入后不超过容量。'
    s += '目标是最终各容器量达到 = (%s)，步数不超过 %d。' % (
        ', '.join(map(str, c['target'])), c['step_cap'])
    s += '请给出操作序列（如 c0→c1:3）。'
    return s


def apply_ops(c, ops):
    """Return (ok, final_state, reason). ops: list of (src,dst,amt)."""
    cur = list(c['init'])
    received = [False] * c['n']
    for (s, d, a) in ops:
        if not (0 <= s < c['n'] and 0 <= d < c['n']):
            return False, cur, 'index'
        if (s, d) not in c['edges']:
            return False, cur, 'edge'
        if a <= 0:
            return False, cur, 'amount'
        if cur[s] < a:
            return False, cur, 'source_negative'
        if cur[d] + a > c['cap'][d]:
            return False, cur, 'overflow'
        if c['rule'] is not None:
            kind, k, thr = c['rule']
            if s == k:
                if kind == 'amount' and cur[s] < thr:
                    return False, cur, 'threshold'
                if kind == 'receive' and not received[s]:
                    return False, cur, 'no_receive'
        cur[s] -= a
        cur[d] += a
        received[d] = True
    return True, cur, 'ok'


def fmt_cont_answer(ops):
    return json.dumps({'ops': [[int(s), int(d), int(a)] for (s, d, a) in ops],
                       'min_steps': len(ops)}, separators=(', ', ': '))


# ------------------------------------------------------------------------- program
PROG_RE = re.compile(
    r'^程序变量初始值：(.*?)。执行：(.*?)。请给出程序执行结束后 (x\d) 的值（整数）。$')


def parse_prog(p):
    m = PROG_RE.match(p)
    if not m:
        return None
    init = {}
    for k, v in re.findall(r'(x\d) = (-?\d+)', m.group(1)):
        init[k] = int(v)
    stmts = m.group(2).split('；')
    return dict(init=init, stmts=stmts, query=m.group(3))


def fmt_prog(pr):
    order = sorted(pr['init'], key=lambda s: int(s[1:]))
    return '程序变量初始值：%s。执行：%s。请给出程序执行结束后 %s 的值（整数）。' % (
        '，'.join('%s = %d' % (k, pr['init'][k]) for k in order),
        '；'.join(pr['stmts']), pr['query'])


def _exec_simple(st, s):
    """Execute one non-block statement; return None if it does not parse."""
    m = re.match(r'^(x\d):=(x\d)$', s)
    if m:
        st[m.group(1)] = st[m.group(2)]
        return True
    m = re.match(r'^(x\d):=(x\d)([+-])(\d+)$', s)
    if m:
        v = st[m.group(2)]
        st[m.group(1)] = v + int(m.group(4)) if m.group(3) == '+' else v - int(m.group(4))
        return True
    return None


def _cond_holds(lhs, op, rhs):
    return {'=': lhs == rhs, '<': lhs < rhs, '>': lhs > rhs,
            '≤': lhs <= rhs, '≥': lhs >= rhs}[op]


def run_prog(pr):
    st = dict(pr['init'])
    for s in pr['stmts']:
        m = re.match(r'^重复(\d+)次\((.*)\)$', s)
        if m:
            for _ in range(int(m.group(1))):
                # inside a repeat block the corpus separates statements with ASCII ';'
                for inner in m.group(2).split(';'):
                    if _exec_simple(st, inner) is None:
                        return None
            continue
        m = re.match(r'^若(x\d)([=<>≤≥])(-?\d+) 则\((.*)\) 否则\((.*)\)$', s)
        if m:
            branch = m.group(4) if _cond_holds(st[m.group(1)], m.group(2), int(m.group(3))) \
                else m.group(5)
            if _exec_simple(st, branch) is None:
                return None
            continue
        if _exec_simple(st, s) is None:
            return None
    return st.get(pr['query'])


def fmt_prog_answer(v):
    return '{"value": %d}' % v


# ------------------------------------------------------------------------- helpers
def read_corpus(path):
    raw = open(path, 'rb').read().decode('utf-8')
    return REC_RE.findall(raw)


def family(p):
    if p.startswith('机器人在'):
        return 'grid'
    if p.startswith('有 '):
        return 'cont'
    if p.startswith('程序变量初始值'):
        return 'prog'
    return 'other'


def make_record(prompt, answer):
    return '<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s<|im_end|>\n' % (
        prompt, answer)
