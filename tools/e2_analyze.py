import re, sys, glob

def parse(path):
    txt = open(path, "r", errors="replace").read().splitlines()
    c = None
    m = re.search(r"_c(\d+)\.log$", path)
    if m:
        c = int(m.group(1))
    epochs = []
    cur = None
    for ln in txt:
        me = re.search(r"I epoch (\d+) lr=", ln)
        if me:
            if cur:
                epochs.append(cur)
            cur = {"epoch": int(me.group(1)), "loss": None, "t": None, "batches": None}
            continue
        mt = re.search(r"train:.*data=(\d+)/(\d+).*loss=([0-9.]+).*t=(\d+):(\d+):(\d+)", ln)
        if mt and cur is not None:
            cur["batches"] = int(mt.group(2))
            cur["loss"] = float(mt.group(3))
            cur["t"] = int(mt.group(4))*3600 + int(mt.group(5))*60 + int(mt.group(6))
    if cur:
        epochs.append(cur)
    return c, epochs

rows = []
for p in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "e2_cpu_c*.log")):
    c, eps = parse(p)
    if not eps:
        continue
    # keep epochs with a time
    eps = [e for e in eps if e["t"]]
    if not eps:
        continue
    b = eps[-1]["batches"] or 0
    print(f"file {p}: c={c} epochs={[(e['epoch'], e['loss'], e['t']) for e in eps]}")
    for e in eps:
        if e["batches"]:
            tok_s = e["batches"] * c / e["t"]
            rows.append((c, e["epoch"], e["t"], e["batches"], tok_s, e["loss"]))
print()
print("c  epoch  sec  batches  tok/s  loss")
for r in rows:
    print(f"{r[0]:5d} {r[1]:4d} {r[2]:5d} {r[3]:6d} {r[4]:8.1f} {r[5]:.4f}")

# linear fit T = a + b*c on the last epoch of each c (batch time)
import statistics
pts = {}
for c, ep, t, b, tok_s, loss in rows:
    pts[c] = (t / b if b else None)
pts = {c: v for c, v in pts.items() if v}
print()
print("T_batch(c):", {c: round(v, 3) for c, v in pts.items()})
if len(pts) >= 2:
    xs = list(pts); ys = [pts[c] for c in xs]
    n = len(xs); mx = sum(xs)/n; my = sum(ys)/n
    den = sum((x-mx)**2 for x in xs)
    b1 = sum((x-mx)*(y-my) for x, y in zip(xs, ys))/den if den else 0
    b0 = my - b1*mx
    print(f"fit T_batch = {b0:.3f} + {b1*1000:.3f} ms/token * c")
