import sys
from gguf import GGUFReader

path = sys.argv[1]
r = GGUFReader(path)

keys = [k for k in r.fields if "qwen" in k.lower() or k in ("general.architecture",)]
for k in sorted(keys):
    f = r.fields[k]
    try:
        val = f.contents()
    except Exception as e:
        val = f"<{e}>"
    s = str(val)
    if len(s) > 200:
        s = s[:200] + "..."
    print(f"KV {k} = {s}")

print()
# per-layer tensor kinds
import re
kinds = {}
for t in r.tensors:
    m = re.match(r"blk\.(\d+)\.(.*)", t.name)
    if m:
        il = int(m.group(1))
        nm = m.group(2)
        if nm.startswith("ssm_"):
            kind = "gdn"
        elif nm.startswith(("attn_", "attn_q", "attn_k", "attn_v", "attn_o")):
            kind = "attn"
        else:
            kind = "other"
        kinds.setdefault(il, {}).setdefault(kind, set()).add(nm.split(".")[0])
for il in sorted(kinds):
    seen = {}
    for kind, names in kinds[il].items():
        seen[kind] = sorted(names)
    print(f"blk.{il}: {seen}")
