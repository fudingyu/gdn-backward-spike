"""Offline replica of the CPU fused GDN backward (sliced 4-stage version) to isolate
where it diverges from finite differences. Mirrors the probe's inputs exactly."""
import numpy as np

S, Hq, H, T, B, K = 16, 2, 2, 2, 1, 1
S2 = S * S
HB = H * B
scale = 1.0 / np.sqrt(S)

def fill(n, a, b, phase):
    i = np.arange(n, dtype=np.float64)
    return a + b * np.sin(0.7 * i + phase)

q     = fill(S*Hq*T*B, 0.0, 0.4, 0.1).reshape(B, T, Hq, S)
k     = fill(S*Hq*T*B, 0.1, 0.4, 1.0).reshape(B, T, Hq, S)
v     = fill(S*H*T*B, -0.2, 0.6, 2.0).reshape(B, T, H, S)
g     = fill(1*H*T*B, -0.8, 0.3, 3.0).reshape(B, T, H, 1)
beta  = fill(1*H*T*B, 0.6, 0.2, 4.0).reshape(B, T, H, 1)
state = fill(S*S*H*B, 0.0, 0.2, 5.0).reshape(B, H, S, S)  # [b][h][j][i] where M=S^T
dO    = np.ones((B, T, H, S))  # grad w.r.t. attn part
gsnap = np.ones((B, H, K, S, S))  # grad w.r.t. snapshot slot

def alpha_of(gt):
    return np.exp(gt)

def forward():
    """returns attn output, per-token states (S_{-1..T-1}), vsum, delta"""
    attn = np.zeros((B, T, H, S))
    states = np.zeros((B, T+1, H, S, S))  # M[j][i]
    vsum = np.zeros((B, T, H, S))
    delta = np.zeros((B, T, H, S))
    for b in range(B):
        for h in range(H):
            M = state[b, h].copy()
            states[b, 0, h] = M
            for t in range(T):
                a = alpha_of(g[b, t, h, :])  # scalar case
                M = M * a
                vsum[b, t, h] = v[b, t, h] - M @ k[b, t, h]
                delta[b, t, h] = beta[b, t, h, 0] * vsum[b, t, h]
                M = M + np.outer(delta[b, t, h], k[b, t, h])
                attn[b, t, h] = scale * M @ q[b, t, h]
                states[b, t+1, h] = M
    return attn, states, vsum, delta

# ---------- reference backward: running dM, everything in one reverse loop ----------
def backward_running():
    dq = np.zeros_like(q); dk = np.zeros_like(k); dv = np.zeros_like(v)
    dg = np.zeros_like(g); dbeta = np.zeros_like(beta); dst = np.zeros_like(state)
    _, states, _, _ = forward()
    for b in range(B):
        for h in range(H):
            dM = np.zeros((S, S))
            for t in range(T-1, -1, -1):
                a = alpha_of(g[b, t, h, :])
                kv = k[b, t, h]
                vv = v[b, t, h]
                bv = beta[b, t, h, 0]
                Mp = states[b, t, h]
                # seed: snapshot grad of S_t (slot T-1-t) + out grad
                slot = T-1-t
                seed = np.zeros((S, S))
                if 0 <= slot < K:
                    seed += gsnap[b, h, slot]
                seed += scale * np.outer(dO[b, t, h], q[b, t, h])
                dM = dM + seed
                dd = dM @ kv
                vsumt = vv - (Mp * a) @ kv
                dq[b, t, h % Hq] += scale * states[b, t+1, h].T @ dO[b, t, h]
                dk[b, t, h % Hq] += dM.T @ (bv*vsumt) - bv * (Mp * a).T @ dd
                dv[b, t, h] += bv * dd
                dal = (dM - bv*np.outer(dd, kv)) * Mp
                dg[b, t, h, 0] += np.sum(dal * a)
                dbeta[b, t, h, 0] += dd @ vsumt
                dM = a * (dM - bv*np.outer(dd, kv))
            dst[b, h] += dM
    return dq, dk, dv, dg, dbeta, dst

# ---------- sliced version exactly as the C kernel ----------
def backward_sliced():
    dq = np.zeros_like(q); dk = np.zeros_like(k); dv = np.zeros_like(v)
    dg = np.zeros_like(g); dbeta = np.zeros_like(beta); dst = np.zeros_like(state)
    _, states, _, _ = forward()
    for b in range(B):
        for h in range(H):
            dS = np.zeros((T, S, S))
            vsums = np.zeros((T, S)); deltas = np.zeros((T, S)); dds = np.zeros((T, S))
            for t in range(T-1, -1, -1):
                a = alpha_of(g[b, t, h, :])
                kv = k[b, t, h]; bv = beta[b, t, h, 0]
                seed = np.zeros((S, S))
                slot = T-1-t
                if 0 <= slot < K:
                    seed += gsnap[b, h, slot]
                seed += scale * np.outer(dO[b, t, h], q[b, t, h])
                dS[t] = seed if t == T-1 else dS[t] + seed
                Mp = states[b, t, h]
                vsums[t] = v[b, t, h] - (Mp * a) @ kv
                deltas[t] = vsums[t] * bv
                dds[t] = dS[t] @ kv
                prev = a * (dS[t] - bv*np.outer(dds[t], kv))
                if t == 0:
                    dst[b, h] += prev
                else:
                    dS[t-1] = prev
            for t in range(T):
                a = alpha_of(g[b, t, h, :])
                kv = k[b, t, h]; bv = beta[b, t, h, 0]
                Mp = states[b, t, h]; Mt = states[b, t+1, h]
                dq[b, t, h % Hq] += scale * Mt.T @ dO[b, t, h]
                dk[b, t, h % Hq] += dS[t].T @ deltas[t] - bv * (Mp * a).T @ dds[t]
                dv[b, t, h] += bv * dds[t]
                dal = (dS[t] - bv*np.outer(dds[t], kv)) * Mp
                dg[b, t, h, 0] += np.sum(dal * a)
                dbeta[b, t, h, 0] += dds[t] @ vsums[t]
    return dq, dk, dv, dg, dbeta, dst

# ---------- finite differences of the true forward ----------
def loss():
    attn, states, _, _ = forward()
    # probe loss = sum over the whole GATED_DELTA_NET output (attn + snapshots)
    total = attn.sum()
    for b in range(B):
        for h in range(H):
            for t in range(T):
                total += states[b, t+1, h].sum() * (1.0 if (T-1-t) < K else 0.0)
    return total

def fd(tensor, idx, eps=1e-6):
    x0 = tensor[idx]
    tensor[idx] = x0 + eps; fp = loss()
    tensor[idx] = x0 - eps; fm = loss()
    tensor[idx] = x0
    return (fp - fm) / (2*eps)

run = backward_running()
sli = backward_sliced()
names = ['dq','dk','dv','dg','dbeta','dstate']
tensors = [q, k, v, g, beta, state]
for name, ref, cur, ten in zip(names, run, sli, tensors):
    e = np.abs(ref - cur).max()
    print(f"{name}: running vs sliced max|diff| = {e:.3e}")
print()
# FD on the first head/seq only, a few entries
dq_fd = [fd(q, (0, t, 0, i)) for t in range(T) for i in range(3)]
print("dq[0,:,0,0:3] fd :", np.round(dq_fd, 5))
print("dq[0,:,0,0:3] sli:", np.round(sli[0][0, :, 0, 0:3], 5))
print("dq[0,:,0,0:3] run:", np.round(run[0][0, :, 0, 0:3], 5))
dk_fd = [fd(k, (0, t, 0, i)) for t in range(T) for i in range(3)]
print("dk[0,:,0,0:3] fd :", np.round(dk_fd, 5))
print("dk[0,:,0,0:3] sli:", np.round(sli[1][0, :, 0, 0:3], 5))
print("dk[0,:,0,0:3] run:", np.round(run[1][0, :, 0, 0:3], 5))
