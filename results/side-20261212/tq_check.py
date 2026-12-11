# Numerical check of the three claims in the pasted TurboQuant text, d = 128 (Qwen2.5 head dim).
import numpy as np
rng = np.random.default_rng(0)
d, N = 128, 4096

def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(n)

R = hadamard(d) * rng.choice([-1, 1], d)[None, :]          # FWHT with random signs: orthogonal
# keys with outlier channels, like real K
K = rng.normal(size=(N, d)); K[:, :4] *= 12
q = rng.normal(size=d)

# claim 1: orthogonal invariance
print("1. |(Rq).(Rk) - q.k| max:", np.abs((K @ R.T) @ (R @ q) - K @ q).max())

# 3-bit Lloyd-Max-ish codebook for N(0,1) coordinates (rotation makes coordinates ~Gaussian)
C = np.array([-2.152, -1.344, -0.756, -0.245, 0.245, 0.756, 1.344, 2.152])
Kr = K @ R.T
norm = np.linalg.norm(Kr, axis=1, keepdims=True)
u = Kr / norm * np.sqrt(d)                                     # unit-variance coordinates
idx = np.abs(u[:, :, None] - C[None, None, :]).argmin(-1)      # 3-bit indices
Kq = C[idx] * norm / np.sqrt(d)                                # dequantized (for reference only)

# claim 2: LUT inner product == dequantize-then-dot, exactly
qr = R @ q
lut = qr[:, None] * C[None, :]                                 # d x 8 table, built once per query
s_lut = lut[np.arange(d)[None, :], idx].sum(1) * norm[:, 0] / np.sqrt(d)
print("2. |LUT - dequant dot| max:", np.abs(s_lut - Kq @ qr).max())
print("   3-bit MSE-only score error (rel rms):", np.sqrt(np.mean((Kq @ qr - K @ q) ** 2)) / np.sqrt(np.mean((K @ q) ** 2)))
print("   mean bias of 3-bit MSE-only scores / mean |score|:", np.mean(Kq @ qr - K @ q) / np.mean(np.abs(K @ q)))

# claim 3: QJL on the residual. Paper (Zandieh et al.): asymmetric, <q,r> ~ sqrt(pi/2)/m * |r| * <Sq, sign(Sr)>
# pasted text: symmetric, sqrt(pi/(2d)) * |r| * <sign(Sq), sign(Sr)>
m = d
res = Kr - Kq
rn = np.linalg.norm(res, axis=1)
true = res @ qr
asym, sym = [], []
for t in range(200):
    S = rng.normal(size=(m, d))
    sr = np.sign(res @ S.T)
    asym.append(np.sqrt(np.pi / 2) / m * rn * (sr @ (S @ qr)))
    sym.append(np.sqrt(np.pi / (2 * d)) * rn * (sr @ np.sign(S @ qr)))
asym, sym = np.mean(asym, 0), np.mean(sym, 0)
slope = lambda est: (est @ true) / (true @ true)
print("3. averaged over 200 sketches, regression slope est vs true <q,r> (1.0 = unbiased):")
print("   asymmetric (paper):", round(slope(asym), 3), " symmetric sign.sign (pasted):", round(slope(sym), 3))
print("   |q| =", round(np.linalg.norm(qr), 2), "-> symmetric form loses |q| entirely; it estimates |r|*cos-ish, not <q,r>")
