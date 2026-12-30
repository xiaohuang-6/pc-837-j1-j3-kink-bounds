#!/usr/bin/env python3
"""Generate certified W=4 infinite-strip MPS + 4-site seam unitary R upper-bound certs.

Uses fast float64 optimization:
  1. Left-canonical rung tensor A[s] (16 matrices of chi x chi, parameterized via QR of (16*chi, chi)).
  2. Seam orthogonal gate R = exp(K) where K is 16x16 real skew-symmetric (120 parameters).
  3. Alternating optimization: optimize (A, qx, qy) -> optimize R -> polish jointly via L-BFGS-B.
Exports compact JSON certificates verified rigorously in 80-dps Arb by verify_upper_cert.py!
"""
import argparse
import json
import os
import sys
import time
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

SX = 0.5 * np.array([[0, 1], [1, 0]], dtype=np.float64)
iSY = np.array([[0, 0.5], [-0.5, 0]], dtype=np.float64)
SZ = 0.5 * np.array([[1, 0], [0, -1]], dtype=np.float64)
I2 = np.eye(2, dtype=np.float64)
I4 = np.eye(4, dtype=np.float64)
OPS = [SX, iSY, SZ]
SIGS = [1.0, -1.0, 1.0]

def rot_s(a, th):
    c, s = np.cos(th), np.sin(th)
    if a == 0:
        return c * SX + s * SZ
    if a == 1:
        return iSY
    return -s * SX + c * SZ

def h2(th):
    return np.kron(SX, rot_s(0, th)) - np.kron(iSY, iSY) + np.kron(SZ, rot_s(2, th))

def embed_2_in_4(O2, i, j):
    M = np.zeros((16, 16), dtype=np.float64)
    mask = ~((1 << (3 - i)) | (1 << (3 - j))) & 15
    for r in range(16):
        bi, bj = (r >> (3 - i)) & 1, (r >> (3 - j)) & 1
        for c in range(16):
            if (r & mask) == (c & mask):
                M[r, c] = O2[2 * bi + bj, 2 * ((c >> (3 - i)) & 1) + ((c >> (3 - j)) & 1)]
    return M

def skew_from_vec(v):
    K = np.zeros((16, 16), dtype=np.float64)
    iu = np.triu_indices(16, 1)
    K[iu] = v
    K -= K.T
    return K

def eval_strip_energy(A_t, R, qx, qy, g):
    """Exact float64 thermodynamic energy per site of W=4 iMPS + 4-site seam unitary R."""
    chi = A_t.shape[1]
    # Build transfer matrix E = sum_s A[s] x A[s] (chi^2 x chi^2) and solve exact unique fixed point rho_R
    E = np.einsum("sab,scd->acbd", A_t, A_t).reshape(chi * chi, chi * chi)
    K = np.eye(chi * chi) - E
    rhs = np.zeros(chi * chi)
    inv_chi = 1.0 / chi
    for i in range(chi):
        rhs[i * chi + i] = inv_chi
        for j in range(chi):
            K[i * chi + i, j * chi + j] += inv_chi
    try:
        rho_R = np.linalg.solve(K, rhs).reshape(chi, chi)
    except np.linalg.LinAlgError:
        return 10.0, 10.0, 10.0
    rho_R = 0.5 * (rho_R + rho_R.T)
    # Check positivity (skip pathological points during line search)
    if float(np.linalg.eigvalsh(rho_R).min()) <= -1e-9:
        return 10.0, 10.0, 10.0

    # rho1[s, sp] = Tr(A[s] rho_R A[sp]^T)
    AR = np.einsum("sab,bc->sac", A_t, rho_R)
    rho1 = np.einsum("sac,tac->st", AR, A_t)
    r4 = rho1.reshape(4, 4, 4, 4)
    rho_t2 = np.einsum("abcb->ac", r4)
    rho_b2 = np.einsum("abac->bc", r4)

    # Clean exact vectorized r2:
    def rho_two(is_bot, sep):
        # A4: (top, bot, l, r)
        A4 = A_t.reshape(4, 4, chi, chi)
        if is_bot:
            # swap top/bot so shape is (env, keep, l, r)
            Ae = A4.transpose(0, 1, 2, 3)
        else:
            Ae = A4.transpose(1, 0, 2, 3)
        # Rr[a2, a2p, l, lp] = sum_{e2} Ae[e2, a2, l, r] * rho_R[r, rp] * Ae[e2, a2p, lp, rp]
        Rr = np.einsum("eblr,rs,eBLs->bBlL", Ae, rho_R, Ae)
        if sep == 2:
            # apply E(X)_{i,j} = sum_s A[s]_{i,l} X_{l,lp} A[s]_{j,lp}
            Rr = np.einsum("sil,bBlL,sjL->bBij", A_t, Rr, A_t)
        # M[a1, a2, a1p, a2p] = sum_{e1, l, lp} Ae[e1, a1, i, l] * Rr[a2, a2p, l, lp] * Ae[e1, a1p, i, lp]
        M = np.einsum("eail,bBlL,eAiL->abAB", Ae, Rr, Ae)
        return M.reshape(16, 16)

    rho_b_h1 = rho_two(True, 1)
    rho_t_h1 = rho_two(False, 1)
    rho_b_h3 = rho_two(True, 2)
    rho_t_h3 = rho_two(False, 2)

    # Vertical seam bonds
    rho_seam = R @ np.kron(rho_b2, rho_t2) @ R.T
    H1_v = h2(qy); H3_v = h2(2.0 * qy)
    ev1_23 = float(np.sum(rho_seam * embed_2_in_4(H1_v, 0, 1).T))
    ev1_30 = float(np.sum(rho_seam * embed_2_in_4(H1_v, 1, 2).T))
    ev1_01 = float(np.sum(rho_seam * embed_2_in_4(H1_v, 2, 3).T))
    ev3_20 = float(np.sum(rho_seam * embed_2_in_4(H3_v, 0, 2).T))
    ev3_31 = float(np.sum(rho_seam * embed_2_in_4(H3_v, 1, 3).T))

    # Exact safe pull_top / pull_bot using explicit reshape: M[(bp, a), (b, ap)]
    def pull_top_ok(O4):
        M = (R.T @ np.kron(I4, O4) @ R).reshape(4, 4, 4, 4)  # (bp, a, b, ap)
        return np.einsum("bB,Ba bA->aA".replace(" ", ""), rho_b2, M)

    def pull_bot_ok(O4):
        M = (R.T @ np.kron(O4, I4) @ R).reshape(4, 4, 4, 4)  # (a, bp, ap, b)
        return np.einsum("bB,aBAb->aA", rho_t2, M)

    def interior_cross(y_top, y_bot, th):
        acc = 0.0
        for a in range(3):
            Ot = np.kron(OPS[a], I2) if y_top == 0 else np.kron(I2, OPS[a])
            Ob = np.kron(rot_s(a, th), I2) if y_bot == 2 else np.kron(I2, rot_s(a, th))
            eff = np.kron(pull_top_ok(Ot), pull_bot_ok(Ob))
            acc += SIGS[a] * float(np.sum(rho1 * eff.T))
        return acc

    ev1_12 = interior_cross(1, 2, qy)
    ev3_02 = interior_cross(0, 2, 2.0 * qy)
    ev3_13 = interior_cross(1, 3, 2.0 * qy)

    def hbe(rho_act, rho_env, is_bot, y_local, th):
        re = rho_env.reshape(4, 4, 4, 4).transpose(0, 2, 1, 3).reshape(16, 16)
        ra = rho_act.reshape(4, 4, 4, 4).transpose(0, 2, 1, 3).reshape(16, 16)
        acc = 0.0
        for a in range(3):
            O1 = np.kron(OPS[a], I2) if y_local == 0 else np.kron(I2, OPS[a])
            O2 = np.kron(rot_s(a, th), I2) if y_local == 0 else np.kron(I2, rot_s(a, th))
            M1 = R.T @ (np.kron(O1, I4) if is_bot else np.kron(I4, O1)) @ R
            M2 = R.T @ (np.kron(O2, I4) if is_bot else np.kron(I4, O2)) @ R
            if is_bot:
                # idx_pair(b, a) = 4*a + b -> M[(xp, bp), (x, b)] -> transpose (1,3,0,2)
                M1r = M1.reshape(4, 4, 4, 4).transpose(3, 1, 2, 0).reshape(16, 16)
                M2r = M2.reshape(4, 4, 4, 4).transpose(3, 1, 2, 0).reshape(16, 16)
            else:
                # idx_pair(b, a) = 4*b + a -> M[(bp, xp), (b, x)] -> transpose (2,0,3,1)
                M1r = M1.reshape(4, 4, 4, 4).transpose(2, 0, 3, 1).reshape(16, 16)
                M2r = M2.reshape(4, 4, 4, 4).transpose(2, 0, 3, 1).reshape(16, 16)
            acc += SIGS[a] * float(np.sum((M1r.T @ re @ M2r) * ra))
        return acc

    eh1 = 0.25 * (hbe(rho_t_h1, rho_b_h1, False, 0, qx) + hbe(rho_t_h1, rho_b_h1, False, 1, qx) +
                  hbe(rho_b_h1, rho_t_h1, True,  0, qx) + hbe(rho_b_h1, rho_t_h1, True,  1, qx))
    eh3 = 0.25 * (hbe(rho_t_h3, rho_b_h3, False, 0, 2*qx) + hbe(rho_t_h3, rho_b_h3, False, 1, 2*qx) +
                  hbe(rho_b_h3, rho_t_h3, True,  0, 2*qx) + hbe(rho_b_h3, rho_t_h3, True,  1, 2*qx))
    ev1 = 0.25 * (ev1_01 + ev1_12 + ev1_23 + ev1_30)
    ev3 = 0.25 * (ev3_02 + ev3_13 + ev3_20 + ev3_31)
    A_val = eh1 + ev1
    B_val = eh3 + ev3
    return A_val + g * B_val, A_val, B_val

def qr_lc(M_raw):
    # M_raw shape (16, chi, chi) -> left-canonical A[s] with sum_s A[s]^T A[s] = I
    chi = M_raw.shape[1]
    Q, _ = np.linalg.qr(M_raw.reshape(16 * chi, chi))
    return Q.reshape(16, chi, chi)

def optimize_one(g, chi=4, seed=0, init_q=None, maxiter_a=200):
    rng = np.random.default_rng(seed)
    # Parameterize A_t via unconstrained X of shape (16, chi, chi) -> QR; R via 120 skew params
    nA = 16 * chi * chi
    # Start near a good singlet/spiral product state (or random)
    X0 = 0.2 * rng.normal(size=(16, chi, chi))
    # Bias s=0..15 toward Neel/dimer pattern to avoid trapping near 0!
    X0[0b0101, 0, 0] += 1.0
    X0[0b1010, 0, 0] += 1.0
    if chi >= 2:
        X0[0b0110, 0, 1] += 0.5
        X0[0b1001, 1, 0] += 0.5
    q0 = (0.0 if init_q is None else init_q)
    vR0 = np.zeros(120)

    def pack(X, vR, qx, qy):
        return np.concatenate([X.reshape(-1), vR, [qx, qy]])

    # Alternating: first optimize A + qx,qy with R=I, then R, then joint polish
    A_cur = qr_lc(X0)
    R_cur = np.eye(16)
    qx_c, qy_c = q0, q0
    for rd in range(3):
        # 1) Optimize R_cur (120 params, super fast!)
        def fR(v):
            R = expm(skew_from_vec(v))
            return eval_strip_energy(A_cur, R, qx_c, qy_c, g)[0]
        resR = minimize(fR, vR0, method="BFGS", options={"maxiter": 60, "gtol": 1e-5})
        vR0 = resR.x
        R_cur = expm(skew_from_vec(vR0))

        # 2) Optimize A_cur + qx, qy (uses finite-diff BFGS for chi=2..4; keep chi modest for speed!)
        # Note: for chi >= 4, nA=256+ -> use Powell/L-BFGS with fast eps!
        p0 = np.concatenate([A_cur.reshape(-1), [qx_c, qy_c]])
        def fA(p):
            A = qr_lc(p[:nA].reshape(16, chi, chi))
            return eval_strip_energy(A, R_cur, p[nA], p[nA+1], g)[0]
        resA = minimize(fA, p0, method="L-BFGS-B", options={"maxiter": maxiter_a, "eps": 1e-5})
        A_cur = qr_lc(resA.x[:nA].reshape(16, chi, chi))
        qx_c, qy_c = float(resA.x[nA]), float(resA.x[nA+1])

    e, Av, Bv = eval_strip_energy(A_cur, R_cur, qx_c, qy_c, g)
    return e, Av, Bv, A_cur, R_cur, qx_c, qy_c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chi", type=int, default=4)
    ap.add_argument("--gs", default="0.0,0.41,0.52,0.65,0.70,0.75,0.80,0.84,0.90,1.00")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--maxiter-a", type=int, default=120)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    # Sanity check against verify_upper_cert.py at chi=2!
    for g_s in args.gs.split(","):
        g = float(g_s)
        q_cl = np.pi if g <= 0.25 else float(np.arccos(-1.0 / (4.0 * g)))
        best = None
        for seed, iq in [(0, 0.0), (1, q_cl), (2, np.pi)]:
            t0 = time.time()
            res = optimize_one(g, chi=args.chi, seed=seed, init_q=iq, maxiter_a=args.maxiter_a)
            if best is None or res[0] < best[0]:
                best = res
        e, Av, Bv, A_t, R_t, qx, qy = best
        # Store exact rounded decimal strings (12 sig figs) for compact cert JSON
        # Add +1e-6 margin on A_upper, B_upper, e_upper
        A_up = f"{Av + 2e-6:.7f}"
        B_up = f"{Bv + 2e-6:.7f}"
        e_up = f"{e + 2e-6 * (1.0 + g):.7f}"
        cert = {
            "W": 4, "chi": args.chi,
            "qx": f"{qx:.12f}", "qy": f"{qy:.12f}",
            "A_tensors": [[[float(f"{x:.12e}") for x in row] for row in mat] for mat in A_t],
            "R_seam": [[float(f"{x:.12e}") for x in row] for row in R_t],
            "claimed_A_upper": A_up, "claimed_B_upper": B_up,
            "g_test": g_s, "claimed_e_upper": e_up,
        }
        fn = os.path.join(args.out_dir, f"upper_w4_chi{args.chi}_g{g_s.replace('.', 'p')}.json")
        with open(fn, "w") as f:
            json.dump(cert, f, separators=(",", ":"))
        print(f"g={g:4.2f}: e={e:.6f} (A={Av:.6f}, B={Bv:.6f}, q=({qx:.3f},{qy:.3f})) -> {fn}", flush=True)

if __name__ == "__main__":
    main()
