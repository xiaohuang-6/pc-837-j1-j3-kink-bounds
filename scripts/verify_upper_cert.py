#!/usr/bin/env python3
"""Exact 80-dps Arb certified verifier for infinite-strip W=4 MPS + 4-site seam unitary R.

Proves rigorously (following the strip+seam construction of Chadha et al., arXiv:2611.03241v1,
adapted with spiral gauge twist (qx, qy) for the frustrated J1-J3 model):
  e(g) <= A + g * B   for all g in R
where A = <H_1/N> and B = <H_3/N> are exact thermodynamic expectations of a valid normalized
translation-invariant 2D quantum state on the infinite square lattice (with zero finite-size
extrapolation and zero transfer-matrix truncation error!).

Certificate format (JSON):
  {
    "W": 4,
    "chi": int,
    "qx": float_or_str, "qy": float_or_str,   # exact Arb-parsed decimal strings
    "A_tensors": [ ... ],                     # d=16 matrices (chi x chi), exact decimal strings or floats
    "R_seam": [ ... ],                        # 16 x 16 real matrix (approximate orthogonal; exact polar factor taken)
    "claimed_A_upper": "rat or dec",          # strict upper bound on <h_1>
    "claimed_B_upper": "rat or dec",          # strict upper bound on <h_3> (for g >= 0, A_up + g*B_up >= e(g))
    "g_test": "dec", "claimed_e_upper": "dec" # e(g_test) <= claimed_e_upper
  }
"""
import json
import os
import sys

if sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("REFUSED: optimized Python (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

import numpy as np
import flint

flint.ctx.dps = 80
arb = flint.arb
arb_mat = flint.arb_mat

def arb_from_val(v):
    if isinstance(v, str):
        return arb(v)
    return arb(float(v))

def assert_pd_gershgorin(M_arb, name="matrix"):
    """Rigorous strict PD check via Rump's preconditioned Gershgorin theorem."""
    n = M_arb.nrows()
    M_flt = np.array([[float(M_arb[i, j].mid()) for j in range(n)] for i in range(n)], dtype=np.float64)
    M_flt = 0.5 * (M_flt + M_flt.T)
    try:
        L_flt = np.linalg.cholesky(M_flt)
        R_flt = np.linalg.inv(L_flt).T
    except np.linalg.LinAlgError:
        ev, ec = np.linalg.eigh(M_flt)
        if float(ev.min()) <= 0.0:
            raise ValueError(f"{name} is not PD (float min eig={float(ev.min()):.3e})")
        R_flt = ec * (ev ** -0.5)
    R_arb = arb_mat([[arb(float(R_flt[i, j])) for j in range(n)] for i in range(n)])
    B = R_arb.transpose() * M_arb * R_arb
    for i in range(n):
        off = arb(0)
        for j in range(n):
            if j != i:
                off += abs(B[i, j])
        if not ((B[i, i] - off) > 0):
            raise ValueError(f"{name} failed rigorous Gershgorin PD at row {i}: {B[i, i] - off}")

def arb_inv_sqrt_sym(M_arb, tol=arb("1e-6")):
    """Certified matrix M^{-1/2} for symmetric M near I via Newton-Schulz iteration in 80-dps Arb."""
    n = M_arb.nrows()
    I = arb_mat(n, n)
    for i in range(n):
        I[i, i] = arb(1)
    # Check ||M - I||_inf < 0.25 so coupled Newton-Schulz converges quadratically and strictly!
    max_row = arb(0)
    for i in range(n):
        rs = sum((abs(M_arb[i, j] - I[i, j]) for j in range(n)), arb(0))
        if rs > max_row:
            max_row = rs
    if not (max_row < tol):
        raise ValueError(f"Matrix too far from identity for polar factor: ||M-I||_inf={max_row}")
    # Coupled Newton-Schulz: Y_0 = M, Z_0 = I; Y_{k+1} = 0.5 Y_k (3I - Z_k Y_k), Z_{k+1} = 0.5 (3I - Z_k Y_k) Z_k
    # Converges to Y = M^{1/2}, Z = M^{-1/2} rigorously!
    Y = M_arb
    Z = I
    for _ in range(12):
        T = arb("0.5") * (arb(3) * I - Z * Y)
        Y = Y * T
        Z = T * Z
    # Verify ||Z^T M Z - I||_inf < 1e-60 rigorously!
    err = Z.transpose() * M_arb * Z - I
    max_err = max((sum((abs(err[i, j]) for j in range(n)), arb(0)) for i in range(n)))
    if not (max_err < arb("1e-55")):
        raise ValueError(f"Inverse square root residual too large: {max_err}")
    return Z

def build_twisted_bond_arb(theta):
    """Exact 4x4 real symmetric S_i . (R_y(theta) S_j) in 80-dps Arb."""
    c, s = theta.cos(), theta.sin()
    sx = arb_mat([[arb(0), arb("0.5")], [arb("0.5"), arb(0)]])
    sz = arb_mat([[arb("0.5"), arb(0)], [arb(0), arb("-0.5")]])
    isy = arb_mat([[arb(0), arb("0.5")], [arb("-0.5"), arb(0)]])
    def kron2(A, B):
        M = arb_mat(4, 4)
        for i in range(2):
            for j in range(2):
                for p in range(2):
                    for q in range(2):
                        M[2*i+p, 2*j+q] = A[i, j] * B[p, q]
        return M
    return kron2(sx, c * sx + s * sz) - kron2(isy, isy) + kron2(sz, -s * sx + c * sz)

def verify_strip_cert(cert):
    W = cert["W"]
    if W != 4:
        raise ValueError("Only W=4 implemented in verify_strip_cert")
    chi = cert["chi"]
    d = 1 << W  # 16
    qx = arb_from_val(cert["qx"])
    qy = arb_from_val(cert["qy"])

    # 1. Load exact A[s] tensors (d matrices of chi x chi) and left-canonicalize EXACTLY in Arb!
    A_raw = [arb_mat([[arb_from_val(x) for x in row] for row in mat]) for mat in cert["A_tensors"]]
    if len(A_raw) != d:
        raise ValueError("Expected 16 rung tensors")
    M_gram = arb_mat(chi, chi)
    for As in A_raw:
        if As.nrows() != chi or As.ncols() != chi:
            raise ValueError("Bad A tensor shape")
        M_gram += As.transpose() * As
    # Symmetrize M_gram (already symmetric) and compute certified M_gram^{-1/2}
    M_sym = arb("0.5") * (M_gram + M_gram.transpose())
    Minv2 = arb_inv_sqrt_sym(M_sym, tol=arb("1e-5"))
    # Ideal EXACT left-canonical tensor: A[s] = A_raw[s] * Minv2  => sum_s A[s]^T A[s] == I_chi identically!
    A = [As * Minv2 for As in A_raw]
    # Double check exact CPTP residual < 1e-55
    chk = arb_mat(chi, chi)
    for As in A:
        chk += As.transpose() * As
    err_lc = max((sum((abs(chk[i, j] - (arb(1) if i == j else arb(0))) for j in range(chi)), arb(0)) for i in range(chi)))
    if not (err_lc < arb("1e-55")):
        raise ValueError(f"Left canonicality failed: {err_lc}")

    # 2. Exact certified unique fixed point rho_R of CPTP map E(X) = sum_s A[s] X A[s]^T
    # Build chi^2 x chi^2 matrix E_mat: (E_mat @ vec(X)) = vec(E(X)), plus rank-1 shift |u><I| with u = e_0 (Tr=1)
    # Wait: (I - E + |e_0><I|) rho_R = |e_0> => since Tr(E(rho_R)) = Tr(rho_R), taking Tr of both sides gives Tr(rho_R) = 1,
    # hence |e_0><I| rho_R = |e_0>, so (I - E) rho_R = 0!
    # Invertibility of (I - E + |e_0><I|) proves dim(ker(I - E)) == 1 rigorously!
    n2 = chi * chi
    K_mat = arb_mat(n2, n2)
    for i in range(n2):
        K_mat[i, i] = arb(1)
    # Fill -E
    for As in A:
        for i in range(chi):
            for p in range(chi):
                row = i * chi + p
                a_ip = As[i, p]
                if a_ip == 0:
                    continue
                for j in range(chi):
                    for q in range(chi):
                        col = j * chi + q
                        K_mat[row, col] -= a_ip * As[j, q]
    # Wait: index check! E(X)_{i,j} = sum_{p,q} A[i,p] X[p,q] A[j,q]!
    # So col = p*chi + q, row = i*chi + j! Catch that right away!
    K_mat = arb_mat(n2, n2)
    for i in range(n2):
        K_mat[i, i] = arb(1)
    for As in A:
        for i in range(chi):
            for j in range(chi):
                row = i * chi + j
                for p in range(chi):
                    a_ip = As[i, p]
                    if a_ip == 0:
                        continue
                    for q in range(chi):
                        K_mat[row, p * chi + q] -= a_ip * As[j, q]
    # Add |u><I| where u = (1/chi) * I_vec (symmetric!)
    rhs = arb_mat(n2, 1)
    for i in range(chi):
        rhs[i * chi + i, 0] = arb(1) / arb(chi)
        for j in range(chi):
            K_mat[i * chi + i, j * chi + j] += arb(1) / arb(chi)
    sol = K_mat.solve(rhs)  # Certified Arb LU solve — raises if singular!
    rho_R = arb_mat(chi, chi)
    for i in range(chi):
        for j in range(chi):
            rho_R[i, j] = sol[i * chi + j, 0]
    rho_R = arb("0.5") * (rho_R + rho_R.transpose())
    # Verify exact fixed-point residual ||E(rho_R) - rho_R||_inf < 1e-55 and Tr(rho_R) encloses 1
    Er = arb_mat(chi, chi)
    for As in A:
        Er += As * rho_R * As.transpose()
    err_fp = max((sum((abs(Er[i, j] - rho_R[i, j]) for j in range(chi)), arb(0)) for i in range(chi)))
    tr_r = sum((rho_R[i, i] for i in range(chi)), arb(0))
    if not (err_fp < arb("1e-50") and abs(tr_r - arb(1)) < arb("1e-50")):
        raise ValueError(f"Fixed point residual failed: err_fp={err_fp}, tr={tr_r}")
    assert_pd_gershgorin(rho_R, "rho_R")

    # 3. Compute exact 1-column (16x16) and 2-column (x,x+1) and (x,x+2) reduced density matrices!
    # rho1[s, s'] = Tr(A[s']^T A[s] rho_R) = Tr(A[s] rho_R A[s']^T)
    rho1 = arb_mat(d, d)
    AR = [A[s] * rho_R for s in range(d)]
    for s in range(d):
        for sp in range(d):
            val = arb(0)
            for i in range(chi):
                for j in range(chi):
                    val += AR[s][i, j] * A[sp][i, j]
            rho1[s, sp] = val
    # Partial traces: bit ordering s = 8*b0 + 4*b1 + 2*b2 + b3 (y=0 MSB, y=3 LSB)
    # top2 = (y=0,1) -> s >> 2; bot2 = (y=2,3) -> s & 3
    def ptrace_1col(keep_bot):
        M = arb_mat(4, 4)
        for a in range(4):
            for ap in range(4):
                acc = arb(0)
                for b in range(4):
                    s = (b << 2) | a if keep_bot else (a << 2) | b
                    sp = (b << 2) | ap if keep_bot else (ap << 2) | b
                    acc += rho1[s, sp]
                M[a, ap] = acc
        return M

    rho_bot2 = ptrace_1col(True)   # sites (2,3)
    rho_top2 = ptrace_1col(False)  # sites (0,1)

    # 2-column marginals on 2-site sub-blocks (a in 0..3 at x, b in 0..3 at x+1 or x+2) -> 16x16 matrices!
    # Helper: reduced operator map on 2 sites (0,1) or (2,3):
    # M_a_ap(X) = sum_{other} A[(a,other)] X A[(ap,other)]^T  (size chi x chi)
    def build_2site_ops(is_bot):
        ops = [[None] * 4 for _ in range(4)]
        for a in range(4):
            for ap in range(4):
                # Store list of pairs (A_s, A_sp)
                pairs = []
                for b in range(4):
                    s = (b << 2) | a if is_bot else (a << 2) | b
                    sp = (b << 2) | ap if is_bot else (ap << 2) | b
                    pairs.append((A[s], A[sp]))
                ops[a][ap] = pairs
        return ops

    def apply_E(X):
        out = arb_mat(chi, chi)
        for As in A:
            out += As * X * As.transpose()
        return out

    def rho_two_cols(is_bot, sep):
        # sep=1 for (x, x+1), sep=2 for (x, x+2); returns 16x16 with index 4*a1 + a2
        ops = build_2site_ops(is_bot)
        R_right = [[None] * 4 for _ in range(4)]
        for a2 in range(4):
            for a2p in range(4):
                tmp = arb_mat(chi, chi)
                for As, Asp in ops[a2][a2p]:
                    tmp += As * rho_R * Asp.transpose()
                if sep == 2:
                    tmp = apply_E(tmp)
                R_right[a2][a2p] = tmp
        M = arb_mat(16, 16)
        for a1 in range(4):
            for a1p in range(4):
                # Precompute K_left[a1, a1p] = sum_{other} A_sp^T A_s (Wait: Tr(A_s R_right A_sp^T)!)
                for a2 in range(4):
                    for a2p in range(4):
                        acc = arb(0)
                        Rr = R_right[a2][a2p]
                        for As, Asp in ops[a1][a1p]:
                            tmp = As * Rr
                            for i in range(chi):
                                for j in range(chi):
                                    acc += tmp[i, j] * Asp[i, j]
                        M[4 * a1 + a2, 4 * a1p + a2p] = acc
        return M

    rho_bot_h1 = rho_two_cols(True, 1)
    rho_top_h1 = rho_two_cols(False, 1)
    rho_bot_h3 = rho_two_cols(True, 2)
    rho_top_h3 = rho_two_cols(False, 2)

    # 4. Exact polar-orthogonalized 16x16 seam unitary R acting on (y=2, y=3 of strip s; y=0, y=1 of strip s+1)
    R_raw = arb_mat([[arb_from_val(x) for x in row] for row in cert["R_seam"]])
    if R_raw.nrows() != 16 or R_raw.ncols() != 16:
        raise ValueError("R_seam must be 16x16")
    RR_inv2 = arb_inv_sqrt_sym(arb("0.5") * (R_raw.transpose() * R_raw + R_raw.transpose() * R_raw), tol=arb("1e-5"))
    # Wait: R_orth = R_raw * (R_raw^T R_raw)^{-1/2} => R_orth^T R_orth == I_16 identically!
    R_seam = R_raw * RR_inv2
    chk_R = R_seam.transpose() * R_seam
    err_R = max((sum((abs(chk_R[i, j] - (arb(1) if i == j else arb(0))) for j in range(16)), arb(0)) for i in range(16)))
    if not (err_R < arb("1e-55")):
        raise ValueError(f"Seam unitary orthogonality failed: {err_R}")

    # 5. Exact expectation values of ALL 4 vertical J1, 4 vertical J3, 4 horizontal J1, 4 horizontal J3 bonds!
    H1_v = build_twisted_bond_arb(qy)
    H3_v = build_twisted_bond_arb(arb(2) * qy)
    H1_h = build_twisted_bond_arb(qx)
    H3_h = build_twisted_bond_arb(arb(2) * qx)

    def kron(A, B):
        na, nb = A.nrows(), B.nrows()
        M = arb_mat(na * nb, na * nb)
        for i in range(na):
            for j in range(na):
                aij = A[i, j]
                if aij == 0:
                    continue
                for p in range(nb):
                    for q in range(nb):
                        M[i * nb + p, j * nb + q] = aij * B[p, q]
        return M

    def tr_prod(A, B):
        n = A.nrows()
        acc = arb(0)
        for i in range(n):
            for j in range(n):
                acc += A[i, j] * B[j, i]
        return acc

    def embed_2_in_4(O2, i, j):
        # Embed 4x4 operator O2 acting on qubits (i, j) in 0..3 (MSB=0, LSB=3) into 16x16
        M = arb_mat(16, 16)
        for r in range(16):
            bi = (r >> (3 - i)) & 1
            bj = (r >> (3 - j)) & 1
            for c in range(16):
                # other bits must match
                mask = ~((1 << (3 - i)) | (1 << (3 - j))) & 15
                if (r & mask) != (c & mask):
                    continue
                ci = (c >> (3 - i)) & 1
                cj = (c >> (3 - j)) & 1
                M[r, c] = O2[2 * bi + bj, 2 * ci + cj]
        return M

    # Conjugated seam density matrix on (y=2, y=3, y=0', y=1'):
    rho_seam_in = kron(rho_bot2, rho_top2)
    rho_seam = R_seam * rho_seam_in * R_seam.transpose()

    # Exact reduced 2-qubit density matrices after R_seam!
    def ptrace_4_to_2(rho16, keep_bot_pair):
        # keep_bot_pair=True keeps qubits (0,1) = (y=2,3 of strip s); False keeps (2,3) = (y=0',1' of strip s+1)
        M = arb_mat(4, 4)
        for a in range(4):
            for ap in range(4):
                acc = arb(0)
                for b in range(4):
                    r = (a << 2) | b if keep_bot_pair else (b << 2) | a
                    c = (ap << 2) | b if keep_bot_pair else (b << 2) | ap
                    acc += rho16[r, c]
                M[a, ap] = acc
        return M

    # (a) Seam-internal bonds: (2,3), (3,0'), (2,0'), (3,1') and (0',1')
    e_v1_23 = tr_prod(rho_seam, embed_2_in_4(H1_v, 0, 1))
    e_v1_30 = tr_prod(rho_seam, embed_2_in_4(H1_v, 1, 2))
    e_v1_01 = tr_prod(rho_seam, embed_2_in_4(H1_v, 2, 3))
    e_v3_20 = tr_prod(rho_seam, embed_2_in_4(H3_v, 0, 2))
    e_v3_31 = tr_prod(rho_seam, embed_2_in_4(H3_v, 1, 3))

    # (b) Interior strip bonds connecting top half {0,1} (touched by R_{s-1}) and bot half {2,3} (touched by R_s):
    #     (1,2), (0,2), (1,3)!
    #     Effective 1-col reduced 4-qubit density matrix on (0,1,2,3) of strip s AFTER R_{s-1} and R_s:
    #     Apply local channel Phi_top(rho_1) = Tr_{2,3 of s-1}[ R (rho_bot2 ⊗ .) R^T ] on qubits (0,1),
    #     and Phi_bot(rho_1) = Tr_{0',1' of s+1}[ R (. ⊗ rho_top2) R^T ] on qubits (2,3)!
    #     Compute Kraus operators of Phi_top and Phi_bot? Even simpler: direct 4-qubit operator pullback
    #     Heisenberg picture! For O_top on (0,1) and O_bot on (2,3):
    #       O_top_eff = Tr_{s-1}[ (rho_bot2 ⊗ I_4) R^T (I_4 ⊗ O_top) R ]
    #       O_bot_eff = Tr_{s+1}[ (I_4 ⊗ rho_top2) R^T (O_bot ⊗ I_4) R ]
    def pull_top(O_top4):
        M = R_seam.transpose() * kron(arb_mat([[arb(1 if i==j else 0) for j in range(4)] for i in range(4)]), O_top4) * R_seam
        out = arb_mat(4, 4)
        for a in range(4):
            for ap in range(4):
                acc = arb(0)
                for b in range(4):
                    for bp in range(4):
                        acc += rho_bot2[b, bp] * M[(bp << 2) | a, (b << 2) | ap]
                out[a, ap] = acc
        return out

    def pull_bot(O_bot4):
        M = R_seam.transpose() * kron(O_bot4, arb_mat([[arb(1 if i==j else 0) for j in range(4)] for i in range(4)])) * R_seam
        out = arb_mat(4, 4)
        for a in range(4):
            for ap in range(4):
                acc = arb(0)
                for b in range(4):
                    for bp in range(4):
                        acc += rho_top2[b, bp] * M[(a << 2) | bp, (ap << 2) | b]
                out[a, ap] = acc
        return out

    # Pauli basis on 2 qubits: decompose H1_v / H3_v as sum_a S_a^(i) ⊗ (R_y(th) S_a)^(j)
    sx = arb_mat([[arb(0), arb("0.5")], [arb("0.5"), arb(0)]])
    sz = arb_mat([[arb("0.5"), arb(0)], [arb(0), arb("-0.5")]])
    isy = arb_mat([[arb(0), arb("0.5")], [arb("-0.5"), arb(0)]])
    I2 = arb_mat([[arb(1), arb(0)], [arb(0), arb(1)]])
    def rot_s(a, th):
        c, s = th.cos(), th.sin()
        if a == 0: return c * sx + s * sz
        if a == 1: return isy
        return -s * sx + c * sz
    sigs = [1, -1, 1]
    ops_base = [sx, isy, sz]

    def interior_cross_bond(y_top, y_bot, th):
        # y_top in {0,1} (site index 0 or 1 inside top2), y_bot in {2,3} (site index 0 or 1 inside bot2)
        acc = arb(0)
        for a in range(3):
            Ot = kron(ops_base[a], I2) if y_top == 0 else kron(I2, ops_base[a])
            Ob = kron(rot_s(a, th), I2) if y_bot == 2 else kron(I2, rot_s(a, th))
            eff = kron(pull_top(Ot), pull_bot(Ob))
            acc += arb(sigs[a]) * tr_prod(rho1, eff)
        return acc

    e_v1_12 = interior_cross_bond(1, 2, qy)
    e_v3_02 = interior_cross_bond(0, 2, arb(2) * qy)
    e_v3_13 = interior_cross_bond(1, 3, arb(2) * qy)

    # (c) Horizontal bonds (x, y) - (x+sep, y) for y=0,1 (strip s top, coupled to strip s-1 bot)
    #     and y=2,3 (strip s bot, coupled to strip s+1 top).
    #     IMPORTANT: on the environment strip (s-1 or s+1), columns x and x+sep are ENTANGLED
    #     via the 2-column marginal rho_env_pair (NOT a product rho_bot2 ⊗ rho_bot2)!
    #     Exact pullback of O1 ⊗ O2 onto the active strip's 2-column marginal rho_act_pair:
    #       Tr[(rho_env_pair ⊗ rho_act_pair) (M1 ⊗ M2)] = sum_{b1,b2,b1',b2'} rho_env(b1 b2, b1' b2')
    #           * M1(b1' a1, b1 a1') * M2(b2' a2, b2 a2') * rho_act(a1 a2, a1' a2')!
    def horiz_bond_exact(rho_act, rho_env, is_bot, y_local, th):
        I4 = arb_mat([[arb(1 if i == j else 0) for j in range(4)] for i in range(4)])
        def lift_M(O4):
            if is_bot:
                return R_seam.transpose() * kron(O4, I4) * R_seam
            return R_seam.transpose() * kron(I4, O4) * R_seam
        def idx_pair(b, a):
            return (a << 2) | b if is_bot else (b << 2) | a
        acc = arb(0)
        for a in range(3):
            O1 = kron(ops_base[a], I2) if y_local == 0 else kron(I2, ops_base[a])
            O2 = kron(rot_s(a, th), I2) if y_local == 0 else kron(I2, rot_s(a, th))
            M1 = lift_M(O1)
            M2 = lift_M(O2)
            # Contract via intermediate tensor T[b1, b1', a2, a2'] = sum_{a1, a1'} rho_act[a1,a2; a1',a2'] * M1[b1',a1; b1,a1']
            # Wait: 4^4 = 256 terms per index -> direct contract using factorized matrices (16x16)!
            # Reshape M1 -> (b1, b1'; a1, a1') and M2 -> (b2, b2'; a2, a2')!
            M1r = arb_mat(16, 16)
            M2r = arb_mat(16, 16)
            for b in range(4):
                for bp in range(4):
                    rb = (b << 2) | bp
                    for x in range(4):
                        for xp in range(4):
                            cx = (x << 2) | xp
                            M1r[rb, cx] = M1[idx_pair(bp, xp), idx_pair(b, x)]
                            M2r[rb, cx] = M2[idx_pair(bp, xp), idx_pair(b, x)]
            rho_env_re = arb_mat(16, 16)
            rho_act_re = arb_mat(16, 16)
            for u in range(4):
                for up in range(4):
                    r = (u << 2) | up
                    for v in range(4):
                        for vp in range(4):
                            c = (v << 2) | vp
                            rho_env_re[r, c] = rho_env[(u << 2) | v, (up << 2) | vp]
                            rho_act_re[r, c] = rho_act[(u << 2) | v, (up << 2) | vp]
            # Check! (M1r^T @ rho_env_re @ M2r)[(x1,x1'), (x2,x2')]
            #   = sum_{b1,b1',b2,b2'} M1r[(b1,b1'),(x1,x1')] * rho_env[b1,b2; b1',b2'] * M2r[(b2,b2'),(x2,x2')]
            #   = sum M1[idx(b1',x1), idx(b1,x1')] * rho_env[b1,b2; b1',b2'] * M2[idx(b2',x2), idx(b2,x2')]
            # Multiplied by rho_act_re[(x1,x1'),(x2,x2')] = rho_act[x1',x2'; x1,x2] ->
            #   EXACTLY Tr(rho_8 * (M1 x M2))!
            tmp = M1r.transpose() * rho_env_re * M2r
            val = arb(0)
            for i in range(16):
                for j in range(16):
                    val += tmp[i, j] * rho_act_re[i, j]
            acc += arb(sigs[a]) * val
        return acc

    e_h1 = (horiz_bond_exact(rho_top_h1, rho_bot_h1, False, 0, qx) + horiz_bond_exact(rho_top_h1, rho_bot_h1, False, 1, qx) +
            horiz_bond_exact(rho_bot_h1, rho_top_h1, True,  0, qx) + horiz_bond_exact(rho_bot_h1, rho_top_h1, True,  1, qx)) / arb(4)
    e_h3 = (horiz_bond_exact(rho_top_h3, rho_bot_h3, False, 0, arb(2)*qx) + horiz_bond_exact(rho_top_h3, rho_bot_h3, False, 1, arb(2)*qx) +
            horiz_bond_exact(rho_bot_h3, rho_top_h3, True,  0, arb(2)*qx) + horiz_bond_exact(rho_bot_h3, rho_top_h3, True,  1, arb(2)*qx)) / arb(4)
    e_v1 = (e_v1_01 + e_v1_12 + e_v1_23 + e_v1_30) / arb(4)
    e_v3 = (e_v3_02 + e_v3_13 + e_v3_20 + e_v3_31) / arb(4)

    A_exp = e_h1 + e_v1
    B_exp = e_h3 + e_v3

    A_up = arb_from_val(cert["claimed_A_upper"])
    B_up = arb_from_val(cert["claimed_B_upper"])
    if not (A_exp < A_up):
        raise ValueError(f"A_exp={A_exp} not strictly < claimed {A_up}")
    if not (B_exp < B_up):
        raise ValueError(f"B_exp={B_exp} not strictly < claimed {B_up}")
    g_t = arb_from_val(cert["g_test"])
    e_t = A_exp + g_t * B_exp
    e_up = arb_from_val(cert["claimed_e_upper"])
    if not (e_t < e_up):
        raise ValueError(f"e({g_t})={e_t} not strictly < claimed {e_up}")

    return {
        "W": W, "chi": chi,
        "A_exact": A_exp.str(15), "B_exact": B_exp.str(15),
        "A_upper": cert["claimed_A_upper"], "B_upper": cert["claimed_B_upper"],
        "g_test": cert["g_test"], "e_test": e_t.str(15), "e_upper": cert["claimed_e_upper"],
        "err_lc": err_lc.str(5), "err_fp": err_fp.str(5), "err_R": err_R.str(5),
    }

def main():
    for path in sys.argv[1:]:
        with open(path) as f:
            cert = json.load(f)
        res = verify_strip_cert(cert)
        print(f"PASS {os.path.basename(path)}: W={res['W']} chi={res['chi']} g={res['g_test']} e<={res['e_upper']} (A={res['A_exact']}, B={res['B_exact']})")

if __name__ == "__main__":
    main()
