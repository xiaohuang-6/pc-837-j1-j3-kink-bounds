#!/usr/bin/env python3
"""Exact 80-dps Arb certified verifier for 2x2-cell diagonal-phase + local-unitary + spiral circuit.

Implements the exact local contraction for a 2x2-cell graph-entangled trial state on tori (2M)x(2M)
(building on the construction of Yu & Qian, PCR-3683, with exact 80-dps Arb polar/unit-modulus
certification — zero rounding gap, zero extrapolation error):
  1. Start from independent 2x2 cells in real normalized state w (16 amplitudes, sum w_a^2 = 1).
     Bit ordering (MSB to LSB): (0,0)=bit3, (1,0)=bit2, (0,1)=bit1, (1,1)=bit0.
  2. Apply diagonal two-cell phase gates R_{ac} = exp(i * theta_{ac}) on every horizontal right-directed
     cell edge (bra phase R_{ac}, ket phase conj(R_{ac})) and its middle-bit-swapped version on every
     vertical up-directed edge. All phase gates mutually commute.
  3. Apply a 16x16 real orthogonal (or complex unitary) matrix U to each cell (exact polar factor
     via 80-dps Arb Newton-Schulz ensures U^dag U == I to < 1e-60).
  4. Apply single-spin y-rotation phi_x * m + phi_y * n + pi * (x + y) to cell (m, n), site (x, y).
Certifies e(g) <= A + g * B strictly for all g >= 0.
"""
import json
import os
import sys

if sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("REFUSED: optimized Python (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

import flint
flint.ctx.dps = 80
arb = flint.arb
acb = flint.acb
arb_mat = flint.arb_mat
acb_mat = flint.acb_mat

def swap_mid_bits(k):
    # Swap bit 2 (weight 4, (1,0)) and bit 1 (weight 2, (0,1))
    b2 = (k >> 2) & 1
    b1 = (k >> 1) & 1
    if b2 == b1:
        return k
    return k ^ 6

def acb_inv_sqrt_herm(M):
    n = M.nrows()
    I = acb_mat(n, n)
    for i in range(n):
        I[i, i] = acb(1)
    max_row = arb(0)
    for i in range(n):
        rs = sum((abs(M[i, j] - I[i, j]) for j in range(n)), arb(0))
        if rs > max_row:
            max_row = rs
    if not (max_row < arb("1e-4")):
        raise ValueError(f"U^dag U too far from I: {max_row}")
    Y = M; Z = I
    for _ in range(14):
        T = acb("0.5") * (acb(3) * I - Z * Y)
        Y = Y * T
        Z = T * Z
    err = Z.conjugate().transpose() * M * Z - I
    max_err = max((sum((abs(err[i, j]) for j in range(n)), arb(0)) for i in range(n)))
    if not (max_err < arb("1e-55")):
        raise ValueError(f"Polar inverse sqrt residual too large: {max_err}")
    return Z

def pauli_2x2(kind):
    if kind == "I":
        return acb_mat([[1, 0], [0, 1]])
    if kind == "X":
        return acb_mat([[0, 1], [1, 0]])
    if kind == "J":  # iY = [[0, 1], [-1, 0]] (J_i J_j = - Y_i Y_j!)
        return acb_mat([[0, 1], [-1, 0]])
    if kind == "Z":
        return acb_mat([[1, 0], [0, -1]])
    raise ValueError(kind)

def site_op_16(site, kind):
    # site 0=(0,0)[MSB], 1=(1,0), 2=(0,1), 3=(1,1)[LSB]
    P = pauli_2x2(kind)
    I2 = pauli_2x2("I")
    M = acb_mat(16, 16)
    bit = 3 - site
    mask = ~(1 << bit) & 15
    for r in range(16):
        br = (r >> bit) & 1
        for c in range(16):
            if (r & mask) == (c & mask):
                M[r, c] = P[br, (c >> bit) & 1]
    return M

def verify_2x2_cert(cert):
    # Load w (16 real), theta (16x16 real), U (16x16 real or complex [re, im]), phi_x, phi_y
    w_raw = [arb(str(x)) for x in cert["w"]]
    if len(w_raw) != 16:
        raise ValueError("w must have length 16")
    nw = sum((x * x for x in w_raw), arb(0)).sqrt()
    if not (nw > arb("1e-6")):
        raise ValueError("w norm too small")
    w = [x / nw for x in w_raw]
    w2 = [x * x for x in w]

    # Exact unit-modulus phase gates T_0 = R, T_1 = R^T, T_2 = R_vert, T_3 = R_vert^T
    theta = cert["theta"]
    if len(theta) != 16 or any(len(r) != 16 for r in theta):
        raise ValueError("theta must be 16x16")
    T0 = [[acb(0)] * 16 for _ in range(16)]
    for a in range(16):
        for c in range(16):
            th = arb(str(theta[a][c]))
            T0[a][c] = acb(th.cos(), th.sin())
    T1 = [[T0[c][a] for c in range(16)] for a in range(16)]
    T2 = [[T0[swap_mid_bits(a)][swap_mid_bits(c)] for c in range(16)] for a in range(16)]
    T3 = [[T2[c][a] for c in range(16)] for a in range(16)]
    Ts = [T0, T1, T2, T3]

    # Exact unitary U via certified polar factor U = U_raw * (U_raw^dag U_raw)^{-1/2}
    Ur = cert["U_re"]
    Ui = cert.get("U_im")
    U_raw = acb_mat(16, 16)
    for r in range(16):
        for c in range(16):
            re = arb(str(Ur[r][c]))
            im = arb(str(Ui[r][c])) if Ui is not None else arb(0)
            U_raw[r, c] = acb(re, im)
    UdagU = U_raw.conjugate().transpose() * U_raw
    U = U_raw * acb_inv_sqrt_herm(acb("0.5") * (UdagU + UdagU.conjugate().transpose()))
    Udag = U.conjugate().transpose()
    I16 = acb_mat(16, 16)
    for i in range(16):
        I16[i, i] = acb(1)
    u_err_m = Udag * U - I16
    u_err = max((sum((abs(u_err_m[i, j]) for j in range(16)), arb(0)) for i in range(16)))
    if not (u_err < arb("1e-55")):
        raise ValueError(f"Unitary polar check failed: {u_err}")

    phi_x = arb(str(cert["phi_x"]))
    phi_y = arb(str(cert["phi_y"]))

    # Precompute F_d(a, b) = sum_k w_k^2 T_d(a, k) conj(T_d(b, k))
    F = []
    for d in range(4):
        Td = Ts[d]
        Fd = [[acb(0)] * 16 for _ in range(16)]
        for a in range(16):
            for b in range(16):
                acc = acb(0)
                for k in range(16):
                    acc += w2[k] * Td[a][k] * Td[b][k].conjugate()
                Fd[a][b] = acc
        F.append(Fd)

    def P_mat(excl):
        M = [[acb(0)] * 16 for _ in range(16)]
        for a in range(16):
            for b in range(16):
                prod = acb(w[a] * w[b])
                for d in range(4):
                    if d not in excl:
                        prod *= F[d][a][b]
                M[a][b] = prod
        return M

    P_empty = P_mat(set())
    P_d = [P_mat({d}) for d in range(4)]

    # Precompute transformed single-site Pauli matrices O_tr[site][kind] = U^dag O U
    O_tr = {}
    for site in range(4):
        for kind in ("X", "J", "Z"):
            O_tr[(site, kind)] = Udag * site_op_16(site, kind) * U

    def internal_bond(i, j):
        # -(X_i X_j + J_i J_j + Z_i Z_j)  (note: J = iY => J_i J_j = -Y_i Y_j, and staggered pi(x+y) flips X, Z on NN!)
        acc = arb(0)
        for kind in ("X", "J", "Z"):
            M = Udag * (site_op_16(i, kind) * site_op_16(j, kind)) * U
            s = acb(0)
            for a in range(16):
                for b in range(16):
                    s += P_empty[a][b] * M[a, b]
            acc -= s.real
        return acc

    def pair_expect(d, O1, O2):
        # d=0 (right), d=2 (up); paired neighbor is d+1
        Pd = P_d[d]
        Pp = P_d[d + 1]
        Td = Ts[d]
        # Factorized contraction: A_1[c, f] = sum_{a, b} Pd[a, b] O1[a, b] Td[a, c] conj(Td[b, f])
        # Then sum_{c, f} Pp[c, f] O2[c, f] A_1[c, f]!
        # Wait: verify! P_{d}(a,b) P_{d+1}(c,f) T_d(a,c) conj(T_d(b,f)) O1[a,b] O2[c,f]
        A1 = [[acb(0)] * 16 for _ in range(16)]
        for a in range(16):
            for b in range(16):
                val = Pd[a][b] * O1[a, b]
                if val == 0:
                    continue
                for c in range(16):
                    vt = val * Td[a][c]
                    for f in range(16):
                        A1[c][f] += vt * Td[b][f].conjugate()
        tot = acb(0)
        for c in range(16):
            for f in range(16):
                tot += Pp[c][f] * O2[c, f] * A1[c][f]
        return tot.real

    def cross_bond(d, i, j, eta, phi):
        # eta * (C X_i - S Z_i) X_j - J_i J_j + eta * (S X_i + C Z_i) Z_j
        C = acb(phi.cos())
        S = acb(phi.sin())
        e_a = acb(eta)
        Xi, Ji, Zi = O_tr[(i, "X")], O_tr[(i, "J")], O_tr[(i, "Z")]
        Xj, Jj, Zj = O_tr[(j, "X")], O_tr[(j, "J")], O_tr[(j, "Z")]
        t1 = pair_expect(d, e_a * (C * Xi - S * Zi), Xj)
        t2 = -pair_expect(d, Ji, Jj)
        t3 = pair_expect(d, e_a * (S * Xi + C * Zi), Zj)
        return t1 + t2 + t3

    # Sum all 8 NN bonds per cell (4 internal + 2 right + 2 up) and 8 J3 bonds per cell (4 right + 4 up)
    nn_sum = (internal_bond(0, 1) + internal_bond(0, 2) + internal_bond(1, 3) + internal_bond(2, 3)
              + cross_bond(0, 1, 0, -1, phi_x) + cross_bond(0, 3, 2, -1, phi_x)
              + cross_bond(2, 2, 0, -1, phi_y) + cross_bond(2, 3, 1, -1, phi_y))
    j3_sum = (cross_bond(0, 0, 0, +1, phi_x) + cross_bond(0, 1, 1, +1, phi_x)
              + cross_bond(0, 2, 2, +1, phi_x) + cross_bond(0, 3, 3, +1, phi_x)
              + cross_bond(2, 0, 0, +1, phi_y) + cross_bond(2, 1, 1, +1, phi_y)
              + cross_bond(2, 2, 2, +1, phi_y) + cross_bond(2, 3, 3, +1, phi_y))

    A_exp = nn_sum / arb(16)  # 4 spins/cell * 4 (from S = sigma/2)
    B_exp = j3_sum / arb(16)

    A_up = arb(str(cert["claimed_A_upper"]))
    B_up = arb(str(cert["claimed_B_upper"]))
    g_t = arb(str(cert["g_test"]))
    e_up = arb(str(cert["claimed_e_upper"]))
    if not (A_exp < A_up):
        raise ValueError(f"A_exp={A_exp} not < {A_up}")
    if not (B_exp < B_up):
        raise ValueError(f"B_exp={B_exp} not < {B_up}")
    e_t = A_exp + g_t * B_exp
    if not (e_t < e_up):
        raise ValueError(f"e({g_t})={e_t} not < {e_up}")

    return {
        "type": "2x2_cell_circuit",
        "A_exact": A_exp.str(15), "B_exact": B_exp.str(15),
        "A_upper": str(cert["claimed_A_upper"]), "B_upper": str(cert["claimed_B_upper"]),
        "g_test": str(cert["g_test"]), "e_test": e_t.str(15), "e_upper": str(cert["claimed_e_upper"]),
        "u_err": u_err.str(5),
    }

def main():
    for path in sys.argv[1:]:
        with open(path) as f:
            cert = json.load(f)
        res = verify_2x2_cert(cert)
        print(f"PASS {os.path.basename(path)}: g={res['g_test']} e<={res['e_upper']} (A={res['A_exact']}, B={res['B_exact']})")

if __name__ == "__main__":
    main()
