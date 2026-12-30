#!/usr/bin/env python3
"""Exact integer-arithmetic verifier for SU(2) x D4 x T translation-invariant NPA-SOS certificates.

Proves rigorously on all sufficiently large even L x L tori (and hence in the thermodynamic limit):
  e(t) > -c_t
from a compressed integer factor witness Q = sum_g sum_j <(sum_u (F_{g,uj}/N) P_{g,u})^dag (...)> >= 0.
Zero semidefinite solver, zero floating-point tolerance, and zero representability conjectures enter verification:
only exact integer coefficient expansion of Q - (A_L + t B_L) = C + sum_nu r_nu m_nu and |m_nu| <= 1.
"""
import base64
import json
import os
import struct
import sys
import zlib
from fractions import Fraction

if sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("REFUSED: optimized Python (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import npa_basis as nb

# Cache built group structures per (scalar_d_max, scalar_dd_q_max, vec_spec) within a single process
_GROUP_CACHE = {}

def decode_factor(b85_str, rows, cols):
    raw = zlib.decompress(base64.b85decode(b85_str.encode("ascii")))
    expected_bytes = rows * cols * 8
    if len(raw) != expected_bytes:
        raise ValueError(f"Factor byte length mismatch: {len(raw)} != {expected_bytes}")
    vals = struct.unpack(f"<{rows * cols}q", raw)
    return [list(vals[r * cols:(r + 1) * cols]) for r in range(rows)]

def encode_factor(mat_int):
    rows = len(mat_int)
    cols = len(mat_int[0]) if rows else 0
    flat = [int(x) for row in mat_int for x in row]
    raw = struct.pack(f"<{rows * cols}q", *flat)
    return base64.b85encode(zlib.compress(raw, level=9)).decode("ascii")

def get_groups(sc_d, sc_dd_q, vec_spec):
    key = (sc_d, sc_dd_q, tuple(vec_spec))
    if key not in _GROUP_CACHE:
        _GROUP_CACHE[key] = nb.build_operators(sc_d, sc_dd_q, tuple(vec_spec))
    return _GROUP_CACHE[key]

def verify_npa_cert(cert, cached_gram=None):
    """Verify exact integer NPA-SOS certificate. Raises ValueError on ANY defect."""
    sc_d = cert["scalar_d_max"]
    sc_dd_q = cert["scalar_dd_q_max"]
    vec_spec = tuple(cert["vec_spec"])
    denom = cert["denom"]
    if not (isinstance(denom, int) and denom > 0):
        raise ValueError("Invalid denom")
    t_frac = Fraction(cert["t_num"], cert["t_den"])
    c_claim = Fraction(cert["bound_num"], cert["bound_den"])  # e(t) > c_claim (negative number)

    groups = get_groups(sc_d, sc_dd_q, vec_spec)
    factors_meta = cert["factors"]
    if len(factors_meta) != len(groups):
        raise ValueError(f"Group count mismatch: {len(factors_meta)} != {len(groups)}")

    # Accumulate exact integer coefficients in units of denom^2 * t_den (so EVERYTHING is exact Python int!)
    D2 = denom * denom
    t_num, t_den = t_frac.numerator, t_frac.denominator
    scale = D2 * t_den

    # Compute exact Gram entries X_g = F_g F_g^T (integer!) and sum over moments
    mom_acc = {}  # moment_key -> exact int (divided by `scale` at end)
    for g_idx, (grp, fm) in enumerate(zip(groups, factors_meta)):
        n_rows = len(grp)
        if fm["rows"] != n_rows:
            raise ValueError(f"Group {g_idx} row count mismatch: {fm['rows']} != {n_rows}")
        n_cols = fm["cols"]
        if not (isinstance(n_cols, int) and 0 <= n_cols <= n_rows):
            raise ValueError(f"Group {g_idx} invalid cols: {n_cols}")
        if n_cols == 0:
            continue
        F = decode_factor(fm["data_b85"], n_rows, n_cols)
        # Compute integer X = F F^T (exact Python ints, never overflows!)
        # Only accumulate pairs (u <= v) where dot product X[u][v] != 0
        # Factor 2 for u < v since Re<P_u^dag P_v> is symmetric!
        for u in range(n_rows):
            fu = F[u]
            rep_u, m_u, _ = grp[u]
            for v in range(u, n_rows):
                fv = F[v]
                xuv = sum(a * b for a, b in zip(fu, fv))
                if xuv == 0:
                    continue
                if u != v:
                    xuv *= 2
                w_int = xuv * t_den
                if cached_gram is not None:
                    entries = cached_gram[g_idx][(u, v)]
                else:
                    _, _, terms_v = grp[v]
                    entries = nb.gram_entry_moments(rep_u, m_u, terms_v)
                for mk, mc in entries.items():
                    nv = mom_acc.get(mk, 0) + w_int * mc
                    if nv == 0:
                        mom_acc.pop(mk, None)
                    else:
                        mom_acc[mk] = nv

    # Subtract exact energy operator A_L + t B_L = (3/2) * (m_1 + t * m_2)
    # where m_j = <X_0 X_{(j,0)}> has pairing key (0, (((0, 0), (j, 0)),))!
    # Check: 2 forward bonds * 3 axes * (1/4) = 3/2!
    # Check: canon_pairing([((0,0),(j,0))]) == (((0,0),(j,0)),)
    k_m1 = (0, nb.canon_pairing((((0, 0), (1, 0)),)))
    k_m2 = (0, nb.canon_pairing((((0, 0), (2, 0)),)))
    # (3/2) * scale = 3 * D2 * t_den // 2 (require D2 even, guaranteed for denom=10^12!)
    if (3 * D2 * t_den) % 2 != 0 or (3 * D2 * t_num) % 2 != 0:
        raise ValueError("denom^2 not divisible by 2")
    sub_m1 = (3 * D2 * t_den) // 2
    sub_m2 = (3 * D2 * t_num) // 2
    mom_acc[k_m1] = mom_acc.get(k_m1, 0) - sub_m1
    mom_acc[k_m2] = mom_acc.get(k_m2, 0) - sub_m2

    # Separate constant C (key == ()) and residual l1 sum (all other keys, each |m_nu| <= 1!)
    C_int = mom_acc.pop((), 0)
    res_l1_int = sum(abs(v) for v in mom_acc.values())

    # Certified exact rational lower bound: e(t) >= -(C + res_l1) / scale
    lb_exact = Fraction(-(C_int + res_l1_int), scale)
    if not (lb_exact > c_claim):
        raise ValueError(f"Certificate too weak: exact lb={float(lb_exact):.10f} not strictly > claimed {float(c_claim):.10f} (C={C_int/scale:.9f}, res={res_l1_int/scale:.9f})")

    return {
        "spec": [sc_d, sc_dd_q, list(vec_spec)],
        "rows": [len(g) for g in groups],
        "cols": [fm["cols"] for fm in factors_meta],
        "t": str(t_frac),
        "C_upper": round(float(Fraction(C_int, scale)) + 1e-9, 9),
        "residual_l1_upper": round(float(Fraction(res_l1_int, scale)) + 1e-9, 9),
        "lb_exact_float": float(lb_exact),
        "claimed_lower_bound": str(c_claim),
        "claimed_lower_float": float(c_claim),
        "n_nonzero_moments": len(mom_acc),
        "strict_verified": True,
    }

def main():
    if len(sys.argv) < 2:
        sys.stderr.write("Usage: verify_npa_cert.py <npa_cert.json> [...]\n")
        sys.exit(2)
    for path in sys.argv[1:]:
        with open(path) as f:
            cert = json.load(f)
        res = verify_npa_cert(cert)
        print(f"PASS {os.path.basename(path)}: t={res['t']} e>{res['claimed_lower_bound']} ({res['claimed_lower_float']:.6f}) [C={res['C_upper']:.7f}, res={res['residual_l1_upper']:.7f}, rows={res['rows']}, cols={res['cols']}]")

if __name__ == "__main__":
    main()
