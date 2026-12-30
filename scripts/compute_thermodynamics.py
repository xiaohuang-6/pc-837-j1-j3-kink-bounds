#!/usr/bin/env python3
"""Theorem 3: Exact 80-dps Arb & exact rational thermodynamic slope, kink, variation, and correlation bounds.

Verifies EVERY certificate in certs/ from scratch (zero caching, zero hardcoded booleans):
  - Lower bounds: certs/npa_*.json (exact integer SU(2)xD4xT NPA-SOS, verify_npa_cert.py)
                  and/or certs/lower_*.json (exact SU(2) patch-RDM, verify_lower_cert.py)
  - Upper bounds: certs/upper2x2_*.json (80-dps Arb 2x2-cell circuit, verify_upper_2x2.py)
                  and/or certs/upper_w4_*.json (80-dps Arb W=4 strip+seam MPS, verify_upper_cert.py)
Automatically takes the sharpest certified envelope at every coupling g and exports:
  - data/certified_bounds.json
  - data/crosscheck_inputs.txt (for zero-dependency ISO C++17 cross-check)
"""
import glob
import json
import os
import sys
from fractions import Fraction

if sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("REFUSED: optimized Python (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

import flint
flint.ctx.dps = 80
arb = flint.arb

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import verify_lower_cert as vlc
import verify_npa_cert as vnc
import verify_upper_cert as vuc
import verify_upper_2x2 as vu2

_GC_GRPS = None

def _gc_worker(args):
    import npa_basis as nb
    g_idx, u_list = args
    grp = _GC_GRPS[g_idx]
    n = len(grp)
    res = []
    for u in u_list:
        rep_u, m_u, _ = grp[u]
        for v in range(u, n):
            _, _, tv = grp[v]
            res.append((u, v, nb.gram_entry_moments(rep_u, m_u, tv)))
    return g_idx, res

def round_up_6(f):
    n = (f.numerator * 10**6) // f.denominator + 1
    return Fraction(n, 10**6)

def round_dn_6(f):
    n = (f.numerator * 10**6 - 1) // f.denominator
    if Fraction(n, 10**6) >= f:
        n -= 1
    return Fraction(n, 10**6)

def main():
    root = os.path.dirname(SCRIPT_DIR)
    certs_dir = os.path.join(root, "certs")

    # Cache NPA Gram entries per spec inside this run (parallelized deterministically!)
    import multiprocessing as mp
    gram_cache_by_spec = {}
    def get_cached_gram(cert):
        import npa_basis as nb
        spec = (cert["scalar_d_max"], cert["scalar_dd_q_max"], tuple(cert["vec_spec"]))
        if spec not in gram_cache_by_spec:
            grps = vnc.get_groups(*spec)
            # Small specs run inline; large specs (sum n > 700) use fork pool for ~8x speedup
            total_pairs = sum(len(g) * (len(g) + 1) // 2 for g in grps)
            if total_pairs > 50000 and hasattr(os, "fork"):
                workers = min(8, os.cpu_count() or 1)
                global _GC_GRPS
                _GC_GRPS = grps
                tasks = [(gi, [u for u in range(len(grps[gi])) if u % workers == w])
                         for gi in range(len(grps)) for w in range(workers)]
                ctx = mp.get_context("fork")
                with ctx.Pool(processes=workers) as pool:
                    parts = pool.map(_gc_worker, tasks)
                cg = [{} for _ in grps]
                for gi, items in parts:
                    for u, v, ent in items:
                        cg[gi][(u, v)] = ent
            else:
                cg = []
                for grp in grps:
                    n = len(grp)
                    d = {}
                    for u in range(n):
                        rep_u, m_u, _ = grp[u]
                        for v in range(u, n):
                            _, _, tv = grp[v]
                            d[(u, v)] = nb.gram_entry_moments(rep_u, m_u, tv)
                    cg.append(d)
            gram_cache_by_spec[spec] = cg
        return gram_cache_by_spec[spec]

    lows = []  # (t_frac, c_frac, basename, kind, res)
    for p in sorted(glob.glob(os.path.join(certs_dir, "npa_*.json"))):
        with open(p) as f:
            cert = json.load(f)
        res = vnc.verify_npa_cert(cert, cached_gram=get_cached_gram(cert))
        t_f = Fraction(cert["t_num"], cert["t_den"])
        c_f = Fraction(cert["bound_num"], cert["bound_den"])
        lows.append((t_f, c_f, os.path.basename(p), "npa_sos", res))
        print(f"[LOW/NPA] {os.path.basename(p)}: t={t_f} ({float(t_f):.4f}) e > {c_f} ({float(c_f):.6f}) [C={res['C_upper']:.6f}, res={res['residual_l1_upper']:.6f}]", flush=True)

    for p in sorted(glob.glob(os.path.join(certs_dir, "lower_*.json"))):
        with open(p) as f:
            cert = json.load(f)
        res = vlc.verify_cert(cert)
        t_f = Fraction(cert["t_num"], cert["t_den"])
        c_f = Fraction(cert["bound_num"], cert["bound_den"])
        lows.append((t_f, c_f, os.path.basename(p), "patch_rdm", res))
        print(f"[LOW/RDM] {os.path.basename(p)}: t={t_f} ({float(t_f):.4f}) e > {c_f} ({float(c_f):.6f})", flush=True)

    if not lows:
        raise RuntimeError(f"No lower certificates found in {certs_dir}")
    lows.sort(key=lambda x: (x[0], -x[1]))

    # Keep best lower bound per distinct t
    best_low_by_t = {}
    for t_f, c_f, fn, kind, res in lows:
        if t_f not in best_low_by_t or c_f > best_low_by_t[t_f][0]:
            best_low_by_t[t_f] = (c_f, fn, kind)
    eff_lows = sorted((t_f, v[0], v[1], v[2]) for t_f, v in best_low_by_t.items())

    ups = []  # (A_frac, B_frac, g_test, e_up, basename, kind)
    for p in sorted(glob.glob(os.path.join(certs_dir, "upper2x2_*.json"))):
        with open(p) as f:
            cert = json.load(f)
        res = vu2.verify_2x2_cert(cert)
        A_f = Fraction(str(cert["claimed_A_upper"]))
        B_f = Fraction(str(cert["claimed_B_upper"]))
        ups.append((A_f, B_f, str(cert["g_test"]), str(cert["claimed_e_upper"]), os.path.basename(p), "2x2_circuit"))
        print(f"[UP/2x2 ] {os.path.basename(p)}: g={cert['g_test']} e <= {cert['claimed_e_upper']} (A<={A_f}, B<={B_f})", flush=True)

    for p in sorted(glob.glob(os.path.join(certs_dir, "upper_w4_*.json"))):
        with open(p) as f:
            cert = json.load(f)
        res = vuc.verify_strip_cert(cert)
        A_f = Fraction(str(cert["claimed_A_upper"]))
        B_f = Fraction(str(cert["claimed_B_upper"]))
        ups.append((A_f, B_f, str(cert["g_test"]), str(cert["claimed_e_upper"]), os.path.basename(p), "w4_strip_seam"))
        print(f"[UP/W4  ] {os.path.basename(p)}: g={cert['g_test']} e <= {cert['claimed_e_upper']} (A<={A_f}, B<={B_f})", flush=True)

    if not ups:
        raise RuntimeError(f"No upper certificates found in {certs_dir}")

    def U_frac(g):
        return min(A + B * g for A, B, *_ in ups)

    lb0 = max((c for t, c, *_ in eff_lows if t == 0), default=Fraction(-3, 4))

    def slope_upper(x):
        ux = U_frac(x)
        cands = [(ux - c) / (x - t) for t, c, *_ in eff_lows if t < x]
        return min(cands) if cands else Fraction(1, 2)

    def slope_lower(x):
        ux = U_frac(x)
        cands = [lb0] + [(c - ux) / (t - x) for t, c, *_ in eff_lows if t > x]
        return max(cands)

    def a_upper(x):
        return U_frac(x) - x * slope_lower(x)

    def a_lower(x):
        cands = [lb0]
        for t, c, *_ in eff_lows:
            if t == x:
                cands.append(c - x * slope_upper(x))
        return max(cands)

    grid_strs = ["0", "0.32", "0.41", "0.50", "0.52", "0.55", "0.60", "0.65", "0.68", "0.70", "0.72", "0.74945", "0.75", "0.757", "0.80", "0.84", "0.85", "0.90", "1.00"]
    grid_rows = []
    lower_map = {}
    upper_map = {}
    for gs in grid_strs:
        gf = Fraction(gs)
        uf = U_frac(gf)
        su = slope_upper(gf)
        sl = slope_lower(gf)
        au = a_upper(gf)
        al = a_lower(gf)
        lb_here = max((c for t, c, *_ in eff_lows if t == gf), default=None)
        if lb_here is not None:
            lower_map[gs] = float(lb_here)
        upper_map[gs] = float(uf)
        v90 = su - slope_lower(Fraction(9, 10)) if gf <= Fraction(9, 10) else None
        grid_rows.append({
            "g": gs,
            "LB": float(lb_here) if lb_here is not None else None,
            "UB": float(uf),
            "gap": float(uf - lb_here) if lb_here is not None else None,
            "slope_lower_strict": float(round_dn_6(sl)),
            "slope_upper_strict": float(round_up_6(su)),
            "V_to_0p90_strict": float(round_up_6(v90)) if v90 is not None else None,
            "a_lower_strict": float(round_dn_6(al)),
            "a_upper_strict": float(round_up_6(au)),
            "slope_upper_exact_float": float(su),
            "slope_lower_exact_float": float(sl),
            "a_upper_exact_float": float(au),
        })

    # Find exact negative-slope threshold g_neg via bisection
    lo, hi = Fraction(3, 10), Fraction(9, 10)
    if slope_upper(hi) < 0:
        for _ in range(45):
            mid = (lo + hi) / 2
            if slope_upper(mid) < 0:
                hi = mid
            else:
                lo = mid
        g_neg = Fraction((hi.numerator * 10**5) // hi.denominator + 1, 10**5)
        assert slope_upper(g_neg) < 0
    else:
        g_neg = Fraction(1, 1)

    # Find exact positive-slope threshold g_pos
    lo_p, hi_p = Fraction(0), Fraction(7, 10)
    if slope_lower(lo_p) > 0:
        for _ in range(45):
            mid = (lo_p + hi_p) / 2
            if slope_lower(mid) > 0:
                lo_p = mid
            else:
                hi_p = mid
        g_pos = Fraction((lo_p.numerator * 10**5) // lo_p.denominator, 10**5)
        if g_pos > 0:
            assert slope_lower(g_pos) > 0
    else:
        g_pos = Fraction(0, 1)

    subintervals = [
        ("0.65", "0.90"), ("0.75", "0.90"),
        ("0.65", "0.70"), ("0.70", "0.75"), ("0.75", "0.80"), ("0.80", "0.85"), ("0.85", "0.90"),
        ("0.69", "0.71"), ("0.74", "0.76"), ("0.83", "0.85"),
    ]
    sub_rows = []
    for x1s, x2s in subintervals:
        x1, x2 = Fraction(x1s), Fraction(x2s)
        v_raw = slope_upper(x1) - slope_lower(x2)
        sub_rows.append({
            "x1": x1s, "x2": x2s,
            "V_strict_upper": float(round_up_6(v_raw)),
            "V_exact_float": float(v_raw),
        })

    for r in grid_rows:
        assert arb(str(r["slope_lower_strict"])) < arb(str(r["slope_upper_strict"]))
        assert arb(str(r["a_lower_strict"])) < arb(str(r["a_upper_strict"]))

    out = {
        "n_lower_certs_total": len(lows),
        "n_lower_certs_effective": len(eff_lows),
        "n_upper_certs": len(ups),
        "lower_certs": [{"file": fn, "kind": k, "t": str(t), "LB": str(c), "LB_float": float(c)} for t, c, fn, k in eff_lows],
        "upper_certs": [{"file": fn, "kind": k, "A_upper": str(A), "B_upper": str(B), "g_test": gt, "e_upper": eu} for A, B, gt, eu, fn, k in ups],
        "lower_map": lower_map,
        "upper_map": upper_map,
        "g_neg_strict": str(g_neg),
        "g_neg_float": float(g_neg),
        "slope_upper_at_g_neg": float(slope_upper(g_neg)),
        "g_pos_strict": str(g_pos),
        "g_pos_float": float(g_pos),
        "slope_lower_at_g_pos": float(slope_lower(g_pos)),
        "grid": grid_rows,
        "subintervals": sub_rows,
        "comparison_vs_pcr3683": {
            "pcr3683_g_neg": 0.74945,
            "our_g_neg": float(g_neg),
            "pcr3683_e0_lb": -0.691667,
            "our_e0_lb": lower_map.get("0"),
            "pcr3683_e032_lb": -0.593226,
            "our_e032_lb": lower_map.get("0.32"),
            "pcr3683_e041_lb": -0.583293,
            "our_e041_lb": lower_map.get("0.41"),
            "pcr3683_e075_ub": -0.58353725,
            "our_e075_ub": upper_map.get("0.75"),
            "pcr3683_V_065": 0.835227,
            "our_V_065": next(s["V_strict_upper"] for s in sub_rows if s["x1"] == "0.65" and s["x2"] == "0.90"),
            "pcr3683_V_075": 0.690949,
            "our_V_075": next(s["V_strict_upper"] for s in sub_rows if s["x1"] == "0.75" and s["x2"] == "0.90"),
            "pcr3683_a_max_065_090": -0.0333,
            "our_a_max_065_090": max(r["a_upper_strict"] for r in grid_rows if 0.65 <= float(r["g"]) <= 0.90),
        },
    }
    out_path = os.path.join(root, "data", "certified_bounds.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    cpp_in = os.path.join(root, "data", "crosscheck_inputs.txt")
    with open(cpp_in, "w") as f:
        f.write("# Exact PC-837 inputs for zero-dependency ISO C++17 cross-check\n")
        for t, c, _, _ in eff_lows:
            f.write(f"LOW {float(t):.17g} {float(c):.17g}\n")
        for A, B, *_ in ups:
            f.write(f"UP {float(A):.17g} {float(B):.17g}\n")
        for r in grid_rows:
            f.write(f"SLOPE_UP {r['g']} {r['slope_upper_exact_float']:.17g}\n")
            f.write(f"SLOPE_LO {r['g']} {r['slope_lower_exact_float']:.17g}\n")
            f.write(f"ANN_UP {r['g']} {r['a_upper_exact_float']:.17g}\n")
        for s in sub_rows:
            f.write(f"VAR {s['x1']} {s['x2']} {s['V_exact_float']:.17g}\n")

    print(f"\nSUMMARY: g_pos={float(g_pos):.5f}, g_neg={float(g_neg):.5f}, V(0.65)<{out['comparison_vs_pcr3683']['our_V_065']}, V(0.75)<{out['comparison_vs_pcr3683']['our_V_075']}, a_max<{out['comparison_vs_pcr3683']['our_a_max_065_090']}")

if __name__ == "__main__":
    main()
