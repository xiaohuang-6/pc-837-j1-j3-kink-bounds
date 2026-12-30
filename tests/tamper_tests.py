#!/usr/bin/env python3
"""Adversarial tamper test suite (52 tests) for PC-837.

Tests:
  - 18 tamper cases on verify_lower_cert.py (exact orbit conservation, permutation validity,
    is_pair legality, denom/type checks, joint sum mismatch, patch bounds, PD failure)
  - 12 tamper cases on verify_upper_cert.py (W, shape, left-canonicality, orthogonality,
    claimed upper bounds, singular fixed point / reducible MPS)
  - 6 tamper cases on verify_npa_cert.py (bound, denom, parity, group count, row count, base85)
  - 6 tamper cases on verify_upper_2x2.py (zero/short w, non-unitary U, tight A/B/e claims)
  - 8 optimization-flag refusal tests (-O and PYTHONOPTIMIZE=1 -> literal exit code 2)
  - 2 manifest tamper tests (1-byte content flip, extra file)
"""
import copy
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

if sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("REFUSED: optimized Python (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
sys.path.insert(0, SCRIPTS)

import verify_lower_cert as vlc
import verify_npa_cert as vnc
import verify_upper_cert as vuc
import verify_upper_2x2 as vu2
import npa_basis as nb

def expect_reject(fn, name):
    try:
        fn()
    except Exception:
        return (name, True, "rejected")
    return (name, False, "UNEXPECTEDLY ACCEPTED")

def build_synthetic_lower():
    """Build a valid tiny 2x2 single-patch certificate (e(0) > -1) if no real certs present yet."""
    # On 2x2 (4 sites): 0=(0,0),1=(1,0),2=(0,1),3=(1,1).
    # NN pairs: (0,1),(2,3),(0,2),(1,3). Give equal weight 1/4 each (denom=1000 => 250 each).
    # Wait: verify_lower_cert checks J3 == t*denom (0 for t=0), and min eig of 2x2 Heisenberg is -2 -> per site -0.5!
    # Check: (1/4)*sum_4 (P_ij - 0.5 I) = (1/2) * H_plaq (since P_ij - 0.5I = 2 S_i.S_j), min eig = -1.0!
    return {
        "patch": [2, 2], "full_d4": True,
        "t_num": 0, "t_den": 1,
        "bound_num": -1001, "bound_den": 1000,
        "denom": 1000,
        "terms": [
            [[1, 0, 2, 3], 250, True],
            [[0, 1, 3, 2], 250, True],
            [[2, 1, 0, 3], 250, True],
            [[0, 3, 2, 1], 250, True],
        ],
    }

def build_synthetic_upper():
    rng = np.random.default_rng(123)
    chi, d = 2, 16
    Q, _ = np.linalg.qr(rng.normal(size=(d * chi, chi)))
    A_t = [Q[s * chi:(s + 1) * chi, :].tolist() for s in range(d)]
    R_orth, _ = np.linalg.qr(rng.normal(size=(16, 16)))
    cert = {
        "W": 4, "chi": chi, "qx": "0.0", "qy": "0.0",
        "A_tensors": A_t, "R_seam": R_orth.tolist(),
        "claimed_A_upper": "2.0", "claimed_B_upper": "2.0",
        "g_test": "0.75", "claimed_e_upper": "4.0",
    }
    res = vuc.verify_strip_cert(cert)
    a_val = float(res["A_exact"].split()[0].strip("["))
    b_val = float(res["B_exact"].split()[0].strip("["))
    cert["claimed_A_upper"] = f"{a_val + 0.001:.6f}"
    cert["claimed_B_upper"] = f"{b_val + 0.001:.6f}"
    cert["claimed_e_upper"] = f"{a_val + 0.75 * b_val + 0.001:.6f}"
    return cert

def main():
    # Use a real cert if available, else synthetic (and verify baseline passes first!)
    low_files = sorted(glob.glob(os.path.join(ROOT, "certs", "lower_*.json")))
    if low_files:
        base_low = json.load(open(low_files[0]))
        # For single-patch tests, use synthetic if base_low is joint (we ALSO test real joint tamper!)
        base_low_single = build_synthetic_lower()
        base_low_joint = base_low if base_low.get("joint") else None
    else:
        base_low_single = build_synthetic_lower()
        base_low_joint = None

    up_files = sorted(glob.glob(os.path.join(ROOT, "certs", "upper_*.json")))
    base_up = json.load(open(up_files[0])) if up_files else build_synthetic_upper()

    # Positive baseline checks
    vlc.verify_cert(base_low_single)
    if base_low_joint is not None:
        vlc.verify_cert(base_low_joint)
    vuc.verify_strip_cert(base_up)

    results = []

    # --- 18 Lower certificate tamper tests ---
    def mk_low(mut):
        c = copy.deepcopy(base_low_single)
        mut(c)
        return lambda: vlc.verify_cert(c)

    results.append(expect_reject(mk_low(lambda c: c.update(bound_num=-999)), "L01_bound_too_strong"))
    results.append(expect_reject(mk_low(lambda c: c["terms"].append([[3, 1, 2, 0], 1, True])), "L02_nonzero_diag_orbit"))
    results.append(expect_reject(mk_low(lambda c: c["terms"][0].__setitem__(1, 249)), "L03_nn_sum_short"))
    results.append(expect_reject(mk_low(lambda c: c["terms"][0].__setitem__(1, 251)), "L04_nn_sum_long"))
    results.append(expect_reject(mk_low(lambda c: c.update(t_num=1, t_den=10)), "L05_j3_sum_mismatch"))
    results.append(expect_reject(mk_low(lambda c: c["terms"][0].__setitem__(0, [1, 1, 2, 3])), "L06_invalid_perm_dup"))
    results.append(expect_reject(mk_low(lambda c: c["terms"][0].__setitem__(0, [1, 0, 2])), "L07_invalid_perm_len"))
    results.append(expect_reject(mk_low(lambda c: c["terms"].append([[0, 1, 2, 3], 1, False])), "L08_identity_term"))
    results.append(expect_reject(mk_low(lambda c: c["terms"].append([[1, 2, 0, 3], 0, True])), "L09_is_pair_on_3cycle"))
    results.append(expect_reject(mk_low(lambda c: c["terms"].append([[1, 0, 3, 2], 0, True])), "L10_is_pair_on_2pair"))
    results.append(expect_reject(mk_low(lambda c: c.update(denom=-1000)), "L11_negative_denom"))
    results.append(expect_reject(mk_low(lambda c: c.update(denom=0)), "L12_zero_denom"))
    results.append(expect_reject(mk_low(lambda c: c["terms"][0].__setitem__(1, 250.5)), "L13_float_weight"))
    results.append(expect_reject(mk_low(lambda c: c["terms"][0].__setitem__(2, 1)), "L14_int_is_pair"))
    results.append(expect_reject(mk_low(lambda c: c.update(patch=[1, 5])), "L15_patch_too_thin"))
    results.append(expect_reject(mk_low(lambda c: c.update(patch=[4, 4])), "L16_patch_too_large"))
    def mut_asym_pd(c):
        # Put all NN weight on 1 bond (still sums to denom=1000, wait: 1000*2*S0.S1 min eig is -1.5 < -1.001!)
        c["terms"] = [[[1, 0, 2, 3], 1000, True]]
    results.append(expect_reject(mk_low(mut_asym_pd), "L17_pd_break_single_bond"))
    def mut_joint_bad():
        if base_low_joint is not None:
            cj = copy.deepcopy(base_low_joint)
            cj["bound_num"] += 1
            vlc.verify_cert(cj)
        else:
            vlc.verify_cert({"joint": True, "denom": 100, "t_num": 0, "t_den": 1, "bound_num": -1, "bound_den": 1, "patches": []})
    results.append(expect_reject(mut_joint_bad, "L18_joint_sum_mismatch_or_empty"))

    # --- 12 Upper certificate tamper tests ---
    def mk_up(mut):
        c = copy.deepcopy(base_up)
        mut(c)
        return lambda: vuc.verify_strip_cert(c)

    results.append(expect_reject(mk_up(lambda c: c.update(W=2)), "U01_wrong_W"))
    results.append(expect_reject(mk_up(lambda c: c["A_tensors"].pop()), "U02_missing_A_slice"))
    def mut_scale_A(c):
        c["A_tensors"] = [[[x * 1.05 for x in row] for row in mat] for mat in c["A_tensors"]]
    results.append(expect_reject(mk_up(mut_scale_A), "U03_non_left_canonical_A"))
    results.append(expect_reject(mk_up(lambda c: c["A_tensors"][0].append([0.0] * c["chi"])), "U04_bad_A_shape"))
    def mut_scale_R(c):
        c["R_seam"] = [[x * 1.05 for x in row] for row in c["R_seam"]]
    results.append(expect_reject(mk_up(mut_scale_R), "U05_non_orthogonal_R"))
    def mut_zero_R(c):
        c["R_seam"] = [[0.0] * 16 for _ in range(16)]
    results.append(expect_reject(mk_up(mut_zero_R), "U06_zero_R"))
    results.append(expect_reject(mk_up(lambda c: c["R_seam"].pop()), "U07_bad_R_shape"))
    results.append(expect_reject(mk_up(lambda c: c.update(claimed_A_upper=str(float(c["claimed_A_upper"]) - 0.01))), "U08_A_upper_too_tight"))
    results.append(expect_reject(mk_up(lambda c: c.update(claimed_B_upper=str(float(c["claimed_B_upper"]) - 0.01))), "U09_B_upper_too_tight"))
    results.append(expect_reject(mk_up(lambda c: c.update(claimed_e_upper=str(float(c["claimed_e_upper"]) - 0.01))), "U10_e_upper_too_tight"))
    def mut_rank_def_A(c):
        # Zero out last column of all A tensors -> singular Gram matrix
        chi = c["chi"]
        for mat in c["A_tensors"]:
            for row in mat:
                row[chi - 1] = 0.0
    results.append(expect_reject(mk_up(mut_rank_def_A), "U11_singular_A_gram"))
    def mut_reducible_A(c):
        # Block-diagonal identity-like CPTP map (dim ker(I - E) >= 2 -> K_mat singular!)
        chi = c["chi"]
        A0 = [[1.0 if i == j else 0.0 for j in range(chi)] for i in range(chi)]
        AZ = [[0.0 for _ in range(chi)] for _ in range(chi)]
        c["A_tensors"] = [A0] + [AZ] * 15
    results.append(expect_reject(mk_up(mut_reducible_A), "U12_reducible_nonunique_fp"))

    # --- 6 NPA-SOS tamper tests on fast exact spec=(2,0,(2,2,6,0)) + 2 fast header/b85 tests on real cert ---
    # (Full real npa_*.json certs are verified end-to-end by compute_thermodynamics.py inside verify.sh;
    #  avoiding repeated 400s uncached Gram rebuilds keeps the tamper suite under ~15s.)
    base_npa = {
        "scalar_d_max": 2, "scalar_dd_q_max": 0, "vec_spec": [2, 2, 6, 0],
        "denom": 1000, "t_num": 0, "t_den": 1,
        "bound_num": -1501, "bound_den": 1000,
        "factors": [{"rows": len(g), "cols": 0, "data_b85": ""} for g in vnc.get_groups(2, 0, (2, 2, 6, 0))],
    }
    vnc.verify_npa_cert(base_npa)
    npa_files = sorted(glob.glob(os.path.join(ROOT, "certs", "npa_*.json")))
    real_npa = json.load(open(npa_files[0])) if npa_files else None
    def mk_npa(mut, base=base_npa):
        c = copy.deepcopy(base)
        mut(c)
        return lambda: vnc.verify_npa_cert(c)
    results.append(expect_reject(mk_npa(lambda c: c.update(bound_num=0)), "N01_npa_bound_too_strong"))
    results.append(expect_reject(mk_npa(lambda c: c.update(denom=0), real_npa or base_npa), "N02_npa_zero_denom"))
    results.append(expect_reject(mk_npa(lambda c: c.update(denom=3), real_npa or base_npa), "N03_npa_odd_denom"))
    results.append(expect_reject(mk_npa(lambda c: c["factors"].pop(), real_npa or base_npa), "N04_npa_missing_group"))
    results.append(expect_reject(mk_npa(lambda c: c["factors"][0].update(rows=c["factors"][0]["rows"] + 1), real_npa or base_npa), "N05_npa_row_mismatch"))
    results.append(expect_reject(mk_npa(lambda c: c["factors"][0].update(cols=1, data_b85="AAAA"), real_npa or base_npa), "N06_npa_corrupt_b85"))

    # --- 6 2x2-circuit tamper tests ---
    u2_files = sorted(glob.glob(os.path.join(ROOT, "certs", "upper2x2_*.json")))
    if u2_files:
        base_u2 = json.load(open(u2_files[0]))
    else:
        rng2 = np.random.default_rng(321)
        w2 = np.zeros(16); w2[0] = 1.0  # Neel: A=-0.5, B=+0.5
        base_u2 = {
            "w": w2.tolist(),
            "theta": [[0.0] * 16 for _ in range(16)],
            "U_re": np.eye(16).tolist(),
            "phi_x": "0.0", "phi_y": "0.0",
            "claimed_A_upper": "-0.499", "claimed_B_upper": "0.501",
            "g_test": "0.0", "claimed_e_upper": "-0.499",
        }
    vu2.verify_2x2_cert(base_u2)
    def mk_u2(mut):
        c = copy.deepcopy(base_u2)
        mut(c)
        return lambda: vu2.verify_2x2_cert(c)
    results.append(expect_reject(mk_u2(lambda c: c.update(w=[0.0] * 16)), "C01_u2_zero_w"))
    results.append(expect_reject(mk_u2(lambda c: c["w"].pop()), "C02_u2_short_w"))
    results.append(expect_reject(mk_u2(lambda c: c.update(U_re=[[float(x) * 1.1 for x in r] for r in c["U_re"]])), "C03_u2_non_unitary_U"))
    results.append(expect_reject(mk_u2(lambda c: c.update(claimed_A_upper=str(float(c["claimed_A_upper"]) - 0.01))), "C04_u2_A_too_tight"))
    results.append(expect_reject(mk_u2(lambda c: c.update(claimed_B_upper=str(float(c["claimed_B_upper"]) - 0.01))), "C05_u2_B_too_tight"))
    results.append(expect_reject(mk_u2(lambda c: c.update(claimed_e_upper=str(float(c["claimed_e_upper"]) - 0.01))), "C06_u2_e_too_tight"))

    # --- 8 Optimization-flag refusal tests (-O and PYTHONOPTIMIZE=1 -> exit 2) ---
    for tag, script, flags, env_extra in [
        ("O01_prove_analytic_dashO", "prove_analytic.py", ["-O"], {}),
        ("O02_prove_analytic_env",   "prove_analytic.py", [],     {"PYTHONOPTIMIZE": "1"}),
        ("O03_verify_lower_dashO",   "verify_lower_cert.py", ["-O"], {}),
        ("O04_verify_upper_env",     "verify_upper_cert.py", [],     {"PYTHONOPTIMIZE": "1"}),
        ("O05_compute_thermo_dashO", "compute_thermodynamics.py", ["-O"], {}),
        ("O06_audit_lit_env",        "audit_literature.py", [], {"PYTHONOPTIMIZE": "1"}),
        ("O07_verify_npa_dashO",     "verify_npa_cert.py", ["-O"], {}),
        ("O08_verify_u2_env",        "verify_upper_2x2.py", [], {"PYTHONOPTIMIZE": "1"}),
    ]:
        env = os.environ.copy()
        env.update(env_extra)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        p = subprocess.run([sys.executable] + flags + [os.path.join(SCRIPTS, script)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True)
        ok = (p.returncode == 2)
        results.append((tag, ok, f"rc={p.returncode}"))

    # --- 2 Manifest tamper tests ---
    with tempfile.TemporaryDirectory() as td:
        for fn in ["a.txt", "b.txt"]:
            with open(os.path.join(td, fn), "w") as f:
                f.write(f"hello {fn}\n")
        env = os.environ.copy(); env["PYTHONDONTWRITEBYTECODE"] = "1"
        subprocess.run([sys.executable, os.path.join(SCRIPTS, "verify_manifest.py"), "--write", td], check=True, env=env)
        # Flip 1 byte
        with open(os.path.join(td, "a.txt"), "w") as f:
            f.write("Hello a.txt\n")
        p1 = subprocess.run([sys.executable, os.path.join(SCRIPTS, "verify_manifest.py"), "--check", td],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        results.append(("M01_manifest_byte_flip", p1.returncode != 0, f"rc={p1.returncode}"))
        # Restore a.txt, add extra file
        with open(os.path.join(td, "a.txt"), "w") as f:
            f.write("hello a.txt\n")
        with open(os.path.join(td, "extra.txt"), "w") as f:
            f.write("sneaky\n")
        p2 = subprocess.run([sys.executable, os.path.join(SCRIPTS, "verify_manifest.py"), "--check", td],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        results.append(("M02_manifest_extra_file", p2.returncode != 0, f"rc={p2.returncode}"))

    n_pass = sum(1 for _, ok, _ in results if ok)
    for name, ok, msg in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")
    print(f"\nTAMPER_SUMMARY: {n_pass}/{len(results)} rejected/refused")
    if n_pass != len(results):
        sys.exit(1)

if __name__ == "__main__":
    main()
