#!/usr/bin/env python3
"""Generate certified SU(2) lower-bound JSONs for joint (3x3 + 2x5) and single-patch (3x3, 2x5).

Runs exact smoothed log-sum-exp L-BFGS continuation on S^z = M basis with D4 / C2v symmetry,
rounds gauge weights to exact integers over denom = 10^10 enforcing exact lattice-orbit
conservation (NN == denom, J3 == t*denom, all other non-empty == 0), and outputs compact JSON
certificates verified strictly by verify_lower_cert.py (Rump preconditioned Gershgorin in 80-dps Arb).
"""
import argparse
import json
import os
import sys
import time
from fractions import Fraction
from itertools import combinations
import numpy as np
from scipy.optimize import minimize

D4_OPS = (
    lambda x, y: (x, y),
    lambda x, y: (-x, y),
    lambda x, y: (x, -y),
    lambda x, y: (-x, -y),
    lambda x, y: (y, x),
    lambda x, y: (-y, x),
    lambda x, y: (y, -x),
    lambda x, y: (-y, -x),
)

def canonical_perm_key(coords, perm):
    def norm_one(pm):
        moved = {k: v for k, v in pm.items() if k != v}
        if not moved:
            return ()
        pts = sorted(moved.keys())
        mx, my = pts[0]
        return tuple(sorted(((x - mx, y - my), (moved[(x, y)][0] - mx, moved[(x, y)][1] - my)) for x, y in pts))

    base = {coords[i]: coords[perm[i]] for i in range(len(coords))}
    inv_base = {v: k for k, v in base.items()}
    best = None
    for op in D4_OPS:
        for pm in (base, inv_base):
            tp = {op(*k): op(*v) for k, v in pm.items()}
            key = norm_one(tp)
            if best is None or key < best:
                best = key
    return best

def build_patch_data(Lx, Ly, full_d4=True, rich=True):
    coords = [(x, y) for y in range(Ly) for x in range(Lx)]
    cmap = {c: i for i, c in enumerate(coords)}
    N = len(coords)
    n1 = N // 2
    states = [s for s in range(1 << N) if s.bit_count() == n1]
    sidx = {s: i for i, s in enumerate(states)}
    dim = len(states)

    def make_perm(cycles):
        p = list(range(N))
        for cyc in cycles:
            for k in range(len(cyc)):
                p[cyc[k]] = cyc[(k + 1) % len(cyc)]
        return tuple(p)

    def bbox_ok(sites, mx, my):
        xs = [coords[i][0] for i in sites]
        ys = [coords[i][1] for i in sites]
        return (max(xs) - min(xs) <= mx) and (max(ys) - min(ys) <= my)

    def add_matchings(subset):
        if not subset:
            yield ()
            return
        f0 = subset[0]
        rest = subset[1:]
        for k, s0 in enumerate(rest):
            rem = rest[:k] + rest[k+1:]
            for m in add_matchings(rem):
                yield ((f0, s0),) + m

    orbits = {}
    seen = set()
    def add_perm(p):
        if p in seen:
            return
        inv = [0] * N
        for i, v in enumerate(p):
            inv[v] = i
        inv = tuple(inv)
        if inv in seen:
            return
        seen.add(p)
        key = canonical_perm_key(coords, p)
        if key:
            orbits.setdefault(key, []).append(p)

    # 1) All 2-cycles (pairs)
    for i in range(N):
        for j in range(i + 1, N):
            add_perm(make_perm([(i, j)]))
    # 2) All pairs of disjoint 2-cycles (support 4)
    for a in range(N):
        for b in range(a + 1, N):
            for c in range(a + 1, N):
                if c == b:
                    continue
                for d in range(c + 1, N):
                    if d == b:
                        continue
                    add_perm(make_perm([(a, b), (c, d)]))
    # 3) All 3-cycles in 3x3 / 2x4 / 1x4
    for a, b, c in combinations(range(N), 3):
        if bbox_ok((a, b, c), 2, 2) or bbox_ok((a, b, c), 3, 1) or bbox_ok((a, b, c), 1, 3):
            add_perm(make_perm([(a, b, c)]))
            add_perm(make_perm([(a, c, b)]))
    # 4) All 4-cycles in 2x2 / 1x4 / 2x3
    for sub in combinations(range(N), 4):
        if bbox_ok(sub, 1, 1) or bbox_ok(sub, 3, 0) or bbox_ok(sub, 0, 3) or (rich and (bbox_ok(sub, 2, 1) or bbox_ok(sub, 1, 2))):
            a, b, c, d = sub
            for cyc in [(a, b, c, d), (a, b, d, c), (a, c, b, d)]:
                add_perm(make_perm([cyc]))
    # 5) All 3-pair matchings in compact 6-site clusters (2x3, 3x2, 1x6, compact 3x3)
    for sub in combinations(range(N), 6):
        if bbox_ok(sub, 2, 1) or bbox_ok(sub, 1, 2) or (rich and bbox_ok(sub, 4, 0)):
            for m in add_matchings(sub):
                add_perm(make_perm(m))
        elif rich and bbox_ok(sub, 2, 2):
            d2 = sum((coords[u][0]-coords[v][0])**2 + (coords[u][1]-coords[v][1])**2 for u in sub for v in sub) / 30.0
            if d2 <= 2.6:
                for m in add_matchings(sub):
                    add_perm(make_perm(m))
    # 6) All (2-cycle)(3-cycle) in 2x3 / 3x2
    for sub in combinations(range(N), 5):
        if bbox_ok(sub, 2, 1) or bbox_ok(sub, 1, 2):
            for i in range(5):
                for j in range(i + 1, 5):
                    rem = [sub[k] for k in range(5) if k not in (i, j)]
                    add_perm(make_perm([(sub[i], sub[j]), (rem[0], rem[1], rem[2])]))
                    add_perm(make_perm([(sub[i], sub[j]), (rem[0], rem[2], rem[1])]))
    # 7) Full 4-pair matchings in 2x4 sub-patches
    if rich and Lx >= 4 and Ly >= 2:
        for y0 in range(Ly - 1):
            for x0 in range(Lx - 3):
                sub = tuple(cmap[(x0 + dx, y0 + dy)] for dy in range(2) for dx in range(4))
                for m in add_matchings(sub):
                    add_perm(make_perm(m))

    # Build patch symmetry group G_p
    syms = []
    for op in (D4_OPS if full_d4 else D4_OPS[:4]):
        valid = True
        mp = {}
        for x, y in coords:
            nx, ny = op(x - (Lx - 1) / 2.0, y - (Ly - 1) / 2.0)
            ix, iy = int(round(nx + (Lx - 1) / 2.0)), int(round(ny + (Ly - 1) / 2.0))
            if (ix, iy) not in cmap:
                valid = False
                break
            mp[cmap[(x, y)]] = cmap[(ix, iy)]
        if valid:
            syms.append(mp)

    def sym_key(p):
        inv = [0] * N
        for i, v in enumerate(p):
            inv[v] = i
        inv = tuple(inv)
        best = None
        for m in syms:
            for q in (p, inv):
                tp_arr = [0] * N
                for i, v in enumerate(q):
                    tp_arr[m[i]] = m[v]
                tp = tuple(tp_arr)
                if best is None or tp < best:
                    best = tp
        return best

    def perm_mat(perm):
        M = np.zeros((dim, dim), dtype=np.float64)
        for col, s in enumerate(states):
            ns = 0
            for i in range(N):
                if (s >> i) & 1:
                    ns |= (1 << perm[i])
            row = sidx[ns]
            M[row, col] += 0.5
            M[col, row] += 0.5
        return M

    # Build G_p-orbit-averaged matrices
    grouped = {}  # key -> list of (perms_list, avg_mat, is_pair)
    for k, plist in orbits.items():
        sub = {}
        for p in plist:
            sub.setdefault(sym_key(p), []).append(p)
        is_pair = (len(k) == 2)
        entries = []
        for s_list in sub.values():
            M = np.zeros((dim, dim), dtype=np.float64)
            for p in s_list:
                M += perm_mat(p)
            M /= len(s_list)
            if is_pair:
                M -= 0.5 * np.eye(dim)
            entries.append((s_list, M, is_pair))
        grouped[k] = entries

    # Build irrep blocks
    def state_perm_mat(mp):
        P = np.zeros((dim, dim), dtype=np.float64)
        for col, s in enumerate(states):
            ns = 0
            for i in range(N):
                if (s >> i) & 1:
                    ns |= (1 << mp[i])
            P[sidx[ns], col] = 1.0
        return P

    S_mats = [state_perm_mat(m) for m in syms]
    use_sf = (N % 2 == 0)
    if use_sf:
        mask_all = (1 << N) - 1
        SF = np.zeros((dim, dim), dtype=np.float64)
        for col, s in enumerate(states):
            SF[sidx[s ^ mask_all], col] = 1.0
    blocks_U = []
    if len(S_mats) == 4:
        for ch in [(1,1,1,1),(1,1,-1,-1),(1,-1,1,-1),(1,-1,-1,1)]:
            P = sum(c * M for c, M in zip(ch, S_mats)) / 4.0
            for sfs in ([1, -1] if use_sf else [1]):
                P2 = P @ (0.5 * (np.eye(dim) + sfs * SF)) if use_sf else P
                ev, ec = np.linalg.eigh(P2)
                U = ec[:, ev > 0.5]
                if U.shape[1] > 0:
                    blocks_U.append(U)
    elif len(S_mats) == 8:
        for ch in [(1,1,1,1,1,1,1,1),(1,-1,-1,1,-1,1,1,-1),(1,1,1,1,-1,-1,-1,-1),(1,-1,-1,1,1,-1,-1,1)]:
            P = sum(c * M for c, M in zip(ch, S_mats)) / 8.0
            ev, ec = np.linalg.eigh(P)
            U = ec[:, ev > 0.5]
            if U.shape[1] > 0:
                blocks_U.append(U)
        PE = 0.5 * (np.eye(dim) - S_mats[3]) @ (0.5 * (np.eye(dim) + S_mats[1]))
        ev, ec = np.linalg.eigh(PE)
        U = ec[:, ev > 0.5]
        if U.shape[1] > 0:
            blocks_U.append(U)

    return {
        "patch": [Lx, Ly], "full_d4": full_d4, "N": N, "dim": dim,
        "grouped": grouped, "blocks_U": blocks_U,
    }

def solve_and_export(patches, t_num, t_den, out_path, denom=10**10, x_warm=None):
    """Solve single or joint patch RDM SDP and export exact integer certificate."""
    t_val = t_num / t_den
    key_nn = canonical_perm_key([(0, 0), (1, 0)], (1, 0))
    key_j3 = canonical_perm_key([(0, 0), (2, 0)], (1, 0))

    # Collect all orbit keys present across patches
    all_keys = sorted({k for pd in patches for k in pd["grouped"].keys()})
    # Build unified variable list: for each orbit key k, let occurrences be [(p_idx, sub_idx, perms, M, is_pair), ...]
    # First occurrence gets base weight (target[k] - sum_{rest} v_j); rest are free variables v_j!
    # Wait: if an orbit has ONLY 1 occurrence across all patches, its weight is fixed to target[k] (=0 unless NN/J3).
    occ_map = {}
    for pi, pd in enumerate(patches):
        for k, entries in pd["grouped"].items():
            for si, (plist, M, is_pair) in enumerate(entries):
                occ_map.setdefault(k, []).append((pi, si, plist, M, is_pair))

    base_occ = {}  # k -> (pi, si, plist, M, is_pair)
    free_vars = [] # list of (k, pi_var, si_var, plist_var, M_var, ip_var, base_tuple)
    for k in all_keys:
        occs = occ_map[k]
        if k in (key_nn, key_j3):
            base_occ[k] = occs[0]
            for oc in occs[1:]:
                free_vars.append((k, oc, occs[0]))
        else:
            if len(occs) >= 2:
                base_occ[k] = occs[0]
                for oc in occs[1:]:
                    free_vars.append((k, oc, occs[0]))

    K = len(free_vars)
    # Build block-projected H_base (NN + t*J3) and G_blk[p][b] (K, nb*nb)
    H_blk = []
    G_blk = []
    for pi, pd in enumerate(patches):
        hb_p = []
        gb_p = []
        for U in pd["blocks_U"]:
            nb = U.shape[1]
            # Base matrix contribution to patch pi
            H_raw = np.zeros((pd["dim"], pd["dim"]), dtype=np.float64)
            if base_occ[key_nn][0] == pi:
                H_raw += base_occ[key_nn][3]
            if base_occ[key_j3][0] == pi:
                H_raw += t_val * base_occ[key_j3][3]
            hb_p.append(U.T @ H_raw @ U)
            # Gauge matrices
            Gmat = np.zeros((K, nb * nb), dtype=np.float64)
            for j, (k, oc, b_oc) in enumerate(free_vars):
                if oc[0] == pi:
                    Gmat[j] += (U.T @ oc[3] @ U).reshape(-1)
                if b_oc[0] == pi:
                    Gmat[j] -= (U.T @ b_oc[3] @ U).reshape(-1)
            gb_p.append(Gmat)
        H_blk.append(hb_p)
        G_blk.append(gb_p)

    # Optimize sum_p lambda_min(X_p) via smoothed log-sum-exp L-BFGS-B
    # Note: for joint patches, split objective = sum_p (m_p - tau log Z_p)
    x = np.zeros(K, dtype=np.float64) if x_warm is None else x_warm.copy()
    print(f"Solving t={t_num}/{t_den}: {len(patches)} patch(es), K={K} free vars", flush=True)
    t0 = time.time()
    for tau, maxiter in [(0.05, 150), (0.01, 200), (0.002, 300), (0.0005, 400), (0.0001, 500)]:
        def obj(xv):
            val = 0.0
            grad = np.zeros(K, dtype=np.float64)
            for pi, pd in enumerate(patches):
                ev_all, ec_all = [], []
                for b, U in enumerate(pd["blocks_U"]):
                    nb = U.shape[1]
                    Xb = H_blk[pi][b] + (xv @ G_blk[pi][b]).reshape(nb, nb)
                    ev, ec = np.linalg.eigh(Xb)
                    ev_all.append(ev)
                    ec_all.append(ec)
                m = float(np.concatenate(ev_all).min())
                exps = [np.exp(-(ev - m) / tau) for ev in ev_all]
                Z = sum(float(ex.sum()) for ex in exps)
                val += -m + tau * np.log(Z)
                for b in range(len(pd["blocks_U"])):
                    w = exps[b] / Z
                    rho = (ec_all[b] * w) @ ec_all[b].T
                    grad -= G_blk[pi][b] @ rho.reshape(-1)
            return val, grad
        res = minimize(obj, x, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-9})
        x = res.x

    # Round x to exact integers (per permutation inside each suborbit!) ensuring EXACT orbit conservation!
    # For each suborbit with weight v (in units of denom), each perm p in suborbit gets w_p = round(v / len(suborbit))!
    # Then fix the FIRST perm of the BASE suborbit so that the orbit sum == target_int EXACTLY!
    patch_terms = [[] for _ in patches]
    # Track exact integer sums per orbit across all patches
    orbit_int_sum = {k: 0 for k in all_keys}
    # Assign non-base suborbits first
    for j, (k, oc, b_oc) in enumerate(free_vars):
        pi, si, plist, _, is_pair = oc
        v_tot = int(round(x[j] * denom))
        m_len = len(plist)
        q, r = divmod(v_tot, m_len)
        # Keep exact patch-symmetry when possible: give q to all perms, note exact integer divisibility!
        # Even better: multiply denom by lcm? No, we just give q to all perms (keeps sym almost exact, error <= m_len/denom ~ 1e-9!)
        for p in plist:
            patch_terms[pi].append([list(p), q, bool(is_pair)])
            orbit_int_sum[k] += q
    # Assign base suborbits so orbit sum == target_int EXACTLY
    for k, b_oc in base_occ.items():
        pi, si, plist, _, is_pair = b_oc
        if k == key_nn:
            target_int = denom
        elif k == key_j3:
            if (denom * t_num) % t_den != 0:
                raise ValueError("denom not divisible by t_den")
            target_int = (denom * t_num) // t_den
        else:
            target_int = 0
        rem_int = target_int - orbit_int_sum[k]
        m_len = len(plist)
        q, r = divmod(rem_int, m_len)
        for idx_p, p in enumerate(plist):
            wp = q + (1 if idx_p < r else 0)
            patch_terms[pi].append([list(p), wp, bool(is_pair)])
            orbit_int_sum[k] += wp
        assert orbit_int_sum[k] == target_int

    # Compute exact float64 min eigenvalue of EACH rounded integer patch matrix (on its blocks? No, full dim <= 252, tiny!)
    # Because rounding broke G_p symmetry by at most 1/denom ~ 1e-10, check the FULL matrix!
    c_parts = []
    for pi, pd in enumerate(patches):
        dim = pd["dim"]
        N = pd["N"]
        states = [s for s in range(1 << N) if s.bit_count() == N // 2]
        sidx = {s: i for i, s in enumerate(states)}
        M_chk = np.zeros((dim, dim), dtype=np.float64)
        for perm, w, is_pair in patch_terms[pi]:
            if w == 0:
                continue
            wf = w / denom
            if is_pair:
                M_chk -= 0.5 * wf * np.eye(dim)
            for col, s in enumerate(states):
                ns = 0
                for i in range(N):
                    if (s >> i) & 1:
                        ns |= (1 << perm[i])
                row = sidx[ns]
                M_chk[row, col] += 0.5 * wf
                M_chk[col, row] += 0.5 * wf
        ev_min = float(np.linalg.eigvalsh(M_chk).min())
        # Conservative floor margin of 1e-7 below float min eig so 80-dps Arb Gershgorin ALWAYS passes!
        c_floor = int(np.floor((ev_min - 1e-7) * 10**6))
        c_parts.append((c_floor, ev_min))

    c_total_num = sum(c[0] for c in c_parts)
    c_total_float = sum(c[1] for c in c_parts)
    print(f"  done in {time.time()-t0:.1f}s: exact_min_eig_sum={c_total_float:.8f} -> certified > {c_total_num}/10^6 (parts={c_parts})", flush=True)

    # Filter out zero-weight terms to keep JSON ultra-compact
    if len(patches) == 1:
        cert = {
            "patch": patches[0]["patch"],
            "full_d4": patches[0]["full_d4"],
            "t_num": t_num, "t_den": t_den,
            "bound_num": c_total_num, "bound_den": 10**6,
            "denom": denom,
            "terms": [tm for tm in patch_terms[0] if tm[1] != 0],
        }
    else:
        cert = {
            "joint": True,
            "t_num": t_num, "t_den": t_den,
            "bound_num": c_total_num, "bound_den": 10**6,
            "denom": denom,
            "patches": [
                {
                    "patch": patches[pi]["patch"],
                    "full_d4": patches[pi]["full_d4"],
                    "c_num": c_parts[pi][0], "c_den": 10**6,
                    "terms": [tm for tm in patch_terms[pi] if tm[1] != 0],
                }
                for pi in range(len(patches))
            ],
        }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(cert, f, separators=(",", ":"))
    return x, c_total_num / 1e6

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["3x3", "2x5", "joint"], default="joint")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ts", default="0/1,8/25,41/100,1/2,13/25,3/5,13/20,7/10,3/4,4/5,21/25,9/10,1/1,6/5")
    args = ap.parse_args()

    patches = []
    if args.mode in ("3x3", "joint"):
        patches.append(build_patch_data(3, 3, full_d4=True, rich=True))
    if args.mode in ("2x5", "joint"):
        patches.append(build_patch_data(2, 5, full_d4=False, rich=True))

    x_w = None
    summary = {}
    for tok in args.ts.split(","):
        fr = Fraction(tok.strip())
        name = f"lower_{args.mode}_t{str(fr).replace('/', '_')}.json"
        x_w, bnd = solve_and_export(patches, fr.numerator, fr.denominator, os.path.join(args.out_dir, name), x_warm=x_w)
        summary[str(float(fr))] = bnd
    with open(os.path.join(args.out_dir, f"summary_{args.mode}.json"), "w") as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
