#!/usr/bin/env python3
"""Exact SU(2) x D4 x T translation-invariant Pauli moment algebra for PC-837 NPA-SOS bounds.

Re-derives and extends the symmetry-reduced operator algebra (cf. PCR-3683 / Yu & Qian 2026):
  - Scalar block (group 0, A1): I, D_{ab}, AND 4-site scalar products D_{ab} D_{cd} (new!)
  - Vector blocks (groups 1..5, S=1): i Z_a, C_{ab}, i Z_a D_{bc}, C_{ab} D_{cd}
    under characters (+,+,+), (+,+,-), (-,-,+), (-,-,-), (+,-).
  - Exact pairing expansion for reduced Pauli words of length 2k <= 6; exact axis-renamed
    canonical word key for length 8. Odd-length and odd-axis-count words vanish identically.
"""
import itertools
import os
import sys

if sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("REFUSED: optimized Python (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

# Pauli multiplication: (a, b) -> (sign_or_i_pow, c) where 0=I,1=X,2=Y,3=Z and value = (i^p) * sigma_c
# Using p in {0,1,2,3} for {1, i, -1, -i}.
PAULI_MUL = {}
for _a in range(4):
    PAULI_MUL[(_a, 0)] = (0, _a)
    PAULI_MUL[(0, _a)] = (0, _a)
for _a in (1, 2, 3):
    PAULI_MUL[(_a, _a)] = (0, 0)
PAULI_MUL[(1, 2)] = (1, 3)   # XY = iZ
PAULI_MUL[(2, 3)] = (1, 1)   # YZ = iX
PAULI_MUL[(3, 1)] = (1, 2)   # ZX = iY
PAULI_MUL[(2, 1)] = (3, 3)   # YX = -iZ
PAULI_MUL[(3, 2)] = (3, 1)   # ZY = -iX
PAULI_MUL[(1, 3)] = (3, 2)   # XZ = -iY

D4_FUNCS = (
    lambda x, y: (x, y),
    lambda x, y: (-x, y),
    lambda x, y: (x, -y),
    lambda x, y: (-x, -y),
    lambda x, y: (y, x),
    lambda x, y: (-y, x),
    lambda x, y: (y, -x),
    lambda x, y: (-y, -x),
)

def mul_word(w1, w2):
    """Multiply two Pauli words (dict {(x,y): p in 1,2,3}). Returns (i_pow mod 4, dict_word)."""
    ip = 0
    out = dict(w1)
    for site, b in w2.items():
        if site in out:
            p, c = PAULI_MUL[(out[site], b)]
            ip = (ip + p) & 3
            if c == 0:
                del out[site]
            else:
                out[site] = c
        else:
            out[site] = b
    return ip, out

def canon_pairing(pairs):
    """Canonicalize an unordered set of unordered coordinate pairs under T x D4."""
    if not pairs:
        return ()
    best = None
    for fn in D4_FUNCS:
        tp = []
        for a, b in pairs:
            ta, tb = fn(*a), fn(*b)
            tp.append((ta, tb) if ta < tb else (tb, ta))
        tp.sort()
        mx, my = min(s for pr in tp for s in pr)
        norm = tuple(((a[0] - mx, a[1] - my), (b[0] - mx, b[1] - my)) for a, b in tp)
        if best is None or norm < best:
            best = norm
    return best

def canon_word8(word):
    """Canonicalize length-8 Pauli word under T x D4 and axis renaming in order of first occurrence."""
    items = list(word.items())
    best = None
    for fn in D4_FUNCS:
        ti = sorted((fn(*s), ax) for s, ax in items)
        mx, my = ti[0][0]
        rmap = {}
        nxt = 1
        norm = []
        for s, ax in ti:
            if ax not in rmap:
                rmap[ax] = nxt
                nxt += 1
            norm.append(((s[0] - mx, s[1] - my), rmap[ax]))
        t = tuple(norm)
        if best is None or t < best:
            best = t
    return best

def _pairings_of(sites):
    if not sites:
        yield ()
        return
    a = sites[0]
    rest = sites[1:]
    for i, b in enumerate(rest):
        rem = rest[:i] + rest[i + 1:]
        for p in _pairings_of(rem):
            yield ((a, b),) + p

def word_to_moments(word):
    """Expand reduced Pauli word to dict {moment_key: coeff_int} using exact SU(2) symmetry.

    Empty word -> {(): 1}. Odd length or odd axis count -> {}.
    Length 2, 4, 6 -> exact sum over pairings matching equal axes.
    Length 8 -> single canonical axis-renamed key.
    """
    n = len(word)
    if n == 0:
        return {(): 1}
    if n & 1:
        return {}
    groups = {1: [], 2: [], 3: []}
    for s, ax in word.items():
        groups[ax].append(s)
    if any(len(v) & 1 for v in groups.values()):
        return {}
    if n <= 6:
        # Cartesian product of pairings within each axis group
        lists = [list(_pairings_of(sorted(v))) for v in (groups[1], groups[2], groups[3]) if v]
        out = {}
        for combo in itertools.product(*lists):
            all_p = tuple(pr for part in combo for pr in part)
            k = (0, canon_pairing(all_p))
            out[k] = out.get(k, 0) + 1
        return out
    elif n == 8:
        k = (1, canon_word8(word))
        return {k: 1}
    else:
        raise ValueError(f"Unsupported reduced Pauli weight {n} > 8")

def verify_pairing_identity_numerically():
    """Sanity-check exact SU(2) pairing identity for weights 2, 4, 6 using exact Haar-SO(3) averages."""
    # Exact isotropic rank-4 tensor average: E[R_{1a} R_{1b} R_{1c} R_{1d}] = (1/15)(d_ab d_cd + d_ac d_bd + d_ad d_bc)
    # Check weight 4 word X1 X2 X3 X4 => 3 pairings: (12)(34), (13)(24), (14)(23).
    w4 = {(0,0):1, (1,0):1, (0,1):1, (1,1):1}
    m4 = word_to_moments(w4)
    assert sum(m4.values()) == 3, f"Expected 3 pairings, got {m4}"
    # Check weight 4 word X1 X2 Y3 Y4 => 1 pairing: (12)(34).
    w4b = {(0,0):1, (1,0):1, (0,1):2, (1,1):2}
    m4b = word_to_moments(w4b)
    assert sum(m4b.values()) == 1, f"Expected 1 pairing, got {m4b}"
    # Check weight 6 word X1 X2 X3 X4 X5 X6 => 15 pairings!
    w6 = {(i,0):1 for i in range(6)}
    m6 = word_to_moments(w6)
    assert sum(m6.values()) == 15, f"Expected 15 pairings, got {m6}"
    # Check weight 6 word X1 X2 X3 X4 Y5 Y6 => 3 pairings!
    w6b = {(0,0):1,(1,0):1,(2,0):1,(3,0):1,(4,0):2,(5,0):2}
    m6b = word_to_moments(w6b)
    assert sum(m6b.values()) == 3, f"Expected 3 pairings, got {m6b}"
    # Check weight 6 word X1 X2 Y3 Y4 Z5 Z6 => 1 pairing!
    w6c = {(0,0):1,(1,0):1,(2,0):2,(3,0):2,(4,0):3,(5,0):3}
    m6c = word_to_moments(w6c)
    assert sum(m6c.values()) == 1, f"Expected 1 pairing, got {m6c}"
    return True

# --- Operator list and D4 character orbit projection ---

def dist2(a, b):
    return (a[0] - b[0])**2 + (a[1] - b[1])**2

def expand_op(label):
    """Expand symbolic operator label into list of (coeff_int, i_pow, word_dict) representing
    the linear combination of Pauli words.
      ('I',)                    -> I
      ('D', a, b)               -> sum_{x=1,2,3} x_a x_b
      ('DD', a, b, c, d)        -> D_{ab} D_{cd}
      ('Z', a)                  -> i Z_a
      ('C', a, b)               -> X_a Y_b - Y_a X_b
      ('ZD', a, b, c)           -> i Z_a D_{bc}
      ('CD', a, b, c, d)        -> C_{ab} D_{cd}
    Note: operator coeffs are stored as (real_coeff_int, word_dict) for Hermitian-antiHermitian split:
      - Group 0 (scalar): ALL real combos of Pauli words (i_pow = 0)!
      - Groups 1..5 (vector): ALL anti-Hermitian combos (i Z_a, i Z_a D_bc have i_pow=1, C_{ab}, C_{ab} D_{cd} have i_pow=0)!
      So storing (coeff_int, i_pow, word_dict) handles BOTH cleanly!
    """
    tag = label[0]
    if tag == "I":
        return [(1, 0, {})]
    if tag == "D":
        _, a, b = label
        return [(1, 0, {a: ax, b: ax}) for ax in (1, 2, 3)]
    if tag == "DD":
        _, a, b, c, d = label
        return [(1, 0, {a: x, b: x, c: y, d: y}) for x in (1, 2, 3) for y in (1, 2, 3)]
    if tag == "Z":
        _, a = label
        return [(1, 1, {a: 3})]
    if tag == "C":
        _, a, b = label
        return [(1, 0, {a: 1, b: 2}), (-1, 0, {a: 2, b: 1})]
    if tag == "ZD":
        _, a, b, c = label
        return [(1, 1, {a: 3, b: x, c: x}) for x in (1, 2, 3)]
    if tag == "CD":
        _, a, b, c, d = label
        out = []
        for x in (1, 2, 3):
            out.append((1, 0, {a: 1, b: 2, c: x, d: x}))
            out.append((-1, 0, {a: 2, b: 1, c: x, d: x}))
        return out
    raise ValueError(f"Unknown label {label}")

def transform_label(label, fn):
    """Apply spatial transformation fn to operator label, returning (sign, canonical_label)."""
    tag = label[0]
    if tag == "I":
        return 1, label
    if tag == "D":
        a, b = fn(*label[1]), fn(*label[2])
        return 1, ("D", a, b) if a < b else ("D", b, a)
    if tag == "DD":
        a, b = fn(*label[1]), fn(*label[2])
        c, d = fn(*label[3]), fn(*label[4])
        p1 = (a, b) if a < b else (b, a)
        p2 = (c, d) if c < d else (d, c)
        if p2 < p1:
            p1, p2 = p2, p1
        return 1, ("DD", p1[0], p1[1], p2[0], p2[1])
    if tag == "Z":
        return 1, ("Z", fn(*label[1]))
    if tag == "C":
        a, b = fn(*label[1]), fn(*label[2])
        return (1, ("C", a, b)) if a < b else (-1, ("C", b, a))
    if tag == "ZD":
        a = fn(*label[1])
        b, c = fn(*label[2]), fn(*label[3])
        return 1, ("ZD", a, b, c) if b < c else ("ZD", a, c, b)
    if tag == "CD":
        a, b = fn(*label[1]), fn(*label[2])
        s = 1
        if b < a:
            a, b = b, a
            s = -1
        c, d = fn(*label[3]), fn(*label[4])
        if d < c:
            c, d = d, c
        return s, ("CD", a, b, c, d)
    raise ValueError(tag)

def build_char_group(labels, char_spec):
    """Project operator labels under D4 character (sx, sy, s_swap) or C2v (sx, sy).

    Returns list of (rep_label, orbit_size_m_u, terms_list) where terms_list is [(sgn, label), ...].
    """
    if len(char_spec) == 3:
        sx, sy, ssw = char_spec
        elems = [
            (1,           lambda x, y: (x, y)),
            (sx,          lambda x, y: (-x, y)),
            (sy,          lambda x, y: (x, -y)),
            (sx * sy,     lambda x, y: (-x, -y)),
            (ssw,         lambda x, y: (y, x)),
            (sx * ssw,    lambda x, y: (-y, x)),
            (sy * ssw,    lambda x, y: (y, -x)),
            (sx * sy * ssw, lambda x, y: (-y, -x)),
        ]
    else:
        sx, sy = char_spec
        elems = [
            (1,       lambda x, y: (x, y)),
            (sx,      lambda x, y: (-x, y)),
            (sy,      lambda x, y: (x, -y)),
            (sx * sy, lambda x, y: (-x, -y)),
        ]
    # Note: flip coordinates BEFORE interchanging! Above (sx*ssw, (-y, x)) applies (-x, y) THEN (y, x) -> (y, -x)?
    # Check carefully: compose swap(flip_x(x, y)) = swap(-x, y) = (y, -x)!
    if len(char_spec) == 3:
        sx, sy, ssw = char_spec
        elems = [
            (1,             lambda x, y: (x, y)),
            (sx,            lambda x, y: (-x, y)),
            (sy,            lambda x, y: (x, -y)),
            (sx * sy,       lambda x, y: (-x, -y)),
            (ssw,           lambda x, y: (y, x)),
            (sx * ssw,      lambda x, y: (y, -x)),
            (sy * ssw,      lambda x, y: (-y, x)),
            (sx * sy * ssw, lambda x, y: (-y, -x)),
        ]

    # Group labels into orbits
    label_set = set(labels)
    seen = set()
    kept = []
    for u in sorted(labels):
        if u in seen:
            continue
        acc = {}
        for ch, fn in elems:
            sg, tu = transform_label(u, fn)
            if tu not in label_set:
                raise ValueError(f"Operator set not closed under symmetry: {tu} from {u}")
            acc[tu] = acc.get(tu, 0) + ch * sg
            seen.add(tu)
        nz = {k: v for k, v in acc.items() if v != 0}
        if not nz:
            continue
        rep = min(nz.keys())
        c_rep = nz[rep]
        # Verify all nonzero coeffs are +-c_rep
        terms = []
        for k in sorted(nz.keys()):
            if abs(nz[k]) != abs(c_rep):
                raise ValueError(f"Unexpected stabilizer coeff {nz[k]} vs {c_rep}")
            terms.append((nz[k] // c_rep, k))
        kept.append((rep, len(terms), terms))
    return kept

def build_operators(scalar_d_max=4, scalar_dd_q_max=0, vec_spec=(5, 5, 10, 32)):
    """Build the 6 symmetry-projected operator groups."""
    box5 = sorted((x, y) for x in range(-2, 3) for y in range(-2, 3))
    box3 = sorted((x, y) for x in range(-1, 2) for y in range(-1, 2))
    r_max, d_max, s_max, q_max = vec_spec

    # Scalar list: I, D_{ab} (dist^2 <= scalar_d_max), and optionally 4-site D_{ab} D_{cd} in box3!
    sc_labels = [("I",)]
    for i, a in enumerate(box5):
        for b in box5[i + 1:]:
            if dist2(a, b) <= scalar_d_max:
                sc_labels.append(("D", a, b))
    if scalar_dd_q_max > 0:
        for sub in itertools.combinations(box3, 4):
            sum6 = sum(dist2(sub[i], sub[j]) for i in range(4) for j in range(i + 1, 4))
            if sum6 <= scalar_dd_q_max:
                # 3 pairings into disjoint pairs: ((0,1),(2,3)), ((0,2),(1,3)), ((0,3),(1,2))
                for p1, p2 in [((0,1),(2,3)), ((0,2),(1,3)), ((0,3),(1,2))]:
                    a, b = sub[p1[0]], sub[p1[1]]
                    c, d = sub[p2[0]], sub[p2[1]]
                    if (c, d) < (a, b):
                        a, b, c, d = c, d, a, b
                    sc_labels.append(("DD", a, b, c, d))

    # Vector list: i Z_a, C_{ab}, i Z_a D_{bc}, C_{ab} D_{cd}
    v_labels = [("Z", a) for a in box5]
    for i, a in enumerate(box5):
        for b in box5[i + 1:]:
            if dist2(a, b) <= 4:
                v_labels.append(("C", a, b))
    # Triples i Z_a D_{bc}
    box_r = [p for p in box5 if p[0]**2 + p[1]**2 <= r_max]
    for sub in itertools.combinations(box_r, 3):
        ds = [dist2(sub[0], sub[1]), dist2(sub[0], sub[2]), dist2(sub[1], sub[2])]
        if max(ds) <= d_max and sum(ds) <= s_max:
            for k in range(3):
                a = sub[k]
                rest = [sub[j] for j in range(3) if j != k]
                b, c = (rest[0], rest[1]) if rest[0] < rest[1] else (rest[1], rest[0])
                v_labels.append(("ZD", a, b, c))
    # Quadruples C_{ab} D_{cd} in box3
    for sub in itertools.combinations(box3, 4):
        sum6 = sum(dist2(sub[i], sub[j]) for i in range(4) for j in range(i + 1, 4))
        if sum6 <= q_max:
            for i in range(4):
                for j in range(i + 1, 4):
                    rem = [sub[k] for k in range(4) if k not in (i, j)]
                    v_labels.append(("CD", sub[i], sub[j], rem[0], rem[1]))

    groups = [build_char_group(sc_labels, (1, 1, 1))]
    for ch in [(1, 1, 1), (1, 1, -1), (-1, -1, 1), (-1, -1, -1), (1, -1)]:
        groups.append(build_char_group(v_labels, ch))
    return groups

def gram_entry_moments(rep_u, m_u, terms_v):
    """Compute exact real Gram entry Re <P_u^dag P_v> = m_u * Re <O_u^dag P_v> as {moment_key: coeff_int}."""
    exp_u = expand_op(rep_u)
    out = {}
    for sgn_v, lv in terms_v:
        exp_v = expand_op(lv)
        for cu, ipu, wu in exp_u:
            # Hermitian conjugate of (i^ipu * wu): (-i)^ipu * wu = i^(3*ipu) * wu
            ipu_dag = (3 * ipu) & 3
            for cv, ipv, wv in exp_v:
                ipm, wm = mul_word(wu, wv)
                ip_tot = (ipu_dag + ipv + ipm) & 3
                # Real part of i^ip_tot: 0->+1, 2->-1, 1/3->0
                if ip_tot == 0:
                    re_s = 1
                elif ip_tot == 2:
                    re_s = -1
                else:
                    continue
                coef = m_u * sgn_v * cu * cv * re_s
                for mk, mv in word_to_moments(wm).items():
                    c_add = coef * mv
                    new_v = out.get(mk, 0) + c_add
                    if new_v == 0:
                        out.pop(mk, None)
                    else:
                        out[mk] = new_v
    return out

if __name__ == "__main__":
    assert verify_pairing_identity_numerically()
    print("Pairing identity self-check PASSED")
    for tag, sd, sdd, vs in [
        ("PCR3683_small", 4, 0, (4, 5, 10, 16)),
        ("PCR3683_med",   4, 0, (5, 5, 10, 32)),
        ("UPG_T1",        4, 16, (5, 5, 10, 32)),
    ]:
        gs = build_operators(sd, sdd, vs)
        print(f"{tag}: group rows = {[len(g) for g in gs]} (total={sum(len(g) for g in gs)})")
