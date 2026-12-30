# PC-837 — Certified Thermodynamic Bounds, Slope/Kink Limits, and Periodic $4\times 4$ ED Audit for the Spin-$1/2$ Square-Lattice $J_1$–$J_3$ Antiferromagnet

**Status: Partial result.** This proof does **not** establish whether a derivative jump (kink) $e'_-(g_\star) > e'_+(g_\star)$ exists in $(0.65, 0.90)$, nor does it establish differentiability throughout $(0.65, 0.90)$. That microscopic question remains strictly **open**.

All proofs below build explicitly on prior accepted partial result **`PCR-3683`** (`#3683`, Huai-Ming Yu & Qingyun Qian, accepted 2026-12-20) and proposal **`#38`** (Yi Tang), upgrading the certified relaxation with 4-site scalar operators $D_{ab} D_{cd}$, expanding certified lower bounds from 3 couplings to 12 couplings across $[0, 0.90]$, certifying independent complex-unitary $2\times 2$-cell circuits and an infinite-strip $W=4$ MPS + 4-site seam unitary in 80-dps `python-flint` Arb arithmetic, and uncovering a quantitative convention discrepancy in the widely cited periodic $4\times 4$ exact-diagonalization curvature peak of Liu et al. (`arXiv:2309.13301v2`, Appendix C, Fig. 18).

---

## 1. Model, Thermodynamic Limit, and Concavity

Set $J_1 = 1$, $J_2 = 0$, $J_3 = g \in \mathbb{R}$, and $\mathbf{S}_r = \frac{1}{2}\boldsymbol{\sigma}_r$. On any even torus $\Lambda_L = (\mathbb{Z}/L\mathbb{Z})^2$ with $L \ge 6$ (each undirected bond counted once), define the per-site bond operators
$$
A_L = \frac{1}{L^2} \sum_{r \in \Lambda_L} \sum_{a \in \{\hat x, \hat y\}} \mathbf{S}_r \cdot \mathbf{S}_{r+a}, \qquad
B_L = \frac{1}{L^2} \sum_{r \in \Lambda_L} \sum_{a \in \{\hat x, \hat y\}} \mathbf{S}_r \cdot \mathbf{S}_{r+2a},
$$
so that $H_L(g)/L^2 = A_L + g B_L$ and $e_L(g) = \lambda_{\min}(A_L + g B_L)$. Note why $L \ge 6$ is essential: on $L=4$, $r + 2a \equiv r - 2a \pmod 4$, collapsing each pair of $J_3$ bonds into a single pair and leaving only $16$ distinct $J_3$ bonds rather than $32$.

### Theorem 1 (Analytic Foundations, Tiling Existence, and Clausius–Clapeyron Identities)

Verified symbolically in `scripts/prove_analytic.py` (`data/analytic_results.json`) and cross-checked in ISO C++17 (`cpp/crosscheck.cpp`):

1. **Bond spectrum and swap identity.** On two spin-$1/2$ sites, $\mathbf{S}_i \cdot \mathbf{S}_j = \frac{1}{2} P_{ij} - \frac{1}{4} I$, where $P_{ij}$ is the spin swap operator ($P_{ij}^2 = I$), yielding exact spectrum $\{-3/4 \text{ (mult. 1)}, +1/4 \text{ (mult. 3)}\}$ and operator norm $\|\mathbf{S}_i \cdot \mathbf{S}_j\|_{\mathrm{op}} = 3/4$.
2. **Thermodynamic limit by $m\times m$ tiling.** Partition $\Lambda_L$ into $k^2 = \lfloor L/m \rfloor^2$ disjoint open $m\times m$ squares ($m \ge 5$) plus at most $L^2 - k^2 m^2 < 2mL$ uncovered sites. Each $m\times m$ box loses $2m$ internal nearest-neighbor bonds and $4m$ internal third-neighbor bonds across its boundary. Using $\|\mathbf{S}_i\cdot\mathbf{S}_j\|_{\mathrm{op}} = 3/4$:
   - *Lower bound:* $e_L(g) \ge \frac{k^2 m^2}{L^2} e_{\mathrm{box}}(m, g) - \frac{3}{2}\!\left(\frac{1}{m} + \frac{2m}{L}\right) - 3|g|\!\left(\frac{1}{m} + \frac{m}{L}\right)$.
   - *Upper bound:* Tensoring $k^2$ independent open-box ground states with maximally mixed uncovered spins (zero expectation on all cross-boundary bonds whenever each box ground state is a spin singlet with $\langle\mathbf{S}_i\rangle = 0$) gives $e_L(g) \le \frac{k^2 m^2}{L^2} e_{\mathrm{box}}(m, g)$. (Even without assuming $S=0$, the boundary operator-norm bound gives the same vanishing discrepancy as $m\to\infty$.)
   - Hence $\limsup_L e_L(g) - \liminf_L e_L(g) \to 0$ as $m \to \infty$, proving that $e(g) = \lim_{L\to\infty,\,L\text{ even}} e_L(g)$ exists and is finite and concave (as the pointwise limit of concave minima of affine functions).
3. **Supporting-line and kink equivalence.** Let $K = \bigcap_{L_0} \overline{\{(\langle\psi|A_L|\psi\rangle, \langle\psi|B_L|\psi\rangle) : L \ge L_0\text{ even},\, \|\psi\|=1\}} \subset [-3/4, 1/4]^2$. Then $K$ is compact and $e(g) = \min_{(a,b)\in K}(a + g b)$ (as also noted in `PCR-3683`). For every $g$, the set of active slopes $b$ among minimizers $(a,b)\in K$ lies in $[e'_+(g), e'_-(g)]$, with endpoints achieved by limiting minimizers as $h \downarrow 0$ from $g\pm h$. Consequently,
   $$
   \lim_{h\downarrow 0} \frac{2e(g_\star) - e(g_\star - h) - e(g_\star + h)}{h} = e'_-(g_\star) - e'_+(g_\star),
   $$
   and at any kink with one-sided limiting expectations $(a_\pm, b_\pm)$, the Clausius–Clapeyron relation holds:
   $$
   a_+ - a_- = g_\star (b_- - b_+).
   $$
4. **Decoupling bounds.** Partitioning $\Lambda_L$ ($L$ even, $L/2$ either even or odd) into the four coordinate-parity sublattices splits $B_L$ into four disjoint nearest-neighbor square tori of side $L/2$. Therefore every $(a,b) \in K$ obeys $a \ge e(0)$ and $b \ge e(0)$, which implies $(1+g)e(0) \le e(g) \le g e(0)$ for all $g \ge 0$ and $\lim_{g\to\infty} e(g)/g = e(0)$.
5. **Elementary benchmarks (exact).**
   - *5-spin star Casimir:* Writing $T = \sum_{j=1}^4 \boldsymbol{\sigma}_j$ and $D = \boldsymbol{\sigma}_0 \cdot T$, exact Pauli algebra gives $D^2 + D = T^2$ with $\lambda_{\min}(D) = -3$ (verified on all $32$ basis states in `SymPy` and C++17). Double-counting removal gives $a, b \ge -3/4$.
   - *$2\times 2$ diagonal-triplet singlet:* The state $|T^+ T^-\rangle + |T^- T^+\rangle - |T^0 T^0\rangle$ on diagonals $(0,3)$ and $(1,2)$ has exact $\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle_{\mathrm{NN}}$ average $-1/2$ per site and identically zero single-spin expectations $\langle \mathbf{S}_i \rangle = 0$ on all four sites, giving $e(g) \le -1/2$ for all $g$.
   - *Classical limit ($S\to\infty$):* Exact Lifshitz point at $g_c = 1/4$ separating Néel $(\pi,\pi)$ ($e_{\mathrm{cl}} = g/2 - 1/2$, $d^2 e_{\mathrm{cl}}/dg^2 = 0$) from diagonal spiral $(q,q)$ with $\cos q = -1/(4g)$ ($e_{\mathrm{cl}} = -g/2 - 1/(16g)$, $a_{\mathrm{cl}} = -1/(8g)$, $b_{\mathrm{cl}} = -1/2 + 1/(16g^2)$, $d^2 e_{\mathrm{cl}}/dg^2 = -1/(8g^3)$). At $g_c = 1/4$ the energy is $C^1$-smooth with curvature jump $-8$; its peak lies at $g_{\mathrm{peak}} = \sqrt{2}/4 \approx 0.353553$, $e_{\mathrm{peak}} = -\sqrt{2}/4$. (Non-rigorous LSWT $1/S$ benchmark is tabulated strictly for orientation: $e_{\mathrm{LSWT}}(0) = -0.657947$, $e_{\mathrm{LSWT}}(0.75) = -0.601181$, $e_{\mathrm{LSWT}}(0.90) = -0.674729$.)

---

## 2. Exact Integer $\mathrm{SU}(2)\times D_4\times T$ NPA-SOS Lower Bounds

### Theorem 2 (Exact Lower-Bound Certificates)

This construction follows the symmetry-projected sum-of-squares framework of Yu & Qian (`PCR-3683`, `#3683`) — and the invariant bootstrap tradition of Wang et al. (`arXiv:2310.05844`) and Scheer et al. (`arXiv:2410.00810`) — and **extends** the scalar ($A_1$) operator block with 4-site singlet products $D_{ab} D_{cd}$ (`scalar_dd_q_max = 16`, lifting group 0 from `19` to `44` rows).

1. **Injectivity on every even $L \ge 6$ torus.** Every operator in our basis lives inside the $5\times 5$ box $\{-2, -1, 0, 1, 2\}^2$ (coordinate span $4$). For every pair $(P_u, P_v)$ in any group, the product $O_u^\dagger O_v$ also lies strictly inside $\{-2, -1, 0, 1, 2\}^2$, which embeds **injectively** into $(\mathbb{Z}/L\mathbb{Z})^2$ for every $L \ge 5$ — in particular, for every even $L \ge 6$ with zero wraparound collisions.
2. **Exact symmetry averaging and moment compression (`scripts/npa_basis.py`).** Averaging any state on $\Lambda_L$ over translations $T$, square symmetry $D_4$, simultaneous global $\mathrm{SU}(2)$ spin rotations, and time reversal (conjugation by $\prod i Y_r$ times complex conjugation in the $Z$ basis) preserves $\langle A_L \rangle$ and $\langle B_L \rangle$. Odd-length Pauli words and words with odd multiplicity of any axis vanish identically. For reduced words of weight $2k \le 6$, the exact pairing identity expresses every word as an integer sum of canonical $T\times D_4$-reduced paired moments (each in $[-1, 1]$). For weight $8$, we retain the exact canonical $T\times D_4$ axis-renamed Pauli word (again a Hermitian involution on $8$ distinct sites, so expectation in $[-1, 1]$).
3. **Six character-projected groups.** Writing $D_{ab} = \sum_{\alpha=X,Y,Z}\alpha_a\alpha_b$ and $C_{ab} = X_a Y_b - Y_a X_b$, group 0 uses character $(+,+,+)$ on $\{I, D_{ab}\text{ (}d^2\le 4\text{)}, D_{ab} D_{cd}\text{ in }\{-1,0,1\}^2\text{ (}\sum_6 d^2 \le 16\text{)}\}$, and groups $1,\dots,5$ use characters $(+,+,+)$, $(+,+,-)$, $(-,-,+)$, $(-,-,-)$, $(+,-)$ on $\{iZ_a, C_{ab}, iZ_a D_{bc}, C_{ab} D_{cd}\}$ with specification $(r, d, s, q)$. For every projected orbit representative $P_u$ with orbit size $m_u$, $\mathrm{Re}\langle P_u^\dagger P_v\rangle = m_u \mathrm{Re}\langle O_u^\dagger P_v\rangle$ holds identically by $D_4$ invariance.
4. **Zero-trust integer verification (`scripts/verify_npa_cert.py`).** Each certificate stores little-endian `int64` matrices $F_g$ (`zlib` + `base85`) and an even positive denominator $N$. Expanding $\mathcal{Q} = \sum_{g=0}^5 \sum_j \| \sum_u (F_{g,uj}/N) P_{g,u} |\psi\rangle \|^2 \ge 0$ in **exact unbounded Python integers** (scaled by $N^2 t_{\mathrm{den}}$) and subtracting $\langle A_L + t B_L \rangle = \frac{3}{2}(m_1 + t m_2)$ yields
   $$
   \mathcal{Q} - \langle A_L + t B_L \rangle = C + \sum_{\nu} r_\nu m_\nu \ge 0 \implies e_L(t) \ge -C - \sum_{\nu} |r_\nu|.
   $$
   Because $|m_\nu| \le 1$ on every even $L \ge 6$ torus, verifying the strict rational inequality $-(C + \sum_\nu |r_\nu|) > c_t$ requires zero floating-point arithmetic, zero SDP solver trust, and zero finite-size extrapolation.

**Auxiliary patch-RDM experiment (superseded).** We also implemented and verified an exact integer $\mathrm{SU}(2)$ permutation patch-RDM verifier (`scripts/verify_lower_cert.py`, using Rump's preconditioned Gershgorin theorem in 80-dps Arb to prove strict positive-definiteness of joint $3\times 3 + 2\times 5$ patch operators; Slurm job `64172204`, `RC=0`). It certified $e(0) > -0.733264$, $e(0.32) > -0.610812$, $e(0.41) > -0.616629$, which are strictly dominated by our global NPA-SOS bounds and therefore retained as a documented comparison rather than placed in `certs/`.

### Certified Lower-Bound Table

| $t$ | Certificate | Spec `[sc_d, sc_dd_q, vec]` | Verified strict lower bound $e(t) >$ | Decimal | `PCR-3683` | $\Delta$ (us − prior) |
|---:|---|---|---:|---:|---:|---:|
| `0.00` (`0`) | `npa_t0.json` | `[4,16,(5, 5, 10, 32)]` | `-345817/500000` | `-0.691634` | `-0.691667` | `+0.000033` |
| `0.32` (`8/25`) | `npa_t8_25.json` | `[4,16,(5, 5, 10, 32)]` | `-590991/1000000` | `-0.590991` | `-0.593226` | `+0.002235` |
| `0.41` (`41/100`) | `npa_t41_100.json` | `[4,16,(5, 5, 10, 32)]` | `-582893/1000000` | `-0.582893` | `-0.583293` | `+0.000400` |
| `0.45` (`9/20`) | `npa_t9_20.json` | `[4,16,(5, 5, 10, 32)]` | `-584083/1000000` | `-0.584083` | — | new |
| `0.50` (`1/2`) | `npa_t1_2.json` | `[4,16,(5, 5, 10, 32)]` | `-593237/1000000` | `-0.593237` | — | new |
| `0.52` (`13/25`) | `npa_t13_25.json` | `[4,16,(5, 5, 10, 32)]` | `-299363/500000` | `-0.598726` | — | new |
| `0.60` (`3/5`) | `npa_t3_5.json` | `[4,16,(5, 5, 10, 32)]` | `-125973/200000` | `-0.629865` | — | new |
| `0.65` (`13/20`) | `npa_t13_20.json` | `[4,16,(5, 5, 10, 32)]` | `-130811/200000` | `-0.654055` | — | new |
| `0.70` (`7/10`) | `npa_t7_10.json` | `[4,16,(5, 5, 10, 32)]` | `-340313/500000` | `-0.680626` | — | new |
| `0.75` (`3/4`) | `npa_t3_4.json` | `[4,16,(5, 5, 10, 32)]` | `-354423/500000` | `-0.708846` | — | new |
| `0.84` (`21/25`) | `npa_t21_25.json` | `[4,16,(5, 5, 10, 32)]` | `-38143/50000` | `-0.762860` | — | new |
| `0.90` (`9/10`) | `npa_t9_10.json` | `[4,16,(5, 5, 10, 32)]` | `-800421/1000000` | `-0.800421` | — | new |

---

## 3. Exact 80-dps Arb Variational Upper Bounds

Every upper certificate proves $e(g) \le A + g B$ rigorously for all $g \ge 0$ by evaluating exact thermodynamic energy densities $(A, B)$ of an explicit normalized quantum state in 80-dps `python-flint` Arb ball arithmetic.

### Theorem 3a ($2\times 2$-Cell Diagonal-Phase + Complex-Unitary + Spiral Circuit, `scripts/verify_upper_2x2.py`)

Adapting the $2\times 2$-cell circuit construction of Yu & Qian (`PCR-3683`, `#3683`) — upgrading the local cell gate to a full **complex** $16\times 16$ unitary $U$ (which lowered $e(0.75)$ by $\approx 0.060$ relative to real-orthogonal $U$) and replacing Gaussian-integer error telescoping with exact 80-dps Arb unit-modulus and polar-factor verification:

1. Start from independent $2\times 2$ cells on a $(2M)\times(2M)$ torus ($M \ge 4$) in a real normalized state $w \in \mathbb{R}^{16}$, $\sum_a w_a^2 = 1$ (bits MSB→LSB: $(0,0), (1,0), (0,1), (1,1)$).
2. Apply commuting diagonal phase gates $T_0(a,c) = e^{i\theta_{ac}}$ (verified exact unit modulus in 80-dps Arb) on every right-directed cell edge (bra phase $T_0$, ket phase $T_0^*$) and the middle-bit-swapped gate $T_2(a,c) = T_0(\pi_{\mathrm{mid}}(a), \pi_{\mathrm{mid}}(c))$ on every up-directed edge.
3. Apply the exact unitary polar factor $U = U_{\mathrm{raw}} (U_{\mathrm{raw}}^\dagger U_{\mathrm{raw}})^{-1/2}$ to every cell, certified via 14 coupled Newton–Schulz iterations in 80-dps Arb with $\|U^\dagger U - I\|_\infty < 10^{-55}$.
4. Rotate each spin about $y$ by $\phi_x m + \phi_y n + \pi(x+y)$. Boundary wraparound mismatch affects only $O(M)$ bonds, giving $O(1/M)$ energy-per-spin cost that vanishes as $M\to\infty$.
5. Because adjacent cells share no common external neighbor, exterior phase gates trace out identically into $F_d(a,b) = \sum_k w_k^2 T_d(a,k) T_d(b,k)^*$, giving the exact factorized one-cell density $P_\emptyset(a,b) = w_a w_b \prod_{d=0}^3 F_d(a,b)$ and two-cell contraction $P_{\{d\}}(a,b) P_{\{d+1\}}(c,f) T_d(a,c) T_d(b,f)^*$. Internal bonds evaluate $-(X_i X_j + J_i J_j + Z_i Z_j)$ ($J = iY$, so $J_i J_j = -Y_i Y_j$); cross-cell bonds evaluate $\eta(C X_i - S Z_i) X_j - J_i J_j + \eta(S X_i + C Z_i) Z_j$ with $\eta = -1$ ($J_1$) and $\eta = +1$ ($J_3$). Exact Arb intervals verify $A < A_{\mathrm{up}}$, $B < B_{\mathrm{up}}$, and $A + g_{\mathrm{test}} B < e_{\mathrm{up}}$.

### Theorem 3b (Infinite-Strip $W=4$ MPS + 4-Site Seam Unitary, `scripts/verify_upper_cert.py`)

Adapting the infinite-strip + shallow-seam construction of Chadha et al. (`arXiv:2611.03241v1`, 2 Nov 2026) with a spiral gauge twist $(q_x, q_y)$ on a $W=4$ strip:
- The verifier takes the exact polar left-canonicalization of the $d=16$ matrices $A^{[s]} \in \mathbb{R}^{\chi\times\chi}$ in 80-dps Arb (`err < 1e-76`), checks strict uniqueness of the CPTP transfer-matrix fixed point via certified Arb LU inversion of $I - \mathcal{E} + |u\rangle\langle I|$, takes the exact polar orthogonalization of the 4-site seam unitary $R_{\mathrm{seam}} \in O(16)$, and computes the exact 8-qubit correlated pullback (`horiz_bond_exact`, verified against independent 8-qubit brute force to `diffA = 0.000e+00`, `diffB = 6.939e-18`).
- Our $W=4, \chi=4$ certificate (`certs/upper_w4_chi4_g0p0.json`, Slurm job `64172208`) certifies $e(0) \le -0.6064146$ rigorously; at $g \in [0, 1.2]$, our $2\times 2$-cell complex-unitary circuits are strictly tighter and dominate the envelope $U(g)$.

### Certified Upper-Bound Table

| $g_{\mathrm{test}}$ | Certificate | Method | $A_{\mathrm{up}}$ | $B_{\mathrm{up}}$ | Verified $e(g_{\mathrm{test}}) \le$ |
|---:|---|---|---:|---:|---:|
| `0.0` | `upper2x2_g0p0.json` | `2x2_circuit` | `-3251531/5000000` | `3770103/10000000` | `-0.6503062` |
| `0.32` | `upper2x2_g0p32.json` | `2x2_circuit` | `-6206881/10000000` | `515031/2500000` | `-0.5547641` |
| `0.41` | `upper2x2_g0p41.json` | `2x2_circuit` | `-2842087/5000000` | `287873/5000000` | `-0.5448118` |
| `0.50` | `upper2x2_g0p50.json` | `2x2_circuit` | `-5447769/10000000` | `46207/10000000` | `-0.5424666` |
| `0.52` | `upper2x2_g0p52.json` | `2x2_circuit` | `-2689913/5000000` | `-5437/625000` | `-0.5425062` |
| `0.60` | `upper2x2_g0p60.json` | `2x2_circuit` | `-157819/312500` | `-337423/5000000` | `-0.5455116` |
| `0.65` | `upper2x2_g0p65.json` | `2x2_circuit` | `-37822/78125` | `-1009463/10000000` | `-0.5497367` |
| `0.70` | `upper2x2_g0p70.json` | `2x2_circuit` | `-2948159/10000000` | `-478923/1250000` | `-0.5630128` |
| `0.75` | `upper2x2_g0p75.json` | `2x2_circuit` | `-2578033/10000000` | `-4343107/10000000` | `-0.5835364` |
| `0.80` | `upper2x2_g0p80.json` | `2x2_circuit` | `-2300671/10000000` | `-587699/1250000` | `-0.6061944` |
| `0.84` | `upper2x2_g0p84.json` | `2x2_circuit` | `-2119911/10000000` | `-196889/400000` | `-0.6254579` |
| `0.90` | `upper2x2_g0p90.json` | `2x2_circuit` | `-948327/5000000` | `-5179271/10000000` | `-0.6557998` |
| `0.95` | `upper2x2_g0p95.json` | `2x2_circuit` | `-435847/2500000` | `-668141/1250000` | `-0.6821260` |
| `1.00` | `upper2x2_g1p00.json` | `2x2_circuit` | `-95379/625000` | `-5505029/10000000` | `-0.7031093` |
| `1.20` | `upper2x2_g1p20.json` | `2x2_circuit` | `-1191879/10000000` | `-721741/1250000` | `-0.8120592` |
| `0.0` | `upper_w4_chi4_g0p0.json` | `w4_strip_seam` | `-3032073/5000000` | `4159351/10000000` | `-0.6064146` |

---

## 4. Thermodynamic Slope, Total-Variation (Kink), and Correlation Bounds

### Theorem 4 (Concavity Consequences)

Given verified lower bounds $\{e(t) > -c_t\}$ (with $0 \in \{t\}$) and verified affine upper envelope $U(g) = \min_k (A_k + B_k g) \ge e(g)$ for all $g \ge 0$, concavity of $e$ and the decoupling bound $b \ge e(0) > -c_0$ yield, for every $x > 0$:
$$
\max\!\left(-c_0,\; \max_{t > x}\frac{-c_t - U(x)}{t - x}\right)
\;\le\; e'_+(x) \;\le\; e'_-(x) \;\le\;
\min_{t < x}\frac{U(x) + c_t}{x - t}.
$$
For any subinterval $[x_1, x_2] \subset (0, \infty)$, monotonicity of one-sided derivatives implies by telescoping that the sum of **all** downward derivative jumps inside $[x_1, x_2]$ satisfies
$$
\sum_{g_\star \in [x_1, x_2]} \bigl(e'_-(g_\star) - e'_+(g_\star)\bigr) \;\le\; e'_-(x_1) - e'_+(x_2) \;\le\; V_{\mathrm{up}}(x_1, x_2).
$$
Furthermore, for every minimizing pair $(a, b) \in K$ at $g$, $a = e(g) - g b$ obeys
$$
\max\!\bigl(-c_0,\, -c_g - g\,\overline{s}(g)\bigr) \;\le\; a \;\le\; U(g) - g\,\underline{s}(g),
$$
where $\underline{s}(g), \overline{s}(g)$ are the strict lower and upper bounds on the slopes at $g$. Every inequality is computed in exact rational arithmetic (`fractions.Fraction` in `scripts/compute_thermodynamics.py`), rigorously rounded outward to 6 decimals, and independently cross-checked in ISO C++17 (`cpp/crosscheck.cpp`).

### Certified Thermodynamic Envelope & Comparison vs `PCR-3683`

- **Strict negative-slope threshold:** $g_{\mathrm{neg}} = 0.74852$ (`e'_-(g_neg) < -0.000002`), vs `PCR-3683`'s `0.74945`.
- **Strict positive-slope threshold:** $g_{\mathrm{pos}} = 0.18346$ (`e'_+(g_pos) > +0.000000`).
- **Total derivative jumps:** $V(0.65, 0.90) < 0.816648$ (vs `PCR-3683` `0.835227`), $V(0.75, 0.90) < 0.689742$ (vs `0.690949`).
- **Nearest-neighbor correlation ceiling on $[0.65, 0.90]$:** $a < -0.033329$ (vs `PCR-3683` `-0.0333`).

| $g$ | `UB` | `LB` | `e'_+ >` | `e'_- <` | `V(g, 0.90) <` | `a >` | `a <` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `-0.650306` | `-0.691634` | `+0.185359` | `+0.500001` | `1.191635` | `-0.691635` | `-0.650306` |
| `0.32` | `-0.554764` | `-0.590991` | `-0.213739` | `+0.427719` | `1.119353` | `-0.691635` | `-0.486367` |
| `0.41` | `-0.544812` | `-0.582893` | `-0.447649` | `+0.358103` | `1.049737` | `-0.691635` | `-0.361275` |
| `0.50` | `-0.542467` | `-0.593237` | `-0.644887` | `+0.269581` | `0.961215` | `-0.691635` | `-0.220023` |
| `0.52` | `-0.542506` | `-0.598726` | `-0.678724` | `+0.242425` | `0.934059` | `-0.691635` | `-0.189570` |
| `0.55` | `-0.542767` | — | `-0.691635` | `+0.209669` | `0.901303` | `-0.691635` | `-0.162368` |
| `0.60` | `-0.545512` | `-0.629865` | `-0.691635` | `+0.162427` | `0.854061` | `-0.691635` | `-0.130531` |
| `0.65` | `-0.549737` | `-0.654055` | `-0.691635` | `+0.125014` | `0.816648` | `-0.691635` | `-0.100174` |
| `0.68` | `-0.555350` | — | `-0.691635` | `+0.099003` | `0.790637` | `-0.691635` | `-0.085038` |
| `0.70` | `-0.563013` | `-0.680626` | `-0.691635` | `+0.068553` | `0.760187` | `-0.691635` | `-0.078868` |
| `0.72` | `-0.570676` | — | `-0.691635` | `+0.039412` | `0.731046` | `-0.691635` | `-0.072699` |
| `0.74945` | `-0.583297` | — | `-0.691635` | `-0.001191` | `0.690443` | `-0.691635` | `-0.064952` |
| `0.75` | `-0.583536` | `-0.708846` | `-0.691635` | `-0.001892` | `0.689742` | `-0.691635` | `-0.064810` |
| `0.757` | `-0.586576` | — | `-0.691635` | `-0.010615` | `0.681019` | `-0.691635` | `-0.063009` |
| `0.80` | `-0.606194` | — | `-0.691635` | `-0.063175` | `0.628459` | `-0.691635` | `-0.052887` |
| `0.84` | `-0.625458` | `-0.762860` | `-0.691635` | `-0.106089` | `0.585545` | `-0.673745` | `-0.044485` |
| `0.85` | `-0.630380` | — | `-0.691635` | `-0.115743` | `0.575891` | `-0.691635` | `-0.042491` |
| `0.90` | `-0.655800` | `-0.800421` | `-0.691635` | `-0.159370` | `0.532264` | `-0.656988` | `-0.033329` |
| `1.00` | `-0.708852` | — | `-0.691635` | `-0.231229` | — | `-0.691635` | `-0.017217` |

Subinterval total-jump ceilings $\sum_{g_\star \in [x_1, x_2]} (e'_-(g_\star) - e'_+(g_\star)) < V_{\mathrm{up}}(x_1, x_2)$:

| $[x_1, x_2]$ | Strict upper bound $V_{\mathrm{up}}(x_1, x_2)$ |
|---|---:|
| `[0.65, 0.90]` | `0.816648` |
| `[0.75, 0.90]` | `0.689742` |
| `[0.65, 0.70]` | `0.816648` |
| `[0.70, 0.75]` | `0.760187` |
| `[0.75, 0.80]` | `0.689742` |
| `[0.80, 0.85]` | `0.628459` |
| `[0.85, 0.90]` | `0.575891` |
| `[0.69, 0.71]` | `0.776319` |
| `[0.74, 0.76]` | `0.702846` |
| `[0.83, 0.85]` | `0.595706` |

---

## 5. Primary-Source Audit and Periodic $4\times 4$ ED Discrepancy (`AUD-11..16`)

`scripts/audit_literature.py` evaluates `18` dynamic calculation checks (zero hardcoded booleans; flags fire strictly when $|v_{\mathrm{comp}} - v_{\mathrm{printed}}| > \mathrm{tol}$) plus `12` `manual_reading_only` literature notes from directly downloaded PDFs/PNGs (`data/audit_report.json`).

**Major finding — periodic $4\times 4$ ED convention discrepancy (`data/ed_4x4_audit.json`, Slurm job `64173838`):**
Liu et al. (`arXiv:2309.13301v2`, Appendix C, Fig. 18a/b) report a periodic $4\times 4$ ED curvature peak at $J_3 \approx 0.757$ ($d^2(E/N)/dJ_3^2 \approx -7.6$) for $J_2 = 0$, $J_3 \approx 0.691$ for $J_2 = 0.3$, and $J_3 \approx 0.674$ for $J_2 = 0.5$ — a value cited in `PC-837`'s `best_known` summary and in `PCR-3683`.

Our exact Lanczos/full $4\times 4$ ED reproduces the $J_1$–$J_2$ ($J_3=0$) curve of Fig. 18(b) precisely ($J_2 = 0.6250$, $d^2(E/N)/dJ_2^2 = -5.1325$ vs printed $0.626$), confirming our Hamiltonian and finite-difference curvature normalization. However, for $J_3 \ne 0$:

| $J_2$ (Fig. 18a) | Printed peak | `PBC_uniqueJ3_16b` (16 bonds) | `PBC_doubleJ3_32b` (32 bonds) | Empirical $(4/3)H_3$ diagnostic | `CYL_4x4` |
|---:|---:|---:|---:|---:|---:|
| $0.0$ | $0.757$ | $1.0050$ ($-4.0680$) | $0.5000$ ($-16.0539$) | $0.7550$ ($-7.2144$) | $0.9650$ ($-1.4148$) |
| $0.1$ | $\approx 0.73$ | $0.9750$ ($-3.1483$) | $0.4850$ ($-12.5340$) | $0.7300$ ($-5.5974$) | $0.9300$ ($-1.3621$) |
| $0.3$ | $0.691$ | $0.9300$ ($-2.2489$) | $0.4650$ ($-8.9783$) | $0.7000$ ($-3.9910$) | $0.8600$ ($-1.2985$) |
| $0.5$ | $0.674$ | $0.9100$ ($-1.9474$) | $0.4550$ ($-7.7775$) | $0.6850$ ($-3.4594$) | $0.8000$ ($-1.3433$) |

| $J_3$ (Fig. 18b) | Printed peak | `PBC_uniqueJ3_16b` | `PBC_doubleJ3_32b` | Empirical $(4/3)H_3$ diagnostic |
|---:|---:|---:|---:|---:|
| $0.0$ | $0.626$ | $0.6250$ ($-5.1325$) | $0.6250$ ($-5.1325$) | $0.6250$ ($-5.1325$) |
| $0.1$ | $\approx 0.665$ | $0.6550$ ($-4.7396$) | $0.6800$ ($-4.5362$) | $0.6650$ ($-4.6524$) |
| $0.15$ | $\approx 0.68$ | $0.6650$ ($-4.6179$) | $0.7100$ ($-4.4450$) | $0.6800$ ($-4.5362$) |
| $0.2$ | $\approx 0.70$ | $0.6800$ ($-4.5362$) | $0.7400$ ($-4.4236$) | $0.7000$ ($-4.4662$) |

We report this neutrally: the exact origin of the effective $4/3$ factor in Liu et al.'s periodic $4\times 4$ ED data cannot be determined from the PDF alone (it is distinct from both the 16-unique-bond torus convention and the 32-double-counted-bond convention, and also distinct from a $4\times 4$ open-in-$x$ cylinder). In either case, it strongly underscores why `PC-837`'s requirement $L \ge 6$ and our wraparound-free thermodynamic certificates are essential.

Other primary-source checks pass cleanly within tolerance: classical Lifshitz $1/4$ (`AUD-01`), classical spiral pitch at $g=0.80$ (`AUD-02`, $0.601166\pi$), Chadha et al. Eq. (25) QMC relative gap (`AUD-03`, $0.20836\%$ vs printed $0.21\%$), `PCR-3683` arithmetic (`AUD-04..07`: $-0.00071838$, $59/52$, $2.85\times 10^{-8} < 10^{-6}$, $-0.0333009$), Wang et al. Table IX (`AUD-08..09`: $0.0018141$, $0.0126298$), and Anderson (1952) LSWT (`AUD-10`: $-0.657947$).

---

## 6. Verification & Scope

Run `./verify.sh` (with standard Python 3; `-O` and `PYTHONOPTIMIZE=1` are explicitly refused with exit code `2`). It executes: (1) `scripts/prove_analytic.py`, (2) `scripts/compute_thermodynamics.py` (verifying every certificate in `certs/` from scratch), (3) `scripts/audit_literature.py`, (4) zero-warning ISO C++17 `cpp/crosscheck.cpp` (`-std=c++17 -O2 -Wall -Wextra -Werror`), (5) `tests/tamper_tests.py` (`52/52` adversarial tamper and `-O`/`PYTHONOPTIMIZE=1` refusal cases), (6) `scripts/verify_manifest.py --check`, and (7) `scripts/check_markdown.py`.

**Scope limitation:** Establishing a strictly positive kink $e'_-(g_\star) > e'_+(g_\star)$ — or proving $C^1$ differentiability — on $(0.65, 0.90)$ remains **open**. Our bounds rule out zero or positive third-neighbor correlation branches on $[g_{\mathrm{neg}}, 0.90]$, shrink the total allowed downward derivative jump on every subinterval of $[0.65, 0.90]$, and bound the nearest-neighbor correlation $a$ rigorously from both sides, while leaving open whether two strictly decreasing branches cross or connect smoothly.
