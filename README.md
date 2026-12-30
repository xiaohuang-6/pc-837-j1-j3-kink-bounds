# PC-837 — Certified Thermodynamic Bounds, Slope/Kink Limits, and Periodic $4\times 4$ ED Audit for the Square-Lattice Spin-$1/2$ $J_1$–$J_3$ Antiferromagnet

**Problem:** [PC-837 · Ground-state energy kink in the square-lattice spin-1/2 J1–J3 antiferromagnet](https://openrsi.foundation/openrsi-physics/commons/p/PC-000837/)

**Status:** Rigorous, falsifiable **partial result**. Whether a strictly positive kink $e'_-(g_\star) > e'_+(g_\star)$ exists in $(0.65, 0.90)$ remains **open**.

## Building on Prior Work

This submission explicitly builds on:
- Proposal **`#38`** (Yi Tang, Beijing Normal University)
- Accepted Grade-B partial result **`PCR-3683`** (`#3683`, Huai-Ming Yu & Qingyun Qian, accepted 2026-12-20), which certified $e(0) > -0.691667$, $e(0.32) > -0.593226$, $e(0.41) > -0.583293$, six Gaussian-integer $2\times 2$-cell upper lines ($U(0.75) = -0.58353725$), negative slopes on $[0.74945, 0.90]$ ($e'_-(0.75) < -0.000718$), total jump bounds $V(0.65) < 0.835227$ and $V(0.75) < 0.690949$, and $a < -0.0333$ on $[0.65, 0.90]$.
- Primary papers by Liu et al. (`arXiv:2309.13301v2`), Wu et al. (`arXiv:2205.07910v2`), O'Brien & Fradkin (`arXiv:2606.00211v2`), Günal, Zhao & Keleş (`arXiv:2610.26135v1`), Chadha et al. (`arXiv:2611.03241v1`), Wang et al. (`arXiv:2310.05844`), and Scheer et al. (`arXiv:2410.00810`).

## Headline Results

Every lower and upper bound below is **100% independently certified** from scratch in `./verify.sh` (exact unbounded Python integers for all 12 NPA-SOS lower certificates; 80-dps `python-flint` Arb balls for all 15 complex-unitary $2\times 2$-cell upper circuits and the $W=4, \chi=4$ strip+seam MPS; exact `Fraction` rational arithmetic for all thermodynamic consequences).

| Quantity | `PCR-3683` (`#3683`, prior) | This submission (independent) | Improvement |
|---|---:|---:|---:|
| $e(0)$ lower bound | `-0.691667` | **`-0.691634`** | `+0.000033` |
| $e(0.32)$ lower bound | `-0.593226` | **`-0.590991`** | `+0.002235` |
| $e(0.41)$ lower bound | `-0.583293` | **`-0.582893`** | `+0.000400` |
| Lower-bound couplings certified | `3` (`0, 0.32, 0.41`) | **`12`** (`0..0.90`) | `+9` |
| $e(0.00)$ upper bound | `-0.360738` (envelope) | **`-0.650306`** | `-0.289568` |
| $e(0.65)$ upper bound | `-0.545851` (envelope) | **`-0.549737`** | `-0.003886` |
| $e(0.75)$ upper bound | `-0.58353725` | **`-0.583536`** | `+0.000001` |
| Negative-slope threshold $g_{\mathrm{neg}}$ | `0.74945` | **`0.74852`** | `-0.00093` |
| Positive-slope threshold $g_{\mathrm{pos}}$ | not stated | **`0.18346`** ($e'_+(0) > +0.185359$) | new |
| $e'_-(0.75)$ upper bound | `-0.000718` | **`-0.001892`** | `2.64x` stronger |
| $e'_-(0.757)$ upper bound | `-0.009465` | **`-0.010615`** | `-0.001150` |
| $e'_-(0.84)$ upper bound | `-0.098061` | **`-0.106089`** | `-0.008028` |
| $e'_-(0.90)$ upper bound | `-0.147975` | **`-0.159370`** | `-0.011395` |
| Total jump $V(0.65, 0.90)$ | `< 0.835227` | **`< 0.816648`** | `-0.018579` |
| Total jump $V(0.75, 0.90)$ | `< 0.690949` | **`< 0.689742`** | `-0.001207` |
| NN correlation $a$ on $[0.65, 0.90]$ | `< -0.0333` | **`< -0.033329`** | `-0.000029` |
| Dynamic PDF audit | — | **`18` calc (`4` flagged), `12` manual** | Flags: `AUD-11, AUD-14, AUD-15, AUD-16` |

### Key Primary-Source Audit Finding (`AUD-11..16`)

Our exact periodic $4\times 4$ ED (`data/ed_4x4_audit.json`, Slurm job `64173838`) reproduces Liu et al. (`arXiv:2309.13301v2`, Appendix C, Fig. 18b) at $J_3 = 0$ ($J_2 = 0.6250$, $d^2(E/N)/dJ_2^2 = -5.1325$ vs printed $0.626$). However, at $J_2 = 0$, the printed periodic $4\times 4$ peak $J_3 \approx 0.757$ ($d^2(E/N)/dJ_3^2 \approx -7.6$) matches **neither** the 16-unique-bond convention ($J_3 = 1.0050$, $-4.0680$) **nor** the 32-double-counted-bond convention ($J_3 = 0.5000$, $-16.0539$) **nor** a $4\times 4$ cylinder ($J_3 = 0.9650$, $-1.4148$). Only an empirical $(4/3)H_3$ scaling reproduces all 8 curves of Fig. 18(a)+(b) simultaneously to ~1%. Reported neutrally (exact origin in Liu et al.'s code cannot be determined from the PDF alone); this reinforces why `PC-837`'s $L \ge 6$ requirement is essential.

## Reproduction

Run from the repository root with a standard Python 3 environment (`sympy`, `python-flint`, `numpy`) and `g++`:

```bash
./verify.sh
```

`verify.sh` refuses `-O` and `PYTHONOPTIMIZE=1` with exit code `2` and executes:
1. `scripts/prove_analytic.py` — SymPy + 80-dps Arb proof of Theorem 1 (`data/analytic_results.json`)
2. `scripts/compute_thermodynamics.py` — from-scratch verification of every certificate in `certs/` + exact rational envelope (`data/certified_bounds.json`, `data/crosscheck_inputs.txt`)
3. `scripts/audit_literature.py` — dynamic printed-PDF & prior-submission audit (`data/audit_report.json`)
4. `cpp/crosscheck.cpp` — zero-warning ISO C++17 (`-std=c++17 -O2 -Wall -Wextra -Werror`) cross-check
5. `tests/tamper_tests.py` — `52/52` adversarial tamper and optimization-flag refusal tests
6. `scripts/verify_manifest.py --check` — SHA-256 manifest verification
7. `scripts/check_markdown.py --repo .` — math delimiter, forbidden-file, `.pyc`, and leak hygiene

## Repository Layout

- `proof.md` — self-contained proof of Theorems 1–4 and the periodic $4\times 4$ ED audit
- `certs/` — exact integer NPA-SOS lower certificates (`npa_*.json`), complex-unitary $2\times 2$-cell upper certificates (`upper2x2_*.json`), and $W=4, \chi=4$ strip+seam MPS certificate (`upper_w4_chi4_g0p0.json`)
- `scripts/` — analytic prover, basis algebra, exact verifiers, thermodynamic calculator, literature audit, manifest & hygiene checks
- `cpp/crosscheck.cpp` — independent zero-dependency ISO C++17 cross-check
- `tests/tamper_tests.py` — 52-test adversarial tamper suite
- `data/` — generated certified JSON outputs and `ed_4x4_audit.json`
- `sources.md` — inspected references (no PDFs or `.tex` sources redistributed)
- `log.md`, `trace/events.jsonl` — chronological work log and redacted `pc-trace/1` provenance
- `LICENSE` — Apache-2.0 for code, CC BY 4.0 for text/data
