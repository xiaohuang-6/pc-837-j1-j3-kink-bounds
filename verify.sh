#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "=== 1. Analytic SymPy + 80-dps Arb Proofs ==="
python3 -B scripts/prove_analytic.py

echo "=== 2. Exact Lower + Upper Certificate Verification & Thermodynamics ==="
python3 -B scripts/compute_thermodynamics.py

echo "=== 3. Dynamic Primary-Source Printed-PDF Audit ==="
python3 -B scripts/audit_literature.py

echo "=== 4. Zero-Warning ISO C++17 Cross-Check ==="
TMP_BIN="$(mktemp /tmp/pc837_cpp_XXXXXX)"
trap 'rm -f "$TMP_BIN"' EXIT
g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck.cpp -o "$TMP_BIN"
"$TMP_BIN" data/crosscheck_inputs.txt

echo "=== 5. Adversarial Tamper & Optimization-Flag Refusal Suite ==="
python3 -B tests/tamper_tests.py

echo "=== 6. SHA-256 Manifest Verification ==="
python3 -B scripts/verify_manifest.py --check "$ROOT"

echo "=== 7. Markdown Math & Leak Hygiene ==="
python3 -B scripts/check_markdown.py --repo "$ROOT"

echo "=== ALL_CHECKS_PASSED ==="
