#!/usr/bin/env python3
"""Markdown math, header, hygiene, and leak checker for PC-837."""
import argparse
import os
import re
import sys

if sys.flags.optimize != 0 or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    sys.stderr.write("REFUSED: optimized Python (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

LEAK_PATTERNS = [
    r"/pscratch/",
    r"/global/homes/",
    r"/global/cfs/",
    r"gho_[A-Za-z0-9]{20,}",
    r"ghp_[A-Za-z0-9]{20,}",
    r"sk-[A-Za-z0-9]{20,}",
    r"xhuang6",
]

EXPECTED_18_HEADERS = [
    "### Problem",
    "### Which open part does this address?",
    "### Earlier submissions this builds on",
    "### Result",
    "### Claim",
    "### Checker verdict",
    "### Materials",
    "### AI trajectory",
    "### Sources used",
    "### Tools used",
    "### AI models and settings",
    "### Harness",
    "### Approximate AI working time",
    "### Tokens or cost",
    "### Contributors",
    "### Notes",
    "### Confirmation",
    "### Credit consent",
]

def check_math_delims(text, label):
    errs = []
    # Strip fenced code blocks and inline backticks
    s = re.sub(r"```.*?```", "", text, flags=re.S)
    s = re.sub(r"`[^`\n]*`", "", s)
    # Count $$ first
    n_dd = s.count("$$")
    if n_dd % 2 != 0:
        errs.append(f"{label}: unbalanced $$ count={n_dd}")
    s_no_dd = s.replace("$$", "")
    # Count unescaped $
    n_d = len(re.findall(r"(?<!\\)\$", s_no_dd))
    if n_d % 2 != 0:
        errs.append(f"{label}: unbalanced $ count={n_d}")
    if re.search(r">\s*```math", text):
        errs.append(f"{label}: forbidden '> ```math' block")
    return errs

def check_issue_body(text):
    errs = []
    hdrs = [ln.strip() for ln in text.splitlines() if ln.startswith("### ")]
    if hdrs != EXPECTED_18_HEADERS:
        errs.append(f"Header mismatch: got {len(hdrs)} headers: {hdrs}")
    nested = [ln for ln in text.splitlines() if ln.startswith("#### ")]
    if nested:
        errs.append(f"Forbidden nested #### headers: {nested[:3]}")
    errs.extend(check_math_delims(text, "issue_body"))
    return errs

def check_repo_hygiene(root):
    errs = []
    pyc_count = 0
    leak_hits = 0
    forbidden_ext = (".pdf", ".tex", ".aux", ".bbl")
    for dp, dns, fns in os.walk(root):
        if ".git" in dp.split(os.sep):
            continue
        if "__pycache__" in dns:
            pyc_count += 1
        for fn in fns:
            full = os.path.join(dp, fn)
            if fn.endswith(".pyc") or fn.endswith(".pyo"):
                pyc_count += 1
            if fn.lower().endswith(forbidden_ext):
                errs.append(f"Forbidden redistributed file: {full}")
            if fn.endswith((".md", ".py", ".sh", ".cpp", ".json", ".jsonl", ".txt")):
                try:
                    txt = open(full, errors="ignore").read()
                except Exception:
                    continue
                for pat in LEAK_PATTERNS:
                    if pat == "xhuang6" and fn == "check_markdown.py":
                        continue
                    if re.search(pat, txt):
                        # Ignore check_markdown.py defining LEAK_PATTERNS
                        if fn == "check_markdown.py":
                            continue
                        leak_hits += 1
                        errs.append(f"Leak pattern '{pat}' in {os.path.relpath(full, root)}")
                if fn.endswith(".md"):
                    errs.extend(check_math_delims(txt, os.path.relpath(full, root)))
    print(f"PYC_COUNT={pyc_count} LEAK_HITS={leak_hits}")
    if pyc_count != 0:
        errs.append(f"PYC_COUNT={pyc_count}")
    return errs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--issue", default=None)
    args = ap.parse_args()
    errs = check_repo_hygiene(args.repo)
    if args.issue:
        errs.extend(check_issue_body(open(args.issue).read()))
    if errs:
        for e in errs:
            print("ERR:", e, file=sys.stderr)
        sys.exit(1)
    print("MARKDOWN_AND_HYGIENE_OK")

if __name__ == "__main__":
    main()
