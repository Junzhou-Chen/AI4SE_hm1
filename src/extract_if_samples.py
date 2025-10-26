# src/extract_if_samples.py
# -*- coding: utf-8 -*-
"""
Extract finetuning samples for the "if-condition recommendation" task.

Pipeline:
1) Walk Python files (skip test/build/venv, skip giant files, guard weird paths).
2) Try Tree-sitter to find functions and an inner if-statement.
3) On any parsing error, fall back to Python `ast`.
4) Build samples:
   - input  : function text with <extra_id_0> masking the condition
   - target : original condition text
"""

import argparse
import os
import re
import json
import hashlib
from pathlib import Path
from collections import defaultdict

# Tree-sitter (primary)
from tree_sitter import Parser, Language
import tree_sitter_python as tspython

# AST (fallback)
import ast

PY_LANG = Language(tspython.language())

TRIVIAL_RE = re.compile(r"^\s*(True|False|None)\s*$")
SENSITIVE_RE = re.compile(r"(password|secret|apikey|api_key|token|/home/|C:\\\\|/etc/)", re.I)

def sha1(x: str) -> str:
    return hashlib.sha1(x.encode("utf-8")).hexdigest()

def iter_py_files(root, max_files_per_repo=None, max_file_size=2_000_000):
    """Yield .py files; skip test/build/venv dirs and giant files."""
    count = 0
    for p in Path(root).rglob("*.py"):
        parts = [s.lower() for s in p.parts]
        if any(x in parts for x in ("tests", "test", "__pycache__", "build", "dist",
                                    "site-packages", "migrations", ".venv", "venv", "env")):
            continue
        if not p.is_file():
            continue
        try:
            if p.stat().st_size > max_file_size:
                continue
        except Exception:
            continue
        yield p
        count += 1
        if max_files_per_repo and count >= max_files_per_repo:
            break

# ---------- Tree-sitter path ----------
def collect_if_nodes(node):
    """DFS to collect all if_statement nodes under a node."""
    out = []
    stack = [node]
    while stack:
        n = stack.pop()
        if n.type == "if_statement":
            out.append(n)
        if n.children:
            stack.extend(n.children)
    return out

def ts_extract(code_bytes):
    """Return list of (masked_func, condition, function_text) using tree-sitter."""
    parser = Parser(PY_LANG)
    tree = parser.parse(code_bytes)
    root = tree.root_node

    def text(n):
        return code_bytes[n.start_byte:n.end_byte].decode("utf-8", errors="ignore")

    out = []
    stack = [root]
    while stack:
        n = stack.pop()
        if n.children:
            stack.extend(n.children)
        if n.type == "function_definition":
            func_text = text(n)
            if_nodes = collect_if_nodes(n)
            if not if_nodes:
                continue
            chosen = None
            for ifn in if_nodes:
                cond_node = ifn.child_by_field_name("condition")
                if cond_node is None:
                    continue
                cond = text(cond_node).strip()
                if cond:
                    chosen = (cond_node, cond); break
            if chosen is None:
                continue
            cond_node, condition = chosen
            before = code_bytes[n.start_byte:cond_node.start_byte].decode("utf-8", errors="ignore")
            after  = code_bytes[cond_node.end_byte:n.end_byte].decode("utf-8", errors="ignore")
            masked_func = f"{before}<extra_id_0>{after}"
            out.append((masked_func, condition, func_text))
    return out

# ---------- AST fallback ----------
class IfExtractor(ast.NodeVisitor):
    def __init__(self, src):
        self.src = src.splitlines(keepends=True)
        self.results = []

    def get_text(self, node):
        # Python >=3.8 has end_lineno/end_col_offset; guard if missing
        if not hasattr(node, "lineno") or not hasattr(node, "end_lineno"):
            return ""
        start = node.lineno - 1, getattr(node, "col_offset", 0)
        end   = node.end_lineno - 1, getattr(node, "end_col_offset", 0)
        lines = self.src[start[0]: end[0] + 1]
        if not lines:
            return ""
        lines[0] = lines[0][start[1]:]
        lines[-1] = lines[-1][: end[1]]
        return "".join(lines)

    def visit_FunctionDef(self, node):
        # find first If under this function
        func_text = self.get_text(node)
        chosen_if = None
        for n in ast.walk(node):
            if isinstance(n, ast.If) and n.test is not None:
                chosen_if = n
                break
        if chosen_if:
            cond_text = self.get_text(chosen_if.test).strip()
            if cond_text:
                ft = func_text
                # naive mask by slicing inside the function text
                full_text = ft
                # Build absolute slices within function text
                # We re-parse function text to locate first occurrence of cond_text
                idx = full_text.find(cond_text)
                if idx != -1:
                    masked = full_text[:idx] + "<extra_id_0>" + full_text[idx+len(cond_text):]
                    self.results.append((masked, cond_text, full_text))
        self.generic_visit(node)

def ast_extract(code_bytes):
    """Return list of (masked_func, condition, function_text) using Python AST."""
    try:
        src = code_bytes.decode("utf-8", errors="ignore")
    except Exception:
        return []
    try:
        tree = ast.parse(src)
    except Exception:
        return []
    vis = IfExtractor(src)
    vis.visit(tree)
    return vis.results

# ---------- Filters ----------
def count_tokens_for_condition(cond: str):
    toks = re.findall(
        r"[A-Za-z_]\w*|==|!=|<=|>=|<|>|and|or|not|in|is|[-+*/%]|\(|\)|\[|\]|\.|\"[^\"]*\"|'[^']*'|\d+",
        cond
    )
    return len(toks)

def good_condition(cond, min_tokens=1, max_tokens=256):
    if TRIVIAL_RE.match(cond): return False
    if SENSITIVE_RE.search(cond): return False
    n_tok = count_tokens_for_condition(cond)
    return (min_tokens <= n_tok <= max_tokens)

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos-dir", type=str, default="repos")
    ap.add_argument("--out-dir", type=str, default="data/processed")
    ap.add_argument("--max-per-repo", type=int, default=5000)
    ap.add_argument("--max-files-per-repo", type=int, default=None)
    ap.add_argument("--valid-ratio", type=float, default=0.1)
    ap.add_argument("--test-ratio", type=float, default=0.1)
    ap.add_argument("--min-condition-tokens", type=int, default=1)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    seen = set()
    per_repo_count = defaultdict(int)
    all_samples = []

    files_seen = funcs_found = ifs_found = kept = 0
    ts_errors = ast_used = 0

    repos_root = Path(args.repos_dir)
    for owner_dir in repos_root.iterdir():
        if not owner_dir.is_dir(): continue
        for repo_dir in owner_dir.iterdir():
            if not repo_dir.is_dir(): continue
            repo_slug = f"{owner_dir.name}/{repo_dir.name}"
            if per_repo_count[repo_slug] >= args.max_per_repo: continue

            for pyf in iter_py_files(repo_dir, max_files_per_repo=args.max_files_per_repo):
                try:
                    code = pyf.read_bytes()
                except Exception:
                    continue

                # try Tree-sitter first
                triples = []
                try:
                    triples = ts_extract(code)
                except Exception as e:
                    ts_errors += 1
                    if args.verbose and ts_errors <= 5:
                        print(f"[ts-error] {pyf}: {type(e).__name__}: {e}")
                    # fallback to AST
                    triples = ast_extract(code)
                    ast_used += 1

                files_seen += 1
                funcs_found += len({t[2] for t in triples})
                ifs_found += len(triples)

                for masked, cond, func_text in triples:
                    if not good_condition(cond, min_tokens=args.min_condition_tokens):
                        continue
                    key = sha1(masked + "||" + cond)
                    if key in seen: continue
                    seen.add(key)
                    per_repo_count[repo_slug] += 1
                    kept += 1
                    all_samples.append({
                        "repo": repo_slug,
                        "path": str(pyf.relative_to(repo_dir)),
                        "masked_function": masked,
                        "condition": cond,
                        "function_text": func_text,
                    })
                    if per_repo_count[repo_slug] >= args.max_per_repo:
                        break

    import random
    random.seed(42); random.shuffle(all_samples)

    n = len(all_samples)
    n_valid = int(n * args.valid_ratio)
    n_test  = int(n * args.test_ratio)
    valid_set = all_samples[:n_valid]
    test_set  = all_samples[n_valid:n_valid+n_test]
    train_set = all_samples[n_valid+n_test:]

    def dump_jsonl(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump_jsonl(os.path.join(args.out_dir, "finetune_train.jsonl"), train_set)
    dump_jsonl(os.path.join(args.out_dir, "finetune_valid.jsonl"), valid_set)
    dump_jsonl(os.path.join(args.out_dir, "finetune_test.jsonl"), test_set)

    print(f"Saved: train={len(train_set)}, valid={len(valid_set)}, test={len(test_set)}")
    if args.verbose:
        print(f"[stats] files_seen={files_seen} funcs_found~={funcs_found} ifs_found={ifs_found} kept={kept} ts_errors={ts_errors} ast_used={ast_used}")

if __name__ == "__main__":
    main()

'''
python -u src/extract_if_samples.py --repos-dir repos --out-dir data/processed \
  --max-files-per-repo 200 --min-condition-tokens 1 --verbose
'''