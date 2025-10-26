import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

from tree_sitter import Parser
import tree_sitter_python as tspython


SENTINEL = "<extra_id_0>"
DEFAULT_EXCLUDES = {
    ".git", ".hg", ".svn", "__pycache__", ".venv", "venv", "env",
    "site-packages", "dist-info", "build", "dist", "node_modules"
}


def init_python_parser() -> Parser:
    """Create a tree-sitter parser for Python with defensive setup."""
    lang = tspython.language()  # provided by tree_sitter_python
    parser = Parser()
    parser.set_language(lang)
    return parser


def walk_functions(code_bytes: bytes, parser: Parser) -> List[str]:
    """Extract Python functions as raw text using tree-sitter."""
    tree = parser.parse(code_bytes)
    root = tree.root_node
    out: List[str] = []

    def text(n) -> str:
        return code_bytes[n.start_byte:n.end_byte].decode("utf-8", errors="ignore")

    # DFS traversal—simple and fast
    stack = [root]
    while stack:
        n = stack.pop()
        # push children
        # (n.children may be empty tuple; use reversed so we keep order)
        for c in reversed(getattr(n, "children", []) or []):
            stack.append(c)
        if n.type == "function_definition":
            out.append(text(n))
    return out


def sample_span(s: str, min_len: int, max_len: int) -> Tuple[str, str]:
    """
    Pick a random character span and replace with SENTINEL.
    We keep it character-based (token-free) for speed and fewer deps.
    """
    n = len(s)
    min_len = max(1, min_len)
    max_len = max(min_len, max_len)

    if n <= min_len * 2:
        mid = n // 2
        start = max(0, mid - min_len // 2)
        end = min(n, start + min_len)
    else:
        start = random.randint(0, max(0, n - min_len - 1))
        span_len = random.randint(min_len, min(max_len, n - start))
        end = start + span_len

    removed = s[start:end]
    masked = s[:start] + SENTINEL + s[end:]
    return masked, removed


def iter_py_files(root: Path, excludes: Iterable[str]) -> Iterable[Path]:
    """Yield .py files under root, skipping common third-party/artefact dirs."""
    excludes = set(excludes)
    for path in root.rglob("*.py"):
        # skip if any parent folder is in excludes
        parts = set(p.name for p in path.parents)
        if parts & excludes:
            continue
        yield path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos-dir", type=str, default="repos",
                    help="Root directory containing cloned repositories.")
    ap.add_argument("--out-file", type=str, default="data/processed/pretrain.jsonl",
                    help="Output JSONL path.")
    ap.add_argument("--max-per-func", type=int, default=1,
                    help="How many samples to draw per function.")
    ap.add_argument("--target-min-len", type=int, default=8)
    ap.add_argument("--target-max-len", type=int, default=64)
    ap.add_argument("--seed", type=int, default=None,
                    help="Random seed for reproducibility.")
    ap.add_argument("--exclude-dirs", type=str, default="",
                    help="Comma-separated dir names to skip in addition to defaults.")
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    extra_excludes = {x.strip() for x in args.exclude_dirs.split(",") if x.strip()}
    excludes = DEFAULT_EXCLUDES | extra_excludes

    repos_dir = Path(args.repos_dir)
    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    parser = init_python_parser()

    n_written = 0
    n_files = 0
    n_funcs = 0

    with out_path.open("w", encoding="utf-8") as wf:
        for py in iter_py_files(repos_dir, excludes):
            n_files += 1
            try:
                code = py.read_bytes()
            except Exception:
                continue

            try:
                funcs = walk_functions(code, parser)
            except Exception:
                continue

            for f in funcs:
                n_funcs += 1
                for _ in range(max(0, args.max_per_func)):
                    masked, removed = sample_span(
                        f, args.target_min_len, args.target_max_len
                    )
                    # Avoid extremely short/empty targets after stripping
                    if len(removed.strip()) < args.target_min_len:
                        continue
                    # Don't accidentally include the sentinel inside target
                    if SENTINEL in removed:
                        continue
                    rec = {"input": masked, "target": removed}
                    wf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_written += 1

    print(
        f"[build_pretrain_corpus] files={n_files} functions={n_funcs} "
        f"samples={n_written} -> {out_path}"
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)