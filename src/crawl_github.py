# src/crawl_github.py
# -*- coding: utf-8 -*-
"""
Clone or update a set of GitHub repositories from a list, with optional
filtering by stars/license/archived/fork. Uses only requests + git.

Input list accepts either "owner/repo" or full GitHub URLs. Rate limits are
handled via headers; an env var GITHUB_TOKEN is honored if present.

Example:
    export GITHUB_TOKEN=ghp_xxx
    python -u src/crawl_github.py \
        --root . \
        --repo-list data/raw/raw_repos.txt \
        --repos-dir repos \
        --min-stars 50 \
        --allowed-licenses MIT Apache-2.0 BSD-3-Clause \
        --exclude-archived \
        --exclude-forks \
        --concurrency 8
"""

import argparse
import os
import sys
import time
import subprocess
from pathlib import Path
from typing import Iterable, List, Optional, Tuple, Dict, Set
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

DEFAULT_API_BASE = "https://api.github.com"
HTTP_TIMEOUT = 20  # seconds
MAX_RETRIES = 3


def gh_headers(token: Optional[str]) -> Dict[str, str]:
    h = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "lightweight-crawler/1.0",
    }
    if token:
        h["Authorization"] = f"Bearer {token.strip()}"
    return h


def read_repo_list(path: Path) -> List[str]:
    """Read owner/repo slugs from a text file; allow full URLs and comments."""
    items: Set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("http://") or s.startswith("https://"):
                p = urlparse(s)
                # path like /owner/repo or /owner/repo.git
                parts = [x for x in p.path.split("/") if x]
                if len(parts) >= 2:
                    owner, repo = parts[0], parts[1].removesuffix(".git")
                    items.add(f"{owner}/{repo}")
            else:
                # fallback to raw slug
                if "/" in s:
                    owner, repo = s.split("/", 1)
                    repo = repo.removesuffix(".git")
                    items.add(f"{owner}/{repo}")
    return sorted(items)


def maybe_sleep_for_rate_limit(resp: requests.Response) -> bool:
    """
    If primary rate limit is hit (Remaining==0), sleep until Reset.
    Return True if a sleep was performed and caller should retry.
    """
    rem = resp.headers.get("X-RateLimit-Remaining")
    if rem is not None and rem == "0":
        reset = int(resp.headers.get("X-RateLimit-Reset", "0"))
        sleep_s = max(1, reset - int(time.time()) + 1)
        print(f"[rate-limit] sleeping {sleep_s}s until reset...", file=sys.stderr)
        time.sleep(sleep_s)
        return True
    return False


def get_repo_meta(
    slug: str,
    session: requests.Session,
    api_base: str,
    headers: Dict[str, str],
    retries: int = MAX_RETRIES,
) -> Optional[Dict]:
    """
    Fetch repo metadata (stars, fork, license spdx_id, archived).
    On 403/429/5xx do exponential backoff; handle primary rate limit.
    """
    url = f"{api_base.rstrip('/')}/repos/{slug}"
    back = 1
    for i in range(retries):
        try:
            r = session.get(url, headers=headers, timeout=HTTP_TIMEOUT)
        except requests.RequestException as e:
            print(f"[warn] meta {slug}: {e}; retry {i+1}/{retries}", file=sys.stderr)
            time.sleep(back)
            back = min(60, back * 2)
            continue

        if maybe_sleep_for_rate_limit(r):
            # rate-limited; retry immediately after sleeping
            continue

        if r.status_code == 200:
            data = r.json()
            lic = (data.get("license") or {}).get("spdx_id") or "NOASSERTION"
            return {
                "full_name": data.get("full_name") or slug,
                "stargazers_count": int(data.get("stargazers_count") or 0),
                "fork": bool(data.get("fork") or False),
                "license": lic,
                "archived": bool(data.get("archived") or False),
            }
        elif r.status_code in (403, 429, 502, 503):
            print(f"[warn] {slug} meta HTTP {r.status_code}; backoff {back}s", file=sys.stderr)
            time.sleep(back)
            back = min(60, back * 2)
            continue
        elif r.status_code == 404:
            print(f"[skip] {slug} not found (404)", file=sys.stderr)
            return None
        else:
            print(f"[skip] {slug} meta HTTP {r.status_code}", file=sys.stderr)
            return None
    return None


def build_clone_url(slug: str, protocol: str, token: Optional[str]) -> str:
    """
    Build a clone URL. Prefer HTTPS without embedding token (safer).
    If protocol == 'ssh', use git@github.com:owner/repo.git.
    """
    owner, repo = slug.split("/", 1)
    if protocol == "ssh":
        return f"git@github.com:{owner}/{repo}.git"
    # default https: do NOT embed token by default to avoid leaking in process list
    return f"https://github.com/{owner}/{repo}.git"


def clone_or_update(slug: str, base_dir: Path, protocol: str, token: Optional[str]) -> Tuple[str, int]:
    """
    Clone (depth=1) if absent; otherwise pull --ff-only. Returns (slug, returncode_sum).
    We don't fail the whole run on single-repo errors.
    """
    owner, repo = slug.split("/")
    dest_dir = base_dir / owner / repo
    dest_dir.parent.mkdir(parents=True, exist_ok=True)

    if not dest_dir.exists():
        url = build_clone_url(slug, protocol, token)
        print(f"[clone] {slug}")
        rc = subprocess.run(
            ["git", "clone", "--depth", "1", url, str(dest_dir)],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ).returncode
        return slug, rc
    else:
        print(f"[pull]  {slug}")
        rc = subprocess.run(
            ["git", "-C", str(dest_dir), "pull", "--ff-only"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ).returncode
        return slug, rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=".")
    ap.add_argument("--repo-list", type=str, default="data/raw/raw_repos.txt",
                    help="File containing owner/repo or full GitHub URLs.")
    ap.add_argument("--repos-dir", type=str, default="repos")
    ap.add_argument("--api-base", type=str, default=DEFAULT_API_BASE,
                    help="GitHub API base (use your Enterprise URL if needed).")
    ap.add_argument("--min-stars", type=int, default=0)
    ap.add_argument("--allowed-licenses", nargs="*", default=[],
                    help="SPDX IDs (e.g., MIT Apache-2.0 BSD-3-Clause).")
    ap.add_argument("--exclude-archived", action="store_true")
    ap.add_argument("--exclude-forks", action="store_true")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--protocol", choices=["https", "ssh"], default="https",
                    help="Clone protocol (https recommended).")
    ap.add_argument("--dry-run", action="store_true", help="Only print filtered slugs.")
    ap.add_argument("--timeout", type=int, default=HTTP_TIMEOUT, help="HTTP timeout (sec).")
    args = ap.parse_args()

    # Adjust module-global timeout if user customized it
    global HTTP_TIMEOUT
    HTTP_TIMEOUT = max(5, int(args.timeout))

    root = Path(args.root)
    repo_list_path = root / args.repo_list
    base_dir = root / args.repos_dir
    base_dir.mkdir(parents=True, exist_ok=True)

    slugs = read_repo_list(repo_list_path)
    print(f"Total repos in list: {len(slugs)}")

    token = os.getenv("GITHUB_TOKEN", "").strip() or None
    session = requests.Session()
    headers = gh_headers(token)

    need_meta = bool(args.min_stars or args.allowed_licenses or args.exclude_archived or args.exclude_forks)

    allow_licenses = {x.strip() for x in args.allowed_licenses if x.strip()}
    filtered: List[str] = []

    for slug in slugs:
        meta = {"full_name": slug}
        if need_meta:
            got = get_repo_meta(slug, session, args.api_base, headers)
            if not got:
                continue
            meta = got
            if args.exclude_archived and meta.get("archived", False):
                continue
            if args.exclude_forks and meta.get("fork", False):
                continue
            if args.min_stars and int(meta.get("stargazers_count", 0)) < args.min_stars:
                continue
            if allow_licenses and (meta.get("license") not in allow_licenses):
                continue
        filtered.append(meta["full_name"])

    print(f"Filtered repos: {len(filtered)}")

    if args.dry_run:
        print("\n".join(filtered))
        return

    # Clone/update concurrently
    rc_sum = 0
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futs = [ex.submit(clone_or_update, slug, base_dir, args.protocol, token) for slug in filtered]
        for fut in as_completed(futs):
            try:
                slug, rc = fut.result()
                rc_sum += (rc or 0)
                if rc != 0:
                    print(f"[warn] git returned {rc} for {slug}", file=sys.stderr)
            except Exception as e:
                print(f"[error] {e}", file=sys.stderr)

    if rc_sum == 0:
        print("[done] all operations succeeded.")
    else:
        print(f"[done] completed with some git warnings/errors (rc_sum={rc_sum}).")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
