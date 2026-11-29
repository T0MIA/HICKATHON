"""Download sample_x_test_enriched.csv from a GitHub Release into dataset/."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import urllib.error
import urllib.request

DEFAULT_REPO = "T0MIA/HICKATHON"
DEFAULT_ASSET = "sample_x_test_enriched.csv"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEST = REPO_ROOT / "dataset" / DEFAULT_ASSET


def _github_headers(accept: str = "application/vnd.github+json") -> dict[str, str]:
    headers = {
        "User-Agent": "HICKATHON-task2_fall-downloader",
        "Accept": accept,
    }
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _resolve_asset_url_from_api(repo: str, asset_name: str, tag: str | None = None) -> tuple[str, str]:
    """Query GitHub Releases API to find a release asset matching ``asset_name``.

    Returns ``(download_url, accept_header)``.
    """
    if tag:
        api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    else:
        api_url = f"https://api.github.com/repos/{repo}/releases"

    req = urllib.request.Request(api_url, headers=_github_headers())
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    releases = [payload] if isinstance(payload, dict) else payload
    if not releases:
        raise FileNotFoundError(
            f"No GitHub releases found for {repo!r}. "
            f"Publish a release with asset {asset_name!r} or pass --url explicitly."
        )

    use_api_asset_endpoint = bool(os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"))
    for release in releases:
        for asset in release.get("assets", []):
            if asset.get("name") == asset_name:
                if use_api_asset_endpoint and asset.get("url"):
                    return asset["url"], "application/octet-stream"
                return asset["browser_download_url"], "application/octet-stream"

    available = [
        f"{rel.get('tag_name')}:{a.get('name')}"
        for rel in releases
        for a in rel.get("assets", [])
    ]
    raise FileNotFoundError(
        f"Asset {asset_name!r} not found in GitHub releases for {repo!r}. "
        f"Available assets: {available or 'none'}."
    )


def _download_stream(url: str, dest: Path, accept: str = "application/octet-stream") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    req = urllib.request.Request(url, headers=_github_headers(accept=accept))
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else None
            downloaded = 0
            chunk_size = 1024 * 1024  # 1 MiB
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total_bytes:
                    pct = 100.0 * downloaded / total_bytes
                    print(
                        f"\rDownloading {dest.name}: {downloaded / 1e6:.1f} / {total_bytes / 1e6:.1f} MB ({pct:.1f}%)",
                        end="",
                        flush=True,
                    )
                else:
                    print(f"\rDownloading {dest.name}: {downloaded / 1e6:.1f} MB", end="", flush=True)
        print()
        shutil.move(str(tmp_path), str(dest))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return dest


def ensure_enriched_dataset(
    dest: Path = DEFAULT_DEST,
    *,
    repo: str = DEFAULT_REPO,
    asset: str = DEFAULT_ASSET,
    tag: str | None = None,
    url: str | None = None,
    force: bool = False,
) -> Path:
    """Ensure ``dest`` exists locally; download it from the GitHub Release otherwise."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        size_mb = dest.stat().st_size / 1e6
        print(f"[skip] Already present: {dest} ({size_mb:.2f} MB)")
        return dest

    if url:
        print(f"[download] Fetching {asset} from explicit URL: {url}")
        return _download_stream(url, dest)

    # 1. Try direct GitHub Release URL first (no API rate limit for public repos).
    if tag:
        direct_url = f"https://github.com/{repo}/releases/download/{tag}/{asset}"
    else:
        direct_url = f"https://github.com/{repo}/releases/latest/download/{asset}"

    print(f"[download] Trying GitHub Release URL: {direct_url}")
    try:
        return _download_stream(direct_url, dest)
    except urllib.error.HTTPError as exc:
        if exc.code not in (401, 403, 404):
            raise
        print(f"[info] Direct release URL returned HTTP {exc.code}; querying GitHub Releases API...")

    # 2. Fallback to GitHub Releases API (handles pre-releases, non-latest tags, or private repos with token).
    resolved_url, accept = _resolve_asset_url_from_api(repo=repo, asset_name=asset, tag=tag)
    print(f"[download] Resolved release asset URL: {resolved_url}")
    return _download_stream(resolved_url, dest, accept=accept)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download sample_x_test_enriched.csv from the GitHub Release into dataset/ if missing."
    )
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Destination CSV path.")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repository in 'owner/name' format.")
    parser.add_argument("--asset", default=DEFAULT_ASSET, help="Release asset filename to download.")
    parser.add_argument("--tag", default=None, help="Specific release tag (defaults to latest release).")
    parser.add_argument("--url", default=None, help="Direct download URL override.")
    parser.add_argument("--force", action="store_true", help="Re-download even if the file already exists.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        path = ensure_enriched_dataset(
            dest=args.dest,
            repo=args.repo,
            asset=args.asset,
            tag=args.tag,
            url=args.url,
            force=args.force,
        )
    except Exception as exc:
        print(f"[error] Failed to obtain dataset: {exc}", file=sys.stderr)
        return 1
    print(f"[ok] Dataset ready at {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
