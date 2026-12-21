"""Unified, idempotent file downloader with SHA-256 verification and chunked range support."""

from __future__ import annotations

import concurrent.futures
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Callable, Iterable

from .manifest import DownloadEntry, select_entries, sha256_file

Runner = Callable[..., object]


def is_valid_file(path: Path, expected_sha256: str, expected_size: int | None = None) -> bool:
    if not path.is_file():
        return False
    if expected_size is not None and path.stat().st_size != expected_size:
        return False
    return sha256_file(path) == expected_sha256


def resolve_pypi_wheel_url(pypi_json_url: str, filename: str) -> str:
    with urllib.request.urlopen(pypi_json_url, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    for item in payload.get("urls", []):
        if item.get("filename") == filename and item.get("url"):
            return str(item["url"])
    raise RuntimeError(f"Could not find {filename} in PyPI metadata {pypi_json_url}")


def _download_single(url: str, dest: Path, runner: Runner) -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.unlink(missing_ok=True)
    runner(["curl", "-fsSL", "--retry", "4", url, "-o", str(tmp)], check=True)
    tmp.replace(dest)


def _download_chunked(
    url: str,
    dest: Path,
    total_size: int,
    runner: Runner,
    chunk_size: int = 7_000_000,
    max_workers: int = 6,
) -> None:
    def fetch_part(job: tuple[int, int]) -> Path:
        start, end = job
        part = dest.with_name(f"{dest.name}.{start}")
        if part.exists() and part.stat().st_size == end - start:
            return part
        runner(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                "--speed-limit",
                "1000",
                "--speed-time",
                "45",
                "-r",
                f"{start}-{end - 1}",
                url,
                "-o",
                str(part),
            ],
            check=True,
        )
        if part.stat().st_size != end - start:
            raise IOError(f"Chunk size mismatch for {part}: expected {end - start}, got {part.stat().st_size}")
        return part

    existing = dest.stat().st_size if dest.exists() else 0
    if existing > total_size:
        dest.unlink()
        existing = 0

    jobs = [(a, min(a + chunk_size, total_size)) for a in range(existing, total_size, chunk_size)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for part in pool.map(fetch_part, jobs):
            with dest.open("ab") as out, part.open("rb") as src:
                shutil.copyfileobj(src, out)
            part.unlink()

    if dest.stat().st_size != total_size:
        raise IOError(f"Final size mismatch for {dest}: expected {total_size}, got {dest.stat().st_size}")


def fetch_entry(
    entry: DownloadEntry,
    root: Path,
    *,
    force: bool = False,
    runner: Runner = subprocess.run,
    pypi_resolver: Callable[[str, str], str] = resolve_pypi_wheel_url,
    chunk_size: int = 7_000_000,
    max_workers: int = 6,
) -> str:
    dest = root / entry.rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)

    if not force and is_valid_file(dest, entry.sha256, entry.size):
        print(f"[skip] {entry.rel_path} (verified)")
        return "skipped"

    if force:
        dest.unlink(missing_ok=True)
        for leftover in dest.parent.glob(f"{dest.name}.*"):
            if leftover.name.endswith(".tmp") or leftover.name.rsplit(".", 1)[-1].isdigit():
                leftover.unlink(missing_ok=True)
    elif dest.exists() and entry.size is None:
        dest.unlink()

    download_url = entry.url
    if entry.pypi_json_url:
        download_url = pypi_resolver(entry.pypi_json_url, dest.name)

    print(f"[download] {entry.rel_path}")
    if entry.size is not None:
        _download_chunked(download_url, dest, entry.size, runner, chunk_size=chunk_size, max_workers=max_workers)
    else:
        _download_single(download_url, dest, runner)

    actual_sha = sha256_file(dest)
    if actual_sha != entry.sha256:
        dest.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch for {entry.rel_path}: expected {entry.sha256}, got {actual_sha}")

    return "downloaded"


def download_all(
    root: Path,
    *,
    force: bool = False,
    groups: Iterable[str] | None = None,
    runner: Runner = subprocess.run,
    pypi_resolver: Callable[[str, str], str] = resolve_pypi_wheel_url,
) -> dict[str, str]:
    entries = select_entries(groups)
    statuses: dict[str, str] = {}
    simple_entries = [e for e in entries if e.size is None]
    chunked_entries = [e for e in entries if e.size is not None]

    if simple_entries:
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            futs = {
                pool.submit(fetch_entry, e, root, force=force, runner=runner, pypi_resolver=pypi_resolver): e
                for e in simple_entries
            }
            for fut in concurrent.futures.as_completed(futs):
                entry = futs[fut]
                statuses[entry.rel_path] = fut.result()

    for entry in chunked_entries:
        statuses[entry.rel_path] = fetch_entry(
            entry, root, force=force, runner=runner, pypi_resolver=pypi_resolver
        )

    return statuses
