from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from bullet_h5.downloader import download_all, fetch_entry, is_valid_file
from bullet_h5.manifest import MANIFEST, DownloadEntry, select_entries, sha256_file, verify_manifest


def test_manifest_uniqueness_and_format():
    paths = [e.rel_path for e in MANIFEST]
    assert len(paths) == 26
    assert len(set(paths)) == len(paths)
    for entry in MANIFEST:
        assert entry.rel_path.startswith(("data/", "extra/"))
        assert len(entry.sha256) == 64
        int(entry.sha256, 16)
        assert entry.url.startswith("https://")


def test_select_entries_by_group():
    core = select_entries(["core"])
    assert len(core) == 6
    assert all(e.rel_path.startswith("data/") for e in core)
    gas = select_entries(["gas_check"])
    assert [e.rel_path for e in gas] == ["data/xray_kappa_dsdls1.fits.gz"]


def test_sha256_and_verify_manifest(tmp_path: Path):
    payload = b"hello bullet cluster"
    expected = hashlib.sha256(payload).hexdigest()
    entry = DownloadEntry(rel_path="data/sample.dat", group="core", url="https://example.org/sample.dat", sha256=expected)

    target = tmp_path / entry.rel_path
    target.parent.mkdir(parents=True)
    target.write_bytes(payload)

    assert sha256_file(target) == expected
    assert is_valid_file(target, expected)
    assert verify_manifest(tmp_path, [entry]) == []

    target.write_bytes(b"corrupted")
    assert not is_valid_file(target, expected)
    errors = verify_manifest(tmp_path, [entry])
    assert len(errors) == 1 and "mismatch" in errors[0]


def _make_fake_runner(payload_by_url: dict[str, bytes]):
    calls: list[list[str]] = []

    def runner(cmd: list[str], check: bool = True) -> None:
        calls.append(cmd)
        out_idx = cmd.index("-o") + 1
        out_path = Path(cmd[out_idx])
        url = cmd[cmd.index("-o") - 1]
        data = payload_by_url[url]
        if "-r" in cmd:
            r_spec = cmd[cmd.index("-r") + 1]
            start_s, end_s = r_spec.split("-")
            chunk = data[int(start_s) : int(end_s) + 1]
            out_path.write_bytes(chunk)
        else:
            out_path.write_bytes(data)

    return runner, calls


def test_fetch_entry_skips_valid_and_respects_force(tmp_path: Path):
    payload = b"fits-data-payload"
    entry = DownloadEntry(
        rel_path="data/test.fits",
        group="core",
        url="https://example.org/test.fits",
        sha256=hashlib.sha256(payload).hexdigest(),
    )
    runner, calls = _make_fake_runner({entry.url: payload})

    assert fetch_entry(entry, tmp_path, runner=runner) == "downloaded"
    assert len(calls) == 1
    assert (tmp_path / entry.rel_path).read_bytes() == payload

    # Second run without force must skip and not call curl
    assert fetch_entry(entry, tmp_path, runner=runner) == "skipped"
    assert len(calls) == 1

    # Corrupt file triggers automatic re-download even with force=False
    (tmp_path / entry.rel_path).write_bytes(b"bad")
    assert fetch_entry(entry, tmp_path, runner=runner) == "downloaded"
    assert len(calls) == 2
    assert (tmp_path / entry.rel_path).read_bytes() == payload

    # Explicit force=True re-downloads even when valid
    assert fetch_entry(entry, tmp_path, force=True, runner=runner) == "downloaded"
    assert len(calls) == 3


def test_fetch_entry_chunked_and_skip(tmp_path: Path):
    payload = b"0123456789" * 5  # 50 bytes
    entry = DownloadEntry(
        rel_path="data/large.fits.gz",
        group="core",
        url="https://example.org/large.fits.gz",
        sha256=hashlib.sha256(payload).hexdigest(),
        size=len(payload),
    )
    runner, calls = _make_fake_runner({entry.url: payload})

    status = fetch_entry(entry, tmp_path, runner=runner, chunk_size=18, max_workers=2)
    assert status == "downloaded"
    assert len(calls) == 3
    assert (tmp_path / entry.rel_path).read_bytes() == payload
    assert list((tmp_path / "data").glob("large.fits.gz.*")) == []

    # Repeat call skips
    assert fetch_entry(entry, tmp_path, runner=runner, chunk_size=18, max_workers=2) == "skipped"
    assert len(calls) == 3


def test_fetch_entry_raises_on_checksum_mismatch(tmp_path: Path):
    entry = DownloadEntry(
        rel_path="data/bad.dat",
        group="core",
        url="https://example.org/bad.dat",
        sha256="0" * 64,
    )
    runner, _ = _make_fake_runner({entry.url: b"unexpected"})

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch_entry(entry, tmp_path, runner=runner)
    assert not (tmp_path / entry.rel_path).exists()


def test_fetch_entry_pypi_wheel_resolver(tmp_path: Path):
    wheel_bytes = b"PK\x03\x04fake-wheel"
    entry = DownloadEntry(
        rel_path="extra/bagpipes-1.5.0-py2.py3-none-any.whl",
        group="bagpipes_whl",
        url="https://pypi.org/project/bagpipes/1.5.0/",
        sha256=hashlib.sha256(wheel_bytes).hexdigest(),
        pypi_json_url="https://pypi.org/pypi/bagpipes/1.5.0/json",
    )
    resolved_url = "https://files.pythonhosted.org/packages/bagpipes-1.5.0-py2.py3-none-any.whl"
    runner, calls = _make_fake_runner({resolved_url: wheel_bytes})

    status = fetch_entry(
        entry,
        tmp_path,
        runner=runner,
        pypi_resolver=lambda api_url, fname: resolved_url,
    )
    assert status == "downloaded"
    assert len(calls) == 1
    assert (tmp_path / entry.rel_path).read_bytes() == wheel_bytes


def test_download_all_uses_manifest_and_skips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    p1 = b"file-one"
    p2 = b"file-two"
    e1 = DownloadEntry("data/one.dat", "core", "https://example.org/1", hashlib.sha256(p1).hexdigest())
    e2 = DownloadEntry("extra/two.dat", "dm_extra", "https://example.org/2", hashlib.sha256(p2).hexdigest())
    monkeypatch.setattr("bullet_h5.downloader.select_entries", lambda groups=None: [e1, e2])

    runner, calls = _make_fake_runner({e1.url: p1, e2.url: p2})
    first = download_all(tmp_path, runner=runner)
    assert first == {"data/one.dat": "downloaded", "extra/two.dat": "downloaded"}
    assert len(calls) == 2

    second = download_all(tmp_path, runner=runner)
    assert second == {"data/one.dat": "skipped", "extra/two.dat": "skipped"}
    assert len(calls) == 2
