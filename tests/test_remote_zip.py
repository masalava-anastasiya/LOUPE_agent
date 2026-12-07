"""Remote-zip listing/extraction against an in-memory fake HTTP server (no network)."""

import io
import zipfile
from pathlib import Path

import pytest

from loupe.data import remote_zip


class _Resp(io.BytesIO):
    def __init__(self, data: bytes, status: int, headers: dict) -> None:
        super().__init__(data)
        self.status, self.headers = status, headers

    def __enter__(self):
        return self

    def __exit__(self, *a) -> None:
        self.close()


def _fake_urlopen(blob: bytes):
    def urlopen(req, timeout=None):
        if req.get_method() == "HEAD":
            return _Resp(b"", 200, {"Content-Length": str(len(blob))})
        start, end = map(int, req.headers["Range"].removeprefix("bytes=").split("-"))
        return _Resp(blob[start:end + 1], 206, {})
    return urlopen


@pytest.fixture
def fake_zip(monkeypatch):
    payload = {"A/PrimaryTumor_HE_001.svs": bytes(range(256)) * 400, "A/small.txt": b"hello"}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("A/", b"")
        z.writestr("A/PrimaryTumor_HE_001.svs", payload["A/PrimaryTumor_HE_001.svs"], zipfile.ZIP_DEFLATED)
        z.writestr("A/small.txt", payload["A/small.txt"], zipfile.ZIP_STORED)
    monkeypatch.setattr(remote_zip.urllib.request, "urlopen", _fake_urlopen(buf.getvalue()))
    return payload


def test_list_and_extract(fake_zip, tmp_path: Path) -> None:
    members = remote_zip.list_members("http://fake/A.zip")
    assert sorted(m.name for m in members) == sorted(fake_zip)
    for m in members:
        out = remote_zip.extract_member(m, tmp_path / Path(m.name).name)
        assert out.read_bytes() == fake_zip[m.name]
        assert not out.with_name(out.name + ".part").exists()


def test_crc_mismatch_raises(fake_zip, tmp_path: Path) -> None:
    m = next(m for m in remote_zip.list_members("http://fake/A.zip") if m.name.endswith(".svs"))
    bad = remote_zip.ZipMember(m.archive_url, m.name, m.file_size, m.compress_size, m.compress_type,
                               m.header_offset, m.crc ^ 1)
    with pytest.raises(OSError, match="integrity"):
        remote_zip.extract_member(bad, tmp_path / "x.svs")
    assert not (tmp_path / "x.svs").exists()


def test_resume_after_truncated_stream(fake_zip, monkeypatch, tmp_path: Path) -> None:
    """Server closes the first long response early; extraction must resume and still match."""
    members = remote_zip.list_members("http://fake/A.zip")
    m = next(m for m in members if m.name.endswith(".svs"))
    inner = remote_zip.urllib.request.urlopen
    calls = {"n": 0}

    def flaky(req, timeout=None):
        resp = inner(req, timeout)
        start, end = map(int, req.headers.get("Range", "bytes=0-0").removeprefix("bytes=").split("-"))
        if end - start > 100 and calls["n"] == 0:  # truncate the first body request
            calls["n"] += 1
            data = resp.read()
            return _Resp(data[: len(data) // 3], 206, {})
        return resp

    monkeypatch.setattr(remote_zip.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(remote_zip.time, "sleep", lambda s: None)
    out = remote_zip.extract_member(m, tmp_path / "resumed.svs")
    assert out.read_bytes() == fake_zip[m.name] and calls["n"] == 1
