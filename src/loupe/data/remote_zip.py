"""Read members of large remote ZIP archives over HTTP range requests.

HANCOCK distributes slides as 200-740 GB zips on a server that supports
`Accept-Ranges: bytes`. This module lists a zip's members (reading only the
central directory) and extracts single members by fetching just their byte range,
so we never download whole archives.
"""

from __future__ import annotations

import http.client
import io
import logging
import struct
import time
import urllib.request
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_LOCAL_HEADER_SIZE = 30
_CHUNK = 8 * 1024 * 1024


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file object backed by HTTP range requests (for zipfile)."""

    def __init__(self, url: str, timeout: float = 60.0) -> None:
        self.url, self.timeout, self.pos, self.bytes_fetched = url, timeout, 0, 0
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        data = fetch_range(self.url, self.pos, min(self.pos + n, self.size) - 1, self.timeout)
        self.pos += len(data)
        self.bytes_fetched += len(data)
        return data


def fetch_range(url: str, start: int, end: int, timeout: float = 60.0) -> bytes:
    """Return bytes [start, end] (inclusive) of `url`."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if r.status != 206:
            raise OSError(f"server ignored Range request (status {r.status}) for {url}")
        return r.read()


@dataclass(frozen=True)
class ZipMember:
    """One file inside a remote zip."""

    archive_url: str
    name: str
    file_size: int
    compress_size: int
    compress_type: int
    header_offset: int
    crc: int


def list_members(url: str) -> list[ZipMember]:
    """List the members of a remote zip (reads only the central directory)."""
    f = HttpRangeFile(url)
    with zipfile.ZipFile(f) as z:
        members = [ZipMember(url, i.filename, i.file_size, i.compress_size, i.compress_type,
                             i.header_offset, i.CRC) for i in z.infolist() if not i.is_dir()]
    logger.info("listed %d members of %s (%d bytes fetched)", len(members), url, f.bytes_fetched)
    return members


def extract_member(m: ZipMember, dest: Path, timeout: float = 120.0, max_retries: int = 10) -> Path:
    """Stream one member to `dest`, decompressing on the fly and checking its CRC32.

    Writes to `dest.part` first and renames on success, so partial files are never
    mistaken for complete ones. If the server closes the stream early (observed in practice),
    the remaining byte range is re-requested and fed to the same decompressor (up to
    `max_retries` resumes).
    """
    if m.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"unsupported compression {m.compress_type} for {m.name}")
    hdr = fetch_range(m.archive_url, m.header_offset, m.header_offset + _LOCAL_HEADER_SIZE - 1)
    name_len, extra_len = struct.unpack("<HH", hdr[26:30])
    start = m.header_offset + _LOCAL_HEADER_SIZE + name_len + extra_len
    end = start + m.compress_size - 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    dec = zlib.decompressobj(-15) if m.compress_type == zipfile.ZIP_DEFLATED else None
    crc = written = received = 0
    attempt = 0
    with part.open("wb") as out:
        while start + received <= end:
            req = urllib.request.Request(m.archive_url, headers={"Range": f"bytes={start + received}-{end}"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    while chunk := r.read(_CHUNK):
                        received += len(chunk)
                        data = dec.decompress(chunk) if dec else chunk
                        crc = zlib.crc32(data, crc)
                        written += len(data)
                        out.write(data)
            except (OSError, http.client.HTTPException) as e:
                logger.warning("%s: connection error after %d bytes: %s", m.name, received, e)
            if start + received <= end:  # stream ended early: resume from where we stopped
                attempt += 1
                if attempt > max_retries:
                    break
                logger.warning("%s: resuming at %d/%d compressed bytes (retry %d)", m.name, received,
                               m.compress_size, attempt)
                time.sleep(min(2 ** attempt, 30))
        if dec:
            tail = dec.flush()
            crc = zlib.crc32(tail, crc)
            written += len(tail)
            out.write(tail)
    if written != m.file_size or crc != m.crc:
        part.unlink(missing_ok=True)
        raise OSError(f"integrity check failed for {m.name}: size {written}/{m.file_size}, "
                      f"crc {crc:08x}/{m.crc:08x}")
    part.rename(dest)
    return dest
