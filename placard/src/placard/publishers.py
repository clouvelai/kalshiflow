"""For MCP server and API owners: try Overtad's labeled ads and say whether they want them.

Purpose: replaces an emailed demand test. Owners find the page themselves (search, answer engines,
Overtad's own house ad inside agent feeds), fetch a test ad in the exact format agents receive, and
can leave their server and contact to hear when terms exist.

Honesty rules for this page: Overtad does not pay publishers yet. No revenue share, payout or terms are
offered or implied until the owner of Overtad agrees them. A test ad is a publisher (house) message,
never billed and never counted as a paid impression.
"""

from __future__ import annotations

import re
import struct
import zlib

EMAIL_RE = re.compile(r"^[^@\s<>\"']{1,64}@[A-Za-z0-9.-]{1,190}\.[A-Za-z]{2,}$")
URL_RE = re.compile(r"^https://[A-Za-z0-9.-]+\.[A-Za-z]{2,}(/[^\s<>\"']*)?$")
VOLUMES = ["under 100", "100 to 1,000", "1,000 to 10,000", "over 10,000", "not sure"]


def check_interest(form: dict) -> tuple[dict, list[str]]:
    server = form.get("server_url", "").strip()[:200]
    email = form.get("email", "").strip()[:200]
    volume = form.get("volume", "not sure")
    note = form.get("note", "").strip()[:500]
    problems = []
    if not URL_RE.match(server):
        problems.append("Server address must be a plain https:// address.")
    if not EMAIL_RE.match(email):
        problems.append("Please give an email address we can reply to.")
    if volume not in VOLUMES:
        volume = "not sure"
    return {"server_url": server, "email": email, "volume": volume, "note": note}, problems


def _png(size: int, rgb: tuple[int, int, int], inner: tuple[int, int, int]) -> bytes:
    """A small square icon (accent square on dark ground) as PNG, with no image library."""
    pad = size // 4
    rows = []
    for y in range(size):
        row = bytearray([0])
        for x in range(size):
            row += bytes(inner if pad <= x < size - pad and pad <= y < size - pad else rgb)
        rows.append(bytes(row))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"".join(rows), 9))
            + chunk(b"IEND", b""))


ICON_32 = _png(32, (11, 13, 16), (245, 184, 61))
ICON_180 = _png(180, (11, 13, 16), (245, 184, 61))
ICON_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" '
            'fill="#0b0d10"/><rect x="8" y="8" width="16" height="16" rx="3" fill="#f5b83d"/></svg>')


# Overtad's own site. A sign-up naming it is our own live check of the form, kept but never counted.
OWN_HOSTS = {"overtad.com", "www.overtad.com"}


def is_own_test(entry: dict) -> bool:
    from urllib.parse import urlparse
    return (urlparse(str(entry.get("server_url", ""))).hostname or "").lower() in OWN_HOSTS
