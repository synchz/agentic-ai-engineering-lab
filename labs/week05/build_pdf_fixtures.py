"""Write the tiny synthetic PDF fixtures used by Week 05, with the standard library only.

Run from the repository root: uv run --locked python -m labs.week05.build_pdf_fixtures

The output is byte-for-byte deterministic (no dates, IDs or compression), and a test checks
that rebuilding gives exactly the committed files. Three files are written:

- `tenant-a/policy-05-v1.pdf`: a two-page text-layer policy (Helvetica, WinAnsiEncoding).
- `variants/tenant-a-policy-11-v1.pdf`: one page with an image and no text, like a scan.
- `variants/tenant-a-policy-10-v1.pdf`: the first half of the text-layer file, so it has no
  `%%EOF` marker, like an interrupted download.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "synthetic" / "policies"

CASH_HANDLING_PAGES: tuple[tuple[str, ...], ...] = (
    (
        "Branch Cash Handling Policy",
        "",
        "Synthetic policy of Example Bank A, a fictional bank. Written for a teaching",
        "lab; it is not a real policy and must not be used as one.",
        "",
        "1. Opening count. Two staff members count the branch cash together at opening",
        "and both sign the count sheet before the first customer is served.",
        "",
        "2. Teller limit. A teller drawer holds at most 8,000.00 in notes. Cash above",
        "the limit is moved to the branch safe within 30 minutes.",
    ),
    (
        "3. Discrepancies. A difference of more than 20.00 between the count and the",
        "system balance is reported to the branch manager on the same day.",
        "",
        "4. Closing count. The closing count follows the same two-person rule as the",
        "opening count, and the safe is locked by the manager on duty.",
    ),
)


def _escape(line: str) -> bytes:
    data = line.encode("cp1252")
    return data.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def text_content(lines: Sequence[str]) -> bytes:
    """A content stream that draws each line with `Tj` and moves down with `T*`."""
    body = [b"BT", b"/F1 11 Tf", b"14 TL", b"72 760 Td"]
    for line in lines:
        body.append(b"(" + _escape(line) + b") Tj T*")
    body.append(b"ET")
    return b"\n".join(body) + b"\n"


def build_pdf(
    page_contents: Sequence[bytes],
    *,
    compress: bool = False,
    image_page: bool = False,
) -> bytes:
    """Assemble a classic PDF with one content stream per page and a cross-reference table.

    `compress` stores content streams with `/FlateDecode`. `image_page` adds a 2x2 grey
    image to the resources of every page (used for the no-text-layer fixture).
    """
    page_count = len(page_contents)
    first_page = 4 + (1 if image_page else 0)
    objects: list[bytes] = []
    kids = b" ".join(f"{first_page + 2 * i} 0 R".encode() for i in range(page_count))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(
        b"<< /Type /Pages /Kids [" + kids + b"] /Count " + str(page_count).encode() + b" >>"
    )
    objects.append(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    )
    resources = b"/Font << /F1 3 0 R >>"
    if image_page:
        pixels = bytes([0x00, 0x80, 0x80, 0xFF])
        objects.append(
            b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceGray "
            b"/BitsPerComponent 8 /Length 4 >>\nstream\n" + pixels + b"\nendstream"
        )
        resources += b" /XObject << /Im1 4 0 R >>"
    for index, content in enumerate(page_contents):
        content_number = first_page + 2 * index + 1
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << "
            + resources
            + b" >> /Contents "
            + str(content_number).encode()
            + b" 0 R >>"
        )
        data = zlib.compress(content, 9) if compress else content
        header = b"<< /Length " + str(len(data)).encode()
        if compress:
            header += b" /Filter /FlateDecode"
        objects.append(header + b" >>\nstream\n" + data + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode()
    out += f"startxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def scanned_page_content() -> bytes:
    """Draw the image and nothing else: no text operators at all."""
    return b"q\n200 0 0 200 72 500 cm\n/Im1 Do\nQ\n"


def fixture_files() -> dict[str, bytes]:
    """Relative path (inside the policies folder) to the exact bytes."""
    text_pdf = build_pdf([text_content(page) for page in CASH_HANDLING_PAGES])
    return {
        "tenant-a/policy-05-v1.pdf": text_pdf,
        "variants/tenant-a-policy-10-v1.pdf": text_pdf[: len(text_pdf) // 2],
        "variants/tenant-a-policy-11-v1.pdf": build_pdf([scanned_page_content()], image_page=True),
    }


def main(policy_dir: Path = POLICY_DIR) -> int:
    for relative, data in fixture_files().items():
        path = policy_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(f"wrote {relative} ({len(data)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
