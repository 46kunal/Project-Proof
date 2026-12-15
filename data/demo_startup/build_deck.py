"""Build deck.pdf from deck.txt with a minimal hand-written PDF (no extra dependencies).

Slides are separated by '---'. The first line of a slide is its title.
A line starting with [hidden] is written with PDF text render mode 3
(invisible): a human reading the PDF does not see it, but text extraction
does, which is how a hidden prompt injection reaches an AI tool.

    python data/demo_startup/build_deck.py
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
W, H = 842, 595  # A4 landscape, points


def _pdf_string(s: str) -> bytes:
    raw = s.replace("EUR ", "€").encode("cp1252")
    out = bytearray(b"(")
    for b in raw:
        if b in (0x28, 0x29, 0x5C):  # ( ) \
            out += b"\\" + bytes([b])
        elif b < 32 or b > 126:
            out += f"\\{b:03o}".encode()
        else:
            out.append(b)
    return bytes(out + b")")


def slide_stream(lines: list[str]) -> bytes:
    ops = [b"BT"]
    y = H - 90
    for i, line in enumerate(lines):
        hidden = line.startswith("[hidden]")
        text = line[len("[hidden]"):] if hidden else line
        size = 30 if i == 0 else 18
        ops.append(f"/F1 {size} Tf 3 Tr".encode() if hidden else f"/F1 {size} Tf 0 Tr".encode())
        ops.append(f"1 0 0 1 60 {y} Tm".encode())
        ops.append(_pdf_string(text) + b" Tj")
        y -= 60 if i == 0 else 34
    ops.append(b"ET")
    return b"\n".join(ops)


def build(slides: list[list[str]]) -> bytes:
    objs: list[bytes] = []

    def add(body: bytes) -> int:
        objs.append(body)
        return len(objs)

    catalog = add(b"")  # placeholder, filled below
    pages = add(b"")
    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    kids = []
    for lines in slides:
        content = slide_stream(lines)
        c = add(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
        kids.append(add(
            f"<< /Type /Page /Parent {pages} 0 R /MediaBox [0 0 {W} {H}] "
            f"/Resources << /Font << /F1 {font} 0 R >> >> /Contents {c} 0 R >>".encode()
        ))
    objs[catalog - 1] = f"<< /Type /Catalog /Pages {pages} 0 R >>".encode()
    objs[pages - 1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>".encode()

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root {catalog} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def main() -> None:
    text = (HERE / "deck.txt").read_text(encoding="utf-8")
    slides = [[l for l in block.strip().splitlines() if l.strip()] for block in text.split("---")]
    (HERE / "deck.pdf").write_bytes(build([s for s in slides if s]))
    print(f"deck.pdf: {len(slides)} slides")


if __name__ == "__main__":
    main()
