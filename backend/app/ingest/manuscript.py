"""元原稿ファイル（.txt / .docx / .pdf）からのテキスト抽出。"""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pymupdf

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def parse_manuscript_bytes(data: bytes, filename: str) -> str:
    """拡張子に応じて原稿テキストを抽出する。"""
    ext = Path(filename).suffix.lower()
    if ext == ".txt":
        return _decode_text(data)
    if ext == ".docx":
        return _parse_docx(data)
    if ext == ".pdf":
        return _parse_pdf(data)
    # 拡張子不明の場合はプレーンテキストとして試行
    return _decode_text(data)


def _decode_text(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp932", "shift_jis", "euc_jp"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _parse_docx(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for p in root.iter(f"{_W_NS}p"):
        texts = [t.text for t in p.iter(f"{_W_NS}t") if t.text]
        line = "".join(texts).strip()
        if line:
            paragraphs.append(line)
    return "\n".join(paragraphs)


def _parse_pdf(data: bytes) -> str:
    chunks: list[str] = []
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            t = page.get_text("text").strip()
            if t:
                chunks.append(t)
    return "\n".join(chunks)
