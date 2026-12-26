"""アップロードファイルの形式判定。

- PDF: %PDF ヘッダ
- AI (PDF互換あり): %PDF ヘッダ + /PieceInfo /Illustrator
- AI (PDF互換なし): PDF構造だがページ内容がプレースホルダ（"saved without PDF Content"）
- AI (旧形式, PostScriptベース): %!PS-Adobe + Illustrator Creator
- Esko 正規化PDF: Producer / Creator に Esko 系の文字列、または Esko 固有キー
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

import pikepdf

FormatKind = Literal["pdf", "esko_pdf", "ai", "ai_no_pdf", "ai_legacy", "unsupported"]

AI_PLACEHOLDER_MARKERS = (
    "saved without PDF Content",
    "PDF 互換ファイルを作成",
    "PDF互換ファイルを作成",
    "without PDF Content",
)
ESKO_MARKERS = ("esko", "packedge", "artpro", "deskpack", "automation engine", "normalizer", "plato")


@dataclass
class DetectResult:
    kind: FormatKind
    message: str = ""
    producer: str | None = None
    creator: str | None = None


def _is_illustrator(pdf: pikepdf.Pdf) -> bool:
    try:
        for page in pdf.pages:
            pi = page.obj.get("/PieceInfo")
            if pi is not None and "/Illustrator" in pi:
                return True
        root_pi = pdf.Root.get("/PieceInfo")
        if root_pi is not None and "/Illustrator" in root_pi:
            return True
        creator = str(pdf.docinfo.get("/Creator", ""))
        if "Illustrator" in creator:
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _has_ai_private_data(pdf: pikepdf.Pdf) -> bool:
    try:
        for page in pdf.pages:
            pi = page.obj.get("/PieceInfo")
            if pi is None or "/Illustrator" not in pi:
                continue
            priv = pi["/Illustrator"].get("/Private")
            if priv is not None and any(str(k).startswith("/AIPrivateData") for k in priv.keys()):
                return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _page_text(path: Path) -> str:
    import pymupdf

    try:
        with pymupdf.open(path) as doc:
            return "".join(p.get_text() for p in doc)
    except Exception:  # noqa: BLE001
        return ""


def _is_esko(pdf: pikepdf.Pdf, producer: str, creator: str) -> bool:
    s = (producer + " " + creator).lower()
    if any(m in s for m in ESKO_MARKERS):
        return True
    try:
        xmp = pdf.Root.get("/Metadata")
        if xmp is not None:
            raw = xmp.read_bytes()[:200_000].decode("utf-8", "ignore").lower()
            if "esko" in raw or "xmlns:egg" in raw or "http://ns.esko" in raw:
                return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _safe_docinfo_str(val) -> str:
    if val is None:
        return ""
    try:
        s = str(val)
    except UnicodeDecodeError:
        raw = bytes(val)
        for enc in ("utf-8", "cp932", "latin-1"):
            try:
                s = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            s = raw.decode("utf-8", "replace")
    try:
        s.encode("utf-8")
        return s
    except UnicodeEncodeError:
        return s.encode("utf-8", "replace").decode("utf-8")


def detect_header_bytes(head: bytes, original_name: str) -> DetectResult | None:
    """メモリ上の先頭バイト列から非PDF/旧形式を即判定する（ディスク再オープン回避）。"""
    ext = Path(original_name).suffix.lower()

    if head.lstrip().startswith(b"%!PS-Adobe"):
        if b"Illustrator" in head or ext == ".ai":
            return DetectResult(
                "ai_legacy",
                "このAIファイルは旧形式（PostScriptベース）で保存されており、PDF互換データを含みません。"
                "Illustratorで開き「PDF互換ファイルを作成」にチェックを入れて再保存するか、PDFで書き出してください。",
            )
        return DetectResult("unsupported", "PostScript/EPS ファイルは未対応です。PDFに変換してください。")

    if b"%PDF-" not in head:
        return DetectResult("unsupported", "対応していないファイル形式です（PDF / AI のみ対応）。")
    return None


def detect_header(path: Path, original_name: str) -> DetectResult | None:
    """ヘッダのみで非PDF/旧形式を即判定する。PDF として開ける場合は None を返す。"""
    with open(path, "rb") as f:
        head = f.read(1024)
    return detect_header_bytes(head, original_name)


def detect_from_pdf(
    pdf: pikepdf.Pdf,
    path: Path,
    original_name: str,
    *,
    page_text_getter: Callable[[], str | None] | None = None,
) -> DetectResult:
    """既に開いている `pikepdf.Pdf` を再利用して形式を判定する（二重オープン回避）。"""
    ext = Path(original_name).suffix.lower()
    producer = _safe_docinfo_str(pdf.docinfo.get("/Producer")) if pdf.docinfo else ""
    creator = _safe_docinfo_str(pdf.docinfo.get("/Creator")) if pdf.docinfo else ""
    is_ai = ext == ".ai" or _is_illustrator(pdf)
    if is_ai:
        # AI プレースホルダ判定: 1ページ PDF かつ取得済みテキストがある場合は PyMuPDF 再オープンを回避
        text: str | None = None
        if page_text_getter is not None and len(pdf.pages) == 1:
            text = page_text_getter()
        if text is None:
            text = _page_text(path)
        if any(m in text for m in AI_PLACEHOLDER_MARKERS) and _has_ai_private_data(pdf):
            return DetectResult(
                "ai_no_pdf",
                "このAIファイルは「PDF互換ファイルを作成」がオフの状態で保存されているため、"
                "製版データを解析できません。Illustratorで開き、保存オプションの"
                "「PDF互換ファイルを作成」にチェックを入れて再保存してください。",
                producer,
                creator,
            )
        if any(m in text for m in AI_PLACEHOLDER_MARKERS):
            return DetectResult(
                "ai_no_pdf",
                "このAIファイルにはPDF互換データが含まれていません。"
                "「PDF互換ファイルを作成」をオンにして再保存してください。",
                producer,
                creator,
            )
        return DetectResult("ai", "", producer, creator)
    if _is_esko(pdf, producer, creator):
        return DetectResult("esko_pdf", "", producer, creator)
    return DetectResult("pdf", "", producer, creator)


def detect(path: Path, original_name: str) -> DetectResult:
    head_res = detect_header(path, original_name)
    if head_res is not None:
        return head_res

    try:
        pdf = pikepdf.open(path)
    except pikepdf.PasswordError:
        return DetectResult("unsupported", "パスワード保護されたPDFは解析できません。")
    except Exception as e:  # noqa: BLE001
        return DetectResult("unsupported", f"PDFとして読み込めませんでした: {e}")

    with pdf:
        return detect_from_pdf(pdf, path, original_name)
