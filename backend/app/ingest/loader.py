"""PDF / AI ファイル → DocumentModel 変換。"""

from __future__ import annotations

import io
from pathlib import Path
import re
from typing import Callable

import pikepdf
import pymupdf

from ..model import (
    PROCESS_INKS,
    Alert,
    DocumentModel,
    InkInfo,
    Layer,
    LiveTextSpan,
    Page,
)
from ..pdf.colorspace import ALL_INKS, PROCESS_DISPLAY, ColorSpaceResolver
from ..pdf.interpreter import ContentInterpreter, apply, display_matrix
from ..render.mupdf_sep import extract_page_spots_and_live_text, is_mupdf_spot_available
from .detect import DetectResult, detect_from_pdf, detect_header, detect_header_bytes

# 高速ストリームスキャン用正規表現（parse_vectors=False 時）
_RE_RGB_OP = re.compile(rb"(?:^|[\s\x00-\x20])(?:rg|RG)(?=[\s\x00-\x20/\[(]|$)")
_RE_NON_CMYK_CS = re.compile(rb"/(?:DeviceRGB|CalRGB|Lab)(?=[\s\x00-\x20/\[(]|$)")


class IngestError(Exception):
    def __init__(self, result: DetectResult):
        super().__init__(result.message)
        self.result = result


def _box(page_obj, key: str, base, fallback=None):
    v = page_obj.get(key)
    if v is None:
        return fallback
    b = [float(x) for x in v]
    p0 = apply(base, b[0], b[1])
    p1 = apply(base, b[2], b[3])
    return (
        round(min(p0[0], p1[0]), 4),
        round(min(p0[1], p1[1]), 4),
        round(max(p0[0], p1[0]), 4),
        round(max(p0[1], p1[1]), 4),
    )


def _safe_text(obj, default: str = "") -> str:
    if obj is None:
        return default
    try:
        s = str(obj)
    except UnicodeDecodeError:
        raw = bytes(obj)
        for enc in ("utf-8", "cp932", "euc_jp", "latin-1"):
            try:
                s = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            s = raw.decode("utf-8", "replace")
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in s):
        raw = s.encode("utf-8", "surrogateescape")
        for enc in ("utf-8", "cp932", "euc_jp", "latin-1"):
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


def _layers(pdf: pikepdf.Pdf) -> list[Layer]:
    ocp = pdf.Root.get("/OCProperties")
    if ocp is None:
        return []
    off = set()
    d = ocp.get("/D")
    if d is not None and d.get("/OFF") is not None:
        off = {o.objgen for o in d["/OFF"]}
    out = []
    for ocg in ocp.get("/OCGs", []):
        name = _safe_text(ocg.get("/Name"), "?")
        out.append(Layer(name=name, visible=ocg.objgen not in off))
    return out


def _live_text(doc: pymupdf.Document, page_index: int, base) -> list[LiveTextSpan]:
    """PyMuPDF でライブテキスト（アウトライン化されていない文字）を検出する。"""
    spans: list[LiveTextSpan] = []
    page = doc[page_index]
    inv = ~page.transformation_matrix  # MuPDF 座標 → PDF ユーザー空間
    d = page.get_text("dict")
    for block in d.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = span.get("text", "").strip()
                if not text:
                    continue
                r = pymupdf.Rect(span["bbox"]) * inv
                p0 = apply(base, r.x0, r.y0)
                p1 = apply(base, r.x1, r.y1)
                spans.append(
                    LiveTextSpan(
                        page=page_index,
                        bbox=(min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1])),
                        text=_safe_text(text),
                        font=_safe_text(span.get("font", "")),
                    )
                )
    return spans


def _scan_resources_spots(
    resources,
    resolver: ColorSpaceResolver,
    spot_display: dict[str, tuple[int, int, int]],
    visited: set[tuple[int, int]],
    depth: int = 0,
) -> None:
    """ページおよび入れ子 Form XObject / Pattern / Shading の /ColorSpace から特色版を漏れなく収集する。"""
    if resources is None or depth > 12:
        return
    try:
        cs_dict = resources.get("/ColorSpace")
        if cs_dict is not None:
            for _, cs_obj in cs_dict.items():
                cs = resolver.resolve(cs_obj, resources)
                spot_display.update(cs.spot_display)
        xobjs = resources.get("/XObject")
        if xobjs is not None:
            for _, xobj in xobjs.items():
                try:
                    og = xobj.objgen if getattr(xobj, "is_indirect", False) else None
                    if og is not None:
                        if og in visited:
                            continue
                        visited.add(og)
                    sub = str(xobj.get("/Subtype", ""))
                    if sub == "/Form":
                        _scan_resources_spots(xobj.get("/Resources"), resolver, spot_display, visited, depth + 1)
                    elif sub == "/Image":
                        csobj = xobj.get("/ColorSpace")
                        if csobj is not None:
                            cs = resolver.resolve(csobj, resources)
                            spot_display.update(cs.spot_display)
                except Exception:  # noqa: BLE001
                    continue
    except Exception:  # noqa: BLE001
        pass


def _iter_page_content_chunks(page_obj):
    """ページの /Contents（単一ストリームまたは配列）を連結コピーなしで順次返す。"""
    contents = page_obj.get("/Contents")
    if contents is None:
        return
    try:
        if isinstance(contents, pikepdf.Array):
            for item in contents:
                try:
                    yield item.read_bytes()
                except Exception:  # noqa: BLE001
                    continue
        else:
            yield contents.read_bytes()
    except Exception:  # noqa: BLE001
        return


def _scan_raw_stream_signals(raw: bytes) -> int:
    if not raw:
        return 0
    if b"rg" in raw or b"RG" in raw:
        cnt = len(_RE_RGB_OP.findall(raw))
        if cnt > 0:
            return cnt
    if b"RGB" in raw or b"Lab" in raw:
        return len(_RE_NON_CMYK_CS.findall(raw))
    return 0


def _fast_scan_extgstate_transparency(resources) -> bool:
    if resources is None:
        return False
    try:
        gs_dict = resources.get("/ExtGState")
        if gs_dict is None:
            return False
        for _, gs in gs_dict.items():
            try:
                if gs.get("/SMask") is not None and str(gs.get("/SMask")) != "/None":
                    return True
                bm = gs.get("/BM")
                if bm is not None and str(bm) not in ("/Normal", "/Compatible"):
                    return True
                for alpha_key in ("/ca", "/CA"):
                    av = gs.get(alpha_key)
                    if av is not None and float(av) < 0.999:
                        return True
            except Exception:  # noqa: BLE001
                continue
    except Exception:  # noqa: BLE001
        pass
    return False


def _fast_scan_page_signals(
    obj,
    visited_xobjs: set[tuple[int, int]],
    *,
    is_form: bool = False,
    depth: int = 0,
) -> tuple[int, bool]:
    """ベクターパス展開を省略しつつ、RGB/Lab 色指定件数と透明効果の有無を高速検出する。"""
    if depth > 12:
        return 0, False
    unresolved = 0
    transparency = False

    resources = obj.get("/Resources")
    if _fast_scan_extgstate_transparency(resources):
        transparency = True

    try:
        if is_form:
            unresolved += _scan_raw_stream_signals(obj.read_bytes())
        else:
            for chunk in _iter_page_content_chunks(obj):
                unresolved += _scan_raw_stream_signals(chunk)
    except Exception:  # noqa: BLE001
        pass

    if resources is not None:
        try:
            xobjs = resources.get("/XObject")
            if xobjs is not None:
                for _, xobj in xobjs.items():
                    try:
                        og = xobj.objgen if getattr(xobj, "is_indirect", False) else None
                        if og is not None:
                            if og in visited_xobjs:
                                continue
                            visited_xobjs.add(og)
                        sub = str(xobj.get("/Subtype", ""))
                        if sub == "/Form":
                            if xobj.get("/Group") is not None:
                                transparency = True
                            u2, t2 = _fast_scan_page_signals(xobj, visited_xobjs, is_form=True, depth=depth + 1)
                            unresolved += u2
                            transparency |= t2
                        elif sub == "/Image":
                            if xobj.get("/SMask") is not None:
                                transparency = True
                            cs_obj = xobj.get("/ColorSpace")
                            if cs_obj is not None:
                                cs_s = str(cs_obj)
                                if cs_s in ("/DeviceRGB", "/RGB"):
                                    unresolved += 1
                    except Exception:  # noqa: BLE001
                        continue
        except Exception:  # noqa: BLE001
            pass

    return unresolved, transparency


def load(
    path: Path,
    original_name: str,
    *,
    parse_vectors: bool = True,
    pdf_bytes: bytes | None = None,
    prefetched_page0: tuple[list[str], list[tuple[tuple[float, float, float, float], str, str]]] | None = None,
    on_page0_size: Callable[[float, float], None] | None = None,
    page0_prefetch_getter: Callable[[], tuple[list[str], list[tuple[tuple[float, float, float, float], str, str]]] | None] | None = None,
) -> DocumentModel:
    head_res = detect_header_bytes(pdf_bytes[:1024], original_name) if pdf_bytes is not None else detect_header(path, original_name)
    if head_res is not None:
        raise IngestError(head_res)

    try:
        pdf = pikepdf.open(io.BytesIO(pdf_bytes)) if pdf_bytes is not None else pikepdf.open(path)
    except pikepdf.PasswordError:
        raise IngestError(DetectResult("unsupported", "パスワード保護されたPDFは解析できません。"))
    except Exception as e:  # noqa: BLE001
        raise IngestError(DetectResult("unsupported", f"PDFとして読み込めませんでした: {e}"))

    cached_pf0: tuple[list[str], list[tuple[tuple[float, float, float, float], str, str]]] | None = prefetched_page0
    fetched_pf0 = prefetched_page0 is not None

    def _get_pf0():
        nonlocal cached_pf0, fetched_pf0
        if not fetched_pf0:
            fetched_pf0 = True
            if page0_prefetch_getter is not None:
                cached_pf0 = page0_prefetch_getter()
        return cached_pf0

    def _page0_text_getter() -> str | None:
        pf = _get_pf0()
        if pf is None:
            return None
        return " ".join(txt for _, txt, _ in pf[1])

    with pdf:
        det = detect_from_pdf(
            pdf,
            path,
            original_name,
            page_text_getter=_page0_text_getter if (page0_prefetch_getter is not None or prefetched_page0 is not None) else None,
        )
        if det.kind in ("unsupported", "ai_no_pdf", "ai_legacy"):
            raise IngestError(det)

        source_format = {"pdf": "pdf", "esko_pdf": "esko_pdf", "ai": "ai"}[det.kind]
        doc = DocumentModel(source_name=original_name, source_format=source_format, producer=det.producer)  # type: ignore[arg-type]
        resolver = ColorSpaceResolver()
        spot_display: dict[str, tuple[int, int, int]] = {}
        used_inks: set[str] = set()
        transparency = False
        unresolved = 0
        mupdf_spots_ok = is_mupdf_spot_available()

        mupdf_doc: pymupdf.Document | None = None
        try:
            doc.layers = _layers(pdf)
            visited_xobjs: set[tuple[int, int]] = set()
            visited_signal_xobjs: set[tuple[int, int]] = set()
            for i, page in enumerate(pdf.pages):
                media = [float(v) for v in page.obj.get("/MediaBox", [0, 0, 595, 842])]
                rotate = int(page.obj.get("/Rotate", 0)) % 360
                base = display_matrix((media[0], media[1], media[2], media[3]), rotate)
                mb = _box(page.obj, "/MediaBox", base)
                w = mb[2] - mb[0]
                h = mb[3] - mb[1]
                if i == 0 and on_page0_size is not None:
                    on_page0_size(w, h)
                _scan_resources_spots(page.obj.get("/Resources"), resolver, spot_display, visited_xobjs)
                pg = Page(
                    index=i,
                    width_mm=w,
                    height_mm=h,
                    media_box=mb,
                    trim_box=_box(page.obj, "/TrimBox", base),
                    bleed_box=_box(page.obj, "/BleedBox", base),
                    rotate=rotate,
                )
                if parse_vectors:
                    res = ContentInterpreter(i, page, resolver).run()
                    pg.objects = res.objects
                    spot_display.update(res.spot_display)
                    used_inks |= res.used_inks
                    transparency |= res.uses_transparency
                    unresolved += res.unresolved_color_count
                else:
                    u_cnt, t_flag = _fast_scan_page_signals(page.obj, visited_signal_xobjs)
                    unresolved += u_cnt
                    transparency |= t_flag

                if not parse_vectors and mupdf_spots_ok:
                    try:
                        pf0 = _get_pf0() if i == 0 else None
                        if i == 0 and pf0 is not None:
                            page_spots, raw_spans = pf0
                        else:
                            # MuPDF の共有ページキャッシュをここで温め、特色名とライブテキストを 1 回で同時取得
                            page_spots, raw_spans = extract_page_spots_and_live_text(path, i)
                        used_inks.update(page_spots)
                        pg.live_text = [
                            LiveTextSpan(
                                page=i,
                                bbox=(
                                    min(p0[0], p1[0]),
                                    min(p0[1], p1[1]),
                                    max(p0[0], p1[0]),
                                    max(p0[1], p1[1]),
                                ),
                                text=_safe_text(txt),
                                font=_safe_text(fnt),
                            )
                            for (bx0, by0, bx1, by1), txt, fnt in raw_spans
                            for p0, p1 in ((apply(base, bx0, by0), apply(base, bx1, by1)),)
                        ]
                    except Exception:  # noqa: BLE001
                        if mupdf_doc is None:
                            mupdf_doc = pymupdf.open(path)
                        pg.live_text = _live_text(mupdf_doc, i, base)
                else:
                    if mupdf_doc is None:
                        mupdf_doc = pymupdf.open(path)
                    pg.live_text = _live_text(mupdf_doc, i, base)
                doc.pages.append(pg)
        finally:
            if mupdf_doc is not None:
                mupdf_doc.close()

    # 版リスト: プロセス4色（使用の有無に関わらず）＋使用されている特色
    for n in PROCESS_INKS:
        doc.inks[n] = InkInfo(n, "process", PROCESS_DISPLAY[n])
    for n in sorted(used_inks | set(spot_display)):
        if n in PROCESS_INKS or n in (ALL_INKS, "All", "None"):
            continue
        doc.inks[n] = InkInfo(n, "spot", spot_display.get(n, (128, 128, 128)))

    if det.kind == "esko_pdf":
        doc.alerts.append(Alert("info", "esko_pdf", "Esko系の正規化PDFとして読み込みました。"))
    if transparency:
        doc.alerts.append(
            Alert("warning", "transparency", "透明効果（不透明度・描画モード・ソフトマスク）が含まれています。ノセ判定の表示は実際の出力と異なる場合があります。")
        )
    if unresolved:
        doc.alerts.append(
            Alert(
                "info",
                "rgb_converted_cmyk",
                f"RGB・Lab等の色指定が {unresolved} 箇所あります（自動で CMYK 4版へ分解してシミュレーションします）。",
            )
        )
    if any(p.live_text for p in doc.pages):
        n = sum(len(p.live_text) for p in doc.pages)
        doc.alerts.append(
            Alert("warning", "live_text", f"アウトライン化されていない文字が {n} 箇所あります（本ツールはアウトライン化済みデータを前提としています）。")
        )
    return doc
