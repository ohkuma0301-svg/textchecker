"""PDF / AI ファイル → DocumentModel 変換。"""

from __future__ import annotations

from pathlib import Path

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
from .detect import DetectResult, detect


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
        name = str(ocg.get("/Name", "?"))
        out.append(Layer(name=name, visible=ocg.objgen not in off))
    return out


def _live_text(path: Path, page_index: int, base) -> list[LiveTextSpan]:
    """PyMuPDF でライブテキスト（アウトライン化されていない文字）を検出する。"""
    spans: list[LiveTextSpan] = []
    with pymupdf.open(path) as doc:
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
                            text=text,
                            font=span.get("font", ""),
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


def load(path: Path, original_name: str) -> DocumentModel:
    det = detect(path, original_name)
    if det.kind in ("unsupported", "ai_no_pdf", "ai_legacy"):
        raise IngestError(det)

    source_format = {"pdf": "pdf", "esko_pdf": "esko_pdf", "ai": "ai"}[det.kind]
    doc = DocumentModel(source_name=original_name, source_format=source_format, producer=det.producer)  # type: ignore[arg-type]
    resolver = ColorSpaceResolver()
    spot_display: dict[str, tuple[int, int, int]] = {}
    used_inks: set[str] = set()
    transparency = False
    unresolved = 0

    with pikepdf.open(path) as pdf:
        doc.layers = _layers(pdf)
        visited_xobjs: set[tuple[int, int]] = set()
        for i, page in enumerate(pdf.pages):
            _scan_resources_spots(page.obj.get("/Resources"), resolver, spot_display, visited_xobjs)
            media = [float(v) for v in page.obj.get("/MediaBox", [0, 0, 595, 842])]
            rotate = int(page.obj.get("/Rotate", 0)) % 360
            base = display_matrix((media[0], media[1], media[2], media[3]), rotate)
            mb = _box(page.obj, "/MediaBox", base)
            w = mb[2] - mb[0]
            h = mb[3] - mb[1]
            pg = Page(
                index=i,
                width_mm=w,
                height_mm=h,
                media_box=mb,
                trim_box=_box(page.obj, "/TrimBox", base),
                bleed_box=_box(page.obj, "/BleedBox", base),
                rotate=rotate,
            )
            res = ContentInterpreter(i, page, resolver).run()
            pg.objects = res.objects
            spot_display.update(res.spot_display)
            used_inks |= res.used_inks
            transparency |= res.uses_transparency
            unresolved += res.unresolved_color_count
            pg.live_text = _live_text(path, i, base)
            doc.pages.append(pg)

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
