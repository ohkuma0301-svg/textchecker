"""印刷シミュレーション判定のベクターパス直接フォールバック経路（pdf_path 非提供の合成 DocumentModel 用）。"""

from __future__ import annotations

import math
import re
from typing import Any
import unicodedata

import cv2
import numpy as np

from ..model import BBox, DocumentModel, Finding, PathObj
from ..ocr import OcrAdapter
from ..sim import SIM_DPI, SimParams, simulate_mask
from ..text_layout import TextLine, extract_text_lines
from .base import CheckContext
from .print_sim_metrics import (
    _GlyphSimBundle,
    _check_breakup_or_disappearance,
    _check_hole_collapse,
    _emit_line_findings,
    _obj_matches_target_plates,
    _point_in_negative_regions,
)

MAX_GLYPH_RASTER_DIM = 1400
_SUBPIXEL_SHIFT = 4
_SUBPIXEL_MUL = 1 << _SUBPIXEL_SHIFT
_OCR_TARGET_HEIGHT_PX = 56
_OCR_PAD_PX = 16


def _rasterize_glyph_mask(
    objs: list[PathObj],
    bbox: BBox,
    pad_mm: float,
    target_dpi: float = SIM_DPI,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """文字候補のベクターパスを 2400 dpi（最大辺制限付き）で 0/1 マスク化する。"""
    x0, y0, x1, y1 = bbox
    ox0 = x0 - pad_mm
    oy0 = y0 - pad_mm
    w_mm = max(x1 - x0 + pad_mm * 2.0, 0.05)
    h_mm = max(y1 - y0 + pad_mm * 2.0, 0.05)

    px_per_mm = target_dpi / 25.4
    max_side_px = max(w_mm, h_mm) * px_per_mm
    if max_side_px > MAX_GLYPH_RASTER_DIM:
        scale_down = MAX_GLYPH_RASTER_DIM / max_side_px
        px_per_mm *= scale_down
        eff_dpi = px_per_mm * 25.4
    else:
        eff_dpi = target_dpi

    w_px = max(8, int(math.ceil(w_mm * px_per_mm)))
    h_px = max(8, int(math.ceil(h_mm * px_per_mm)))
    mask = np.zeros((h_px, w_px), dtype=np.uint8)

    for obj in objs:
        polys: list[np.ndarray] = []
        for ring in obj.rings:
            if len(ring) < 2:
                continue
            pts = np.empty((len(ring), 2), dtype=np.int32)
            pts[:, 0] = np.rint(((ring[:, 0] - ox0) * px_per_mm) * _SUBPIXEL_MUL).astype(np.int32)
            pts[:, 1] = np.rint(((ring[:, 1] - oy0) * px_per_mm) * _SUBPIXEL_MUL).astype(np.int32)
            polys.append(pts)
        if not polys:
            continue
        if obj.fill is not None:
            cv2.fillPoly(mask, polys, 1, shift=_SUBPIXEL_SHIFT)
        if obj.stroke is not None and obj.stroke_width_mm > 0:
            thick = max(1, int(round(obj.stroke_width_mm * px_per_mm)))
            cv2.polylines(mask, polys, isClosed=False, color=1, thickness=thick, shift=_SUBPIXEL_SHIFT)

    return mask, eff_dpi, (ox0, oy0)


def _should_accept_ocr_ng(
    norm_before: str,
    conf_before: float,
    norm_after: str,
    conf_after: float,
    *,
    has_physical_damage: bool,
    max_hole_shrink_pct: float,
    max_lost_pct: float,
) -> tuple[bool, str | None]:
    """物理劣化ガード付き OCR NG 判定。"""
    if not norm_before or conf_before < 0.60:
        return False, None

    phys_changed = has_physical_damage or max_hole_shrink_pct >= 30.0 or max_lost_pct >= 8.0
    conf_drop = conf_before - conf_after

    if not norm_after:
        if phys_changed or conf_before >= 0.78:
            return True, f"印刷後に判読不能（元:「{norm_before}」信頼度 {conf_before:.0%} → 読取不可）"
        return False, None

    if norm_before != norm_after:
        if phys_changed:
            return True, f"印刷後にOCR誤読・欠落（元:「{norm_before}」→ 印刷後:「{norm_after}」）"
        if conf_drop >= 0.25 and conf_after < 0.55:
            return True, f"印刷後にOCR誤読・欠落（元:「{norm_before}」→ 印刷後:「{norm_after}」）"
        return False, None

    if phys_changed and conf_before >= 0.70 and (conf_after < 0.45 or conf_drop >= 0.25):
        return True, f"印刷後に判読性が急落（「{norm_before}」信頼度 {conf_before:.0%} → {conf_after:.0%}）"

    return False, None


def _blit_mask_as_black(
    canvas: np.ndarray,
    mask_01: np.ndarray,
    ox: int,
    oy: int,
    dst_w: int,
    dst_h: int,
) -> None:
    if dst_w <= 0 or dst_h <= 0 or mask_01.size == 0:
        return
    img_gray = ((1 - mask_01) * 255).astype(np.uint8)
    interp = cv2.INTER_AREA if dst_w < mask_01.shape[1] else cv2.INTER_LINEAR
    resized = cv2.resize(img_gray, (dst_w, dst_h), interpolation=interp)

    ch, cw = canvas.shape
    sx0 = max(0, -ox)
    sy0 = max(0, -oy)
    dx0 = max(0, ox)
    dy0 = max(0, oy)
    dx1 = min(cw, ox + dst_w)
    dy1 = min(ch, oy + dst_h)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    patch = resized[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
    canvas[dy0:dy1, dx0:dx1] = np.minimum(canvas[dy0:dy1, dx0:dx1], patch)


def _assemble_line_ocr_images(
    line: TextLine,
    bundles: list[_GlyphSimBundle],
) -> tuple[np.ndarray, np.ndarray]:
    """行内の各文字の Before / After マスクを同じ座標配置で白地黒文字 BGR 行画像に合成する。"""
    if not bundles:
        blank = np.full((_OCR_TARGET_HEIGHT_PX + _OCR_PAD_PX * 2, 64, 3), 255, dtype=np.uint8)
        return blank, blank.copy()

    if line.direction == "v":
        cell_mm = max(max(b.glyph.width, b.glyph.height) for b in bundles)
        scale = _OCR_TARGET_HEIGHT_PX / max(cell_mm, 0.1)
        step_px = int(math.ceil(cell_mm * scale * 1.15))
        w_px = step_px * len(bundles) + _OCR_PAD_PX * 2
        h_px = int(math.ceil(cell_mm * scale)) + _OCR_PAD_PX * 2
        before_canvas = np.full((h_px, w_px), 255, dtype=np.uint8)
        after_canvas = np.full((h_px, w_px), 255, dtype=np.uint8)

        for idx, b in enumerate(bundles):
            gw = b.glyph.width
            gh = b.glyph.height
            dst_w = max(2, int(round(b.letter_before.shape[1] * (scale / (b.eff_dpi / 25.4)))))
            dst_h = max(2, int(round(b.letter_before.shape[0] * (scale / (b.eff_dpi / 25.4)))))
            ox = _OCR_PAD_PX + idx * step_px + int((step_px - gw * scale) * 0.5)
            oy = _OCR_PAD_PX + int((cell_mm * scale - gh * scale) * 0.5)
            pad_x_px = int(round((b.glyph.bbox[0] - b.origin_mm[0]) * scale))
            pad_y_px = int(round((b.glyph.bbox[1] - b.origin_mm[1]) * scale))
            _blit_mask_as_black(before_canvas, b.letter_before, ox - pad_x_px, oy - pad_y_px, dst_w, dst_h)
            _blit_mask_as_black(after_canvas, b.letter_after, ox - pad_x_px, oy - pad_y_px, dst_w, dst_h)

        return (
            cv2.cvtColor(before_canvas, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(after_canvas, cv2.COLOR_GRAY2BGR),
        )

    lx0, ly0, lx1, ly1 = line.bbox
    w_mm = max(lx1 - lx0, 0.1)
    h_mm = max(ly1 - ly0, 0.1)
    scale = _OCR_TARGET_HEIGHT_PX / h_mm
    w_px = int(math.ceil(w_mm * scale)) + _OCR_PAD_PX * 2
    h_px = int(math.ceil(h_mm * scale)) + _OCR_PAD_PX * 2
    before_canvas = np.full((h_px, w_px), 255, dtype=np.uint8)
    after_canvas = np.full((h_px, w_px), 255, dtype=np.uint8)

    for b in bundles:
        px_per_mm = b.eff_dpi / 25.4
        dst_w = max(2, int(round(b.letter_before.shape[1] * (scale / px_per_mm))))
        dst_h = max(2, int(round(b.letter_before.shape[0] * (scale / px_per_mm))))
        ox = _OCR_PAD_PX + int(round((b.origin_mm[0] - lx0) * scale))
        oy = _OCR_PAD_PX + int(round((b.origin_mm[1] - ly0) * scale))
        _blit_mask_as_black(before_canvas, b.letter_before, ox, oy, dst_w, dst_h)
        _blit_mask_as_black(after_canvas, b.letter_after, ox, oy, dst_w, dst_h)

    return (
        cv2.cvtColor(before_canvas, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(after_canvas, cv2.COLOR_GRAY2BGR),
    )


def _norm_ocr_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text)
    s = re.sub(r"\s+", "", s)
    return s


def run_vector_check(
    *,
    check_id: str,
    doc: DocumentModel,
    ctx: CheckContext,
    params: SimParams,
    negative_regions: list[dict[str, Any]],
    target_plate_set: set[str] | None,
    ocr: OcrAdapter | None,
) -> list[Finding]:
    """pdf_path が渡されない合成 DocumentModel 向けのベクターパス直接判定。"""
    ctx.report_progress(3, 0, 0, "extract")

    lines: list[TextLine] = ctx.shared.get("text_lines")
    if lines is None:
        lines = extract_text_lines(doc)
        ctx.shared["text_lines"] = lines

    total_lines = len(lines)
    if total_lines == 0:
        ctx.report_progress(100, 0, 0, "done")
        return []
    ctx.report_progress(8, 0, total_lines, "simulate")

    obj_maps = [{o.id: o for o in p.objects} for p in doc.pages]
    pad_mm = max(0.35, max(params.gain_v_mm, params.gain_h_mm) * 2.5 + 0.15)
    findings: list[Finding] = []

    for line_idx, line in enumerate(lines):
        ctx.check_cancelled()
        omap = obj_maps[line.page]
        bundles: list[_GlyphSimBundle] = []
        n_glyphs = max(1, len(line.glyphs))

        for g_idx, g in enumerate(line.glyphs):
            ctx.check_cancelled()
            if g_idx > 0 and g_idx % 8 == 0:
                frac = (line_idx + (g_idx / n_glyphs) * 0.75) / total_lines
                ctx.report_progress(min(97, 8 + int(frac * 90)), line_idx, total_lines, "simulate")
            objs = [omap[oid] for oid in g.object_ids if oid in omap]
            if not objs:
                continue

            is_neg = _point_in_negative_regions(line.page, g.cx, g.cy, negative_regions)
            if target_plate_set is not None and not is_neg:
                objs = [o for o in objs if _obj_matches_target_plates(o, target_plate_set)]
                if not objs:
                    continue

            glyph_mask, eff_dpi, origin_mm = _rasterize_glyph_mask(objs, g.bbox, pad_mm, SIM_DPI)
            if not np.any(glyph_mask):
                continue

            ink_mask = (1 - glyph_mask).astype(np.uint8) if is_neg else glyph_mask
            sim = simulate_mask(ink_mask, params, dpi=eff_dpi, negative=is_neg)

            letter_before = (1 - sim.before).astype(np.uint8) if is_neg else sim.before
            letter_after = (1 - sim.after).astype(np.uint8) if is_neg else sim.after
            px_per_mm = eff_dpi / 25.4

            reasons_a, lost_pct, focus_a = _check_breakup_or_disappearance(
                letter_before, letter_after, px_per_mm, origin_mm, is_neg
            )
            if not is_neg:
                reasons_b, collapsed_holes, max_shrink_pct, total_shrink_pct, focus_b = _check_hole_collapse(
                    letter_before, letter_after, px_per_mm, origin_mm
                )
            else:
                reasons_b, collapsed_holes, max_shrink_pct, total_shrink_pct, focus_b = [], 0, 0.0, 0.0, None

            bundles.append(
                _GlyphSimBundle(
                    glyph=g,
                    negative=is_neg,
                    eff_dpi=eff_dpi,
                    origin_mm=origin_mm,
                    letter_before=letter_before,
                    letter_after=letter_after,
                    sim=sim,
                    reasons_a=reasons_a,
                    reasons_b=reasons_b,
                    focus_point=focus_a or focus_b,
                    max_hole_shrink_pct=max_shrink_pct,
                    total_hole_shrink_pct=total_shrink_pct,
                    collapsed_holes=collapsed_holes,
                    lost_area_pct=lost_pct,
                )
            )

        if not bundles:
            pct = min(98, 8 + int(round(((line_idx + 1) / total_lines) * 90)))
            ctx.report_progress(pct, line_idx + 1, total_lines, "simulate")
            continue

        has_phys = any(b.reasons_a or b.reasons_b for b in bundles)
        max_hs = max((b.max_hole_shrink_pct for b in bundles), default=0.0)
        max_ls = max((b.lost_area_pct for b in bundles), default=0.0)

        ocr_ng_reason: str | None = None
        ocr_extra: dict[str, Any] = {}
        if ocr is not None:
            ctx.check_cancelled()
            ocr_pct = min(98, 8 + int(((line_idx + 0.8) / total_lines) * 90))
            ctx.report_progress(ocr_pct, line_idx, total_lines, "ocr")
            before_img, after_img = _assemble_line_ocr_images(line, bundles)
            text_before, conf_before = ocr.recognize_line(before_img)
            norm_before = _norm_ocr_text(text_before)

            if norm_before and conf_before >= 0.60:
                text_after, conf_after = ocr.recognize_line(after_img)
                norm_after = _norm_ocr_text(text_after)
                accepted, reason = _should_accept_ocr_ng(
                    norm_before,
                    conf_before,
                    norm_after,
                    conf_after,
                    has_physical_damage=has_phys,
                    max_hole_shrink_pct=max_hs,
                    max_lost_pct=max_ls,
                )
                if accepted and reason is not None:
                    ocr_ng_reason = reason
                    ocr_extra = {
                        "sub_type": "ocr_degraded",
                        "ocr_before": text_before,
                        "ocr_after": text_after,
                        "conf_before": round(conf_before, 3),
                        "conf_after": round(conf_after, 3),
                    }

        _emit_line_findings(
            page_idx=line.page,
            plate_label=None,
            line_bbox=line.bbox,
            bundles=bundles,
            ocr_ng_reason=ocr_ng_reason,
            ocr_extra=ocr_extra,
            severe_crushing_is_ng=False,
            check_id=check_id,
            findings=findings,
        )

        pct_done = min(98, 8 + int(round(((line_idx + 1) / total_lines) * 90)))
        ctx.report_progress(pct_done, line_idx + 1, total_lines, "simulate")

    ctx.report_progress(100, total_lines, total_lines, "done")
    return findings
