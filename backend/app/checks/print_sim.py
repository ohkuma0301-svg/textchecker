"""印刷結果シミュレーター判定プラグイン（Before vs After 3基準比較）。

単純な mm 閾値での直接アラートをやめ、2400 dpi の物理シミュレーション結果（After）を
元データ（Before）と比較し、文字として実際に壊れた箇所だけを厳選して指摘する:
  (c) Before/After OCR 再読込比較での誤読・欠落・信頼度急落 -> NG（最優先）
  (a) 連結成分の分断・消滅（線が途切れた・画線が消えた）       -> WARN
  (b) 閉じた白抜き穴（口・日・あ・ぱ等）の大幅縮小・閉塞       -> WARN
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import unicodedata
from typing import Any

import cv2
import numpy as np

from ..model import PROCESS_INKS, BBox, DocumentModel, Finding, PathObj
from ..ocr import OcrAdapter, get_default_ocr
from ..sim import SIM_DPI, SimParams, SimResult, simulate_mask
from ..text_layout import GlyphCandidate, TextLine, extract_text_lines
from .base import CheckContext, CheckPlugin, ParamSpec

MAX_GLYPH_RASTER_DIM = 1400
_SUBPIXEL_SHIFT = 4
_SUBPIXEL_MUL = 1 << _SUBPIXEL_SHIFT

# OCR 行画像の高さ（RapidOCR の PP-OCRv4 最適サイズ）
_OCR_TARGET_HEIGHT_PX = 56
_OCR_PAD_PX = 16


@dataclass
class _GlyphSimBundle:
    glyph: GlyphCandidate
    negative: bool
    eff_dpi: float
    origin_mm: tuple[float, float]
    letter_before: np.ndarray  # uint8 0/1 (1=文字形状)
    letter_after: np.ndarray   # uint8 0/1 (1=シミュレート後の文字形状)
    sim: SimResult
    reasons_a: list[str] = field(default_factory=list)
    reasons_b: list[str] = field(default_factory=list)
    focus_point: tuple[float, float] | None = None
    max_hole_shrink_pct: float = 0.0
    collapsed_holes: int = 0
    lost_area_pct: float = 0.0


def _point_in_negative_regions(
    page: int,
    cx: float,
    cy: float,
    negative_regions: list[dict[str, Any]],
) -> bool:
    for reg in negative_regions:
        try:
            r_page = int(reg.get("page", 0))
            if r_page != page:
                continue
            bx0, by0, bx1, by1 = reg["bbox"]
            x0, x1 = (float(bx0), float(bx1)) if bx0 <= bx1 else (float(bx1), float(bx0))
            y0, y1 = (float(by0), float(by1)) if by0 <= by1 else (float(by1), float(by0))
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                return True
        except Exception:
            continue
    return False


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


def _check_breakup_or_disappearance(
    before_fg: np.ndarray,
    after_fg: np.ndarray,
    px_per_mm: float,
    origin_mm: tuple[float, float],
    negative: bool,
) -> tuple[list[str], float, tuple[float, float] | None]:
    """(a) 連結成分の分断・消滅を検出する。ハライ先端の軽微な短縮は無視する。"""
    reasons: list[str] = []
    focus: tuple[float, float] | None = None

    area_before = int(np.count_nonzero(before_fg))
    if area_before == 0:
        return reasons, 0.0, None
    area_after = int(np.count_nonzero(after_fg))
    lost_pct = max(0.0, (1.0 - area_after / area_before) * 100.0)

    # 微小ゴミ成分を除外する最小面積（0.04mm 四方相当）
    min_comp_px = max(4, int(round((0.04 * px_per_mm) ** 2)))
    # 意味のあるパーツ（濁点・点・画線）とみなす最小面積（0.08mm 四方相当）
    sig_comp_px = max(12, int(round((0.08 * px_per_mm) ** 2)))

    n_b, lbl_b, stats_b, cent_b = cv2.connectedComponentsWithStats(before_fg, connectivity=8)
    n_a, lbl_a, stats_a, _ = cv2.connectedComponentsWithStats(after_fg, connectivity=8)

    valid_b = [i for i in range(1, n_b) if int(stats_b[i, cv2.CC_STAT_AREA]) >= min_comp_px]
    valid_a = [i for i in range(1, n_a) if int(stats_a[i, cv2.CC_STAT_AREA]) >= min_comp_px]

    # 1) 文字全体の消滅
    if area_after / area_before < 0.08 or not valid_a:
        kind = "白抜き文字の完全潰れ" if negative else "画線の消滅（カスレ）"
        reasons.append(f"{kind}（残存面積 {100.0 - lost_pct:.0f}%）")
        ys, xs = np.nonzero(before_fg)
        focus = (
            origin_mm[0] + float(xs.mean()) / px_per_mm,
            origin_mm[1] + float(ys.mean()) / px_per_mm,
        )
        return reasons, lost_pct, focus

    # 2) 各連結成分ごとの「分断」または「パーツ消滅（濁点・画線欠落）」
    split_count = 0
    vanished_parts = 0
    for bi in valid_b:
        b_area = int(stats_b[bi, cv2.CC_STAT_AREA])
        b_mask = lbl_b == bi
        overlap_labels, overlap_counts = np.unique(lbl_a[b_mask], return_counts=True)

        surviving_px = 0
        matched_a_parts = 0
        for albl, cnt in zip(overlap_labels, overlap_counts):
            if albl == 0:
                continue
            surviving_px += int(cnt)
            a_area = int(stats_a[albl, cv2.CC_STAT_AREA])
            # 元成分の 5% 以上、かつ有効サイズの独立破片に割れたものを数える
            if a_area >= min_comp_px and cnt >= max(min_comp_px, int(b_area * 0.05)):
                matched_a_parts += 1

        if b_area >= sig_comp_px and (surviving_px / b_area) < 0.12:
            vanished_parts += 1
            if focus is None:
                focus = (
                    origin_mm[0] + float(cent_b[bi][0]) / px_per_mm,
                    origin_mm[1] + float(cent_b[bi][1]) / px_per_mm,
                )
        elif matched_a_parts >= 2:
            split_count += 1
            if focus is None:
                # 途切れた位置（元は1・後は0）の重心
                gap_ys, gap_xs = np.nonzero(b_mask & (after_fg == 0))
                if len(gap_xs) > 0:
                    focus = (
                        origin_mm[0] + float(gap_xs.mean()) / px_per_mm,
                        origin_mm[1] + float(gap_ys.mean()) / px_per_mm,
                    )

    if split_count > 0:
        reasons.append(f"画線の分断（{split_count}箇所で線が途切れ）")
    if vanished_parts > 0:
        kind = "白抜きパーツ潰れ" if negative else "一部画線・点の欠落"
        reasons.append(f"{kind}（{vanished_parts}箇所消滅）")

    return reasons, lost_pct, focus


def _check_hole_collapse(
    before_fg: np.ndarray,
    after_fg: np.ndarray,
    px_per_mm: float,
    origin_mm: tuple[float, float],
) -> tuple[list[str], int, float, tuple[float, float] | None]:
    """(b) 文字内部の閉じた白抜き穴（口・日・あ・ぱ等）の閉塞・大幅縮小を検出する。

    外周と繋がった鋭角の谷・ハライ隙間は外部背景成分となるため一切誤検出しない。
    """
    reasons: list[str] = []
    focus: tuple[float, float] | None = None

    # 2px パディングして外部背景を確実に (0, 0) の単一連結成分にする
    pad = 2
    b_pad = np.pad(before_fg, pad, mode="constant", constant_values=0)
    a_pad = np.pad(after_fg, pad, mode="constant", constant_values=0)

    n_holes, hole_lbl, hole_stats, hole_cent = cv2.connectedComponentsWithStats(
        (1 - b_pad).astype(np.uint8), connectivity=4
    )
    ext_label = int(hole_lbl[0, 0])

    # 有効な白抜き穴とみなす最小等価直径 0.08mm 以上（極小ポリゴン誤差を除外）
    min_hole_area = max(9, int(round(math.pi * ((0.04 * px_per_mm) ** 2))))

    collapsed = 0
    shrunk = 0
    max_shrink_pct = 0.0

    for hi in range(1, n_holes):
        if hi == ext_label:
            continue
        h_area = int(hole_stats[hi, cv2.CC_STAT_AREA])
        if h_area < min_hole_area:
            continue
        h_mask = hole_lbl == hi
        surviving = int(np.count_nonzero(h_mask & (a_pad == 0)))
        shrink_ratio = 1.0 - (surviving / h_area)
        shrink_pct = shrink_ratio * 100.0
        if shrink_pct > max_shrink_pct:
            max_shrink_pct = shrink_pct

        if surviving <= 2:
            collapsed += 1
            if focus is None:
                focus = (
                    origin_mm[0] + float(hole_cent[hi][0] - pad) / px_per_mm,
                    origin_mm[1] + float(hole_cent[hi][1] - pad) / px_per_mm,
                )
        elif shrink_ratio >= 0.60:
            shrunk += 1
            if focus is None:
                focus = (
                    origin_mm[0] + float(hole_cent[hi][0] - pad) / px_per_mm,
                    origin_mm[1] + float(hole_cent[hi][1] - pad) / px_per_mm,
                )

    if collapsed > 0:
        reasons.append(f"白抜き穴の完全閉塞（{collapsed}箇所潰れ）")
    if shrunk > 0:
        reasons.append(f"白抜き穴の大幅縮小（{shrunk}箇所、最大 -{max_shrink_pct:.0f}%）")

    return reasons, collapsed, max_shrink_pct, focus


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
            # パディング分オフセット補正
            pad_x_px = int(round((b.glyph.bbox[0] - b.origin_mm[0]) * scale))
            pad_y_px = int(round((b.glyph.bbox[1] - b.origin_mm[1]) * scale))
            _blit_mask_as_black(before_canvas, b.letter_before, ox - pad_x_px, oy - pad_y_px, dst_w, dst_h)
            _blit_mask_as_black(after_canvas, b.letter_after, ox - pad_x_px, oy - pad_y_px, dst_w, dst_h)

        return (
            cv2.cvtColor(before_canvas, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(after_canvas, cv2.COLOR_GRAY2BGR),
        )

    # 横組み（h）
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
    # AREA 縮小でアンチエイリアス付きの綺麗な白地黒文字にする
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


def _norm_ocr_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text)
    s = re.sub(r"\s+", "", s)
    return s


def _obj_matches_target_plates(obj: PathObj, target_set: set[str]) -> bool:
    """パスオブジェクトが指定シミュレーション対象版のインキを含むか判定する。"""
    has_process_target = bool(target_set & set(PROCESS_INKS))
    for paint in (obj.fill, obj.stroke):
        if paint is None:
            continue
        if paint.unresolved:
            if has_process_target:
                return True
            continue
        for ink_name, tint in paint.painted_inks().items():
            if tint <= 0.01:
                continue
            if ink_name in target_set or ink_name == "All":
                return True
    return False


class PrintSimCheck(CheckPlugin):
    id = "print_sim"
    name = "印刷結果シミュレーション判定"
    category = "print_sim"
    color = "#DC2626"
    description = (
        "2400 dpi の物理印刷シミュレーション（欠落・カスレ・インキ太り）を実行し、"
        "Before/After 比較で OCR 誤読・欠落（NG）および画線分断・白抜き穴潰れ（WARN）を検出します。"
    )
    implemented = True
    phase = 1
    param_specs = (
        ParamSpec("min_line_v_mm", "最小再現線幅（縦）", "mm", 0.05, 0.0, 5.0, 0.01),
        ParamSpec("min_line_h_mm", "最小再現線幅（横）", "mm", 0.05, 0.0, 5.0, 0.01),
        ParamSpec("min_knockout_v_mm", "最小再現抜き幅（縦）", "mm", 0.08, 0.0, 5.0, 0.01),
        ParamSpec("min_knockout_h_mm", "最小再現抜き幅（横）", "mm", 0.08, 0.0, 5.0, 0.01),
        ParamSpec("gain_v_mm", "印刷太り量（縦）", "mm", 0.015, 0.0, 2.0, 0.005),
        ParamSpec("gain_h_mm", "印刷太り量（横）", "mm", 0.015, 0.0, 2.0, 0.005),
        ParamSpec("bleed_strength", "滲みの強さ", "", 0.35, 0.0, 1.0, 0.05),
    )

    def run(self, doc: DocumentModel, ctx: CheckContext) -> list[Finding]:
        params = SimParams.from_dict(ctx.params)
        negative_regions: list[dict[str, Any]] = list(ctx.params.get("negative_regions") or [])
        enable_ocr: bool = bool(ctx.params.get("enable_ocr", True))
        raw_target_plates = ctx.params.get("target_plates")
        target_plate_set: set[str] | None = (
            None if raw_target_plates is None else {str(p) for p in raw_target_plates if p}
        )
        if target_plate_set is not None and len(target_plate_set) == 0:
            ctx.report_progress(100, 0, 0, "done")
            return []

        ctx.report_progress(3, 0, 0, "extract")

        ocr: OcrAdapter | None = None
        if enable_ocr:
            ocr = ctx.shared.get("ocr_adapter")
            if ocr is None:
                try:
                    ocr = get_default_ocr()
                except Exception:
                    ocr = None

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
                # 白抜き（ネガ）文字の穴はインキ側なので、ポジ文字の白抜き穴閉塞チェックのみ適用
                if not is_neg:
                    reasons_b, collapsed_holes, max_shrink_pct, focus_b = _check_hole_collapse(
                        letter_before, letter_after, px_per_mm, origin_mm
                    )
                else:
                    reasons_b, collapsed_holes, max_shrink_pct, focus_b = [], 0, 0.0, None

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
                        collapsed_holes=collapsed_holes,
                        lost_area_pct=lost_pct,
                    )
                )

            if not bundles:
                pct = min(98, 8 + int(round(((line_idx + 1) / total_lines) * 90)))
                ctx.report_progress(pct, line_idx + 1, total_lines, "simulate")
                continue

            # (c) Before vs After OCR 再読込比較 -> NG（最優先）
            ocr_ng_reason: str | None = None
            ocr_extra: dict[str, Any] = {}
            if ocr is not None:
                ctx.check_cancelled()
                ocr_pct = min(98, 8 + int(((line_idx + 0.8) / total_lines) * 90))
                ctx.report_progress(ocr_pct, line_idx, total_lines, "ocr")
                before_img, after_img = _assemble_line_ocr_images(line, bundles)
                text_before, conf_before = ocr.recognize_line(before_img)
                norm_before = _norm_ocr_text(text_before)

                # Before 自体が安定して読める行のみ比較対象とする（装飾・ノイズ誤検出防止）
                if norm_before and conf_before >= 0.60:
                    text_after, conf_after = ocr.recognize_line(after_img)
                    norm_after = _norm_ocr_text(text_after)
                    conf_drop = conf_before - conf_after

                    if not norm_after:
                        ocr_ng_reason = (
                            f"印刷後に判読不能（元:「{text_before}」信頼度 {conf_before:.0%} → 読取不可）"
                        )
                    elif norm_before != norm_after:
                        ocr_ng_reason = (
                            f"印刷後にOCR誤読・欠落（元:「{text_before}」→ 印刷後:「{text_after}」）"
                        )
                    elif conf_before >= 0.70 and (conf_after < 0.45 or conf_drop >= 0.25):
                        ocr_ng_reason = (
                            f"印刷後に判読性が急落（「{text_before}」信頼度 {conf_before:.0%} → {conf_after:.0%}）"
                        )

                    if ocr_ng_reason is not None:
                        ocr_extra = {
                            "sub_type": "ocr_degraded",
                            "ocr_before": text_before,
                            "ocr_after": text_after,
                            "conf_before": round(conf_before, 3),
                            "conf_after": round(conf_after, 3),
                        }

            # 同一行で OCR NG と物理 WARN が同時に出た場合は 1 件の NG に統合して重複を抑える
            warn_bundles = [b for b in bundles if b.reasons_a or b.reasons_b]

            if ocr_ng_reason is not None:
                phys_notes: list[str] = []
                for b in warn_bundles:
                    phys_notes.extend(b.reasons_a)
                    phys_notes.extend(b.reasons_b)
                # 重複文言を整理
                uniq_phys = list(dict.fromkeys(phys_notes))
                full_reason = ocr_ng_reason
                if uniq_phys:
                    full_reason += " ／ 物理要因: " + "・".join(uniq_phys[:3])

                # 物理異常が特定文字に絞られていればその範囲へ、そうでなければ行全体へフォーカス
                if len(warn_bundles) == 1:
                    target_bbox = warn_bundles[0].glyph.bbox
                    target_focus = warn_bundles[0].focus_point
                    rel_ids = list(warn_bundles[0].glyph.object_ids)
                else:
                    target_bbox = line.bbox
                    target_focus = warn_bundles[0].focus_point if warn_bundles else None
                    rel_ids = [oid for b in bundles for oid in b.glyph.object_ids]

                findings.append(
                    Finding(
                        check_id=self.id,
                        category="print_sim_ng",
                        severity="NG",
                        page=line.page,
                        bbox=target_bbox,
                        title="印刷不可の恐れ（OCR誤読・判読不能）",
                        reason=full_reason,
                        measured=ocr_extra.get("conf_after"),
                        threshold=ocr_extra.get("conf_before"),
                        unit="",
                        focus_point=target_focus,
                        related_object_ids=rel_ids,
                        extra={
                            **ocr_extra,
                            "physical_reasons": uniq_phys,
                            "negative": any(b.negative for b in bundles),
                        },
                    )
                )
            else:
                # OCR NG がなければ、個別の物理異常 (a) 分断・消滅 / (b) 白抜き穴閉塞 を WARN として出力
                for b in warn_bundles:
                    all_reasons = b.reasons_a + b.reasons_b
                    if b.reasons_a and b.reasons_b:
                        title = "品質注意（画線異常＋白抜き穴潰れ）"
                        sub_type = "breakup_and_hole"
                    elif b.reasons_a:
                        title = "品質注意（画線分断・消滅）"
                        sub_type = "breakup"
                    else:
                        title = "品質注意（白抜き穴の縮小・閉塞）"
                        sub_type = "hole_collapse"

                    findings.append(
                        Finding(
                            check_id=self.id,
                            category="print_sim_warn",
                            severity="WARN",
                            page=line.page,
                            bbox=b.glyph.bbox,
                            title=title,
                            reason="／".join(all_reasons),
                            measured=round(b.max_hole_shrink_pct if b.reasons_b else b.lost_area_pct, 1),
                            threshold=60.0 if b.reasons_b else 12.0,
                            unit="%",
                            focus_point=b.focus_point,
                            related_object_ids=list(b.glyph.object_ids),
                            extra={
                                "sub_type": sub_type,
                                "reasons_a": b.reasons_a,
                                "reasons_b": b.reasons_b,
                                "collapsed_holes": b.collapsed_holes,
                                "max_hole_shrink_pct": round(b.max_hole_shrink_pct, 1),
                                "lost_area_pct": round(b.lost_area_pct, 1),
                                "negative": b.negative,
                            },
                        )
                    )

            pct_done = min(98, 8 + int(round(((line_idx + 1) / total_lines) * 90)))
            ctx.report_progress(pct_done, line_idx + 1, total_lines, "simulate")

        ctx.report_progress(100, total_lines, total_lines, "done")
        return findings
