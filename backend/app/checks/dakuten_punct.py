"""新チェック: 半濁点・句読点・濁点の異常検出。

検出対象:
1. 半濁点「゜」・句点「。」などの丸の中が潰れていないか（中抜け消失・極小白抜き）
2. 濁点「゛」の点が片方なくなっていないか（1点欠けの疑い）
3. 濁点・半濁点・句読点が変な位置に移動していないか（行からの飛び出し・不自然な浮き/ズレ）
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..model import DocumentModel, Finding, PathObj
from ..text_layout import GlyphCandidate, TextLine, extract_text_lines
from .base import CheckContext, CheckPlugin, ParamSpec

DPI = 3600.0
PX_PER_MM = DPI / 25.4
_SHIFT = 4
_MUL = 1 << _SHIFT


def _rasterize_glyph(objs: list[PathObj], bbox: tuple[float, float, float, float], pad_px: int = 6):
    x0, y0, x1, y1 = bbox
    w_mm = max(x1 - x0, 0.05)
    h_mm = max(y1 - y0, 0.05)
    scale = PX_PER_MM
    if max(w_mm, h_mm) * scale > 1200:
        scale = 1200.0 / max(w_mm, h_mm)
    mm_per_px = 1.0 / scale
    w_px = int(math.ceil(w_mm * scale)) + pad_px * 2
    h_px = int(math.ceil(h_mm * scale)) + pad_px * 2
    mask = np.zeros((h_px, w_px), dtype=np.uint8)
    for obj in objs:
        polys = []
        for ring in obj.rings:
            if len(ring) < 2:
                continue
            pts = np.empty((len(ring), 2), dtype=np.int32)
            pts[:, 0] = np.rint(((ring[:, 0] - x0) * scale + pad_px) * _MUL).astype(np.int32)
            pts[:, 1] = np.rint(((ring[:, 1] - y0) * scale + pad_px) * _MUL).astype(np.int32)
            polys.append(pts)
        if not polys:
            continue
        if obj.fill is not None:
            cv2.fillPoly(mask, polys, 255, shift=_SHIFT)
        if obj.stroke is not None and obj.stroke_width_mm > 0:
            thick = max(1, int(round(obj.stroke_width_mm * scale)))
            cv2.polylines(mask, polys, isClosed=False, color=255, thickness=thick, shift=_SHIFT)
    return mask, scale, mm_per_px, pad_px


def _inspect_circular_component(comp_mask: np.ndarray, mm_per_px: float) -> tuple[bool, bool, float | None]:
    """連結成分が丸形状（゜ / 。）か判定し、(is_circle, is_solid_filled, hole_diam_mm) を返す。"""
    contours, hierarchy = cv2.findContours(comp_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return False, False, None

    # 最大外周輪郭を取得
    outer_idx = max(range(len(contours)), key=lambda i: cv2.contourArea(contours[i]))
    outer_cnt = contours[outer_idx]
    outer_area = cv2.contourArea(outer_cnt)
    perim = cv2.arcLength(outer_cnt, True)
    if perim <= 0 or outer_area < 12:
        return False, False, None

    circularity = (4.0 * math.pi * outer_area) / (perim * perim)
    x, y, w, h = cv2.boundingRect(outer_cnt)
    aspect = w / max(h, 1)
    is_circle = (circularity >= 0.72) and (0.72 <= aspect <= 1.38)
    if not is_circle:
        return False, False, None

    # 内部の穴（親が outer_idx の子輪郭）を探す
    h_arr = hierarchy[0]
    has_hole = any(int(h_arr[i][3]) == outer_idx and cv2.contourArea(contours[i]) >= 4 for i in range(len(contours)))
    if not has_hole:
        return True, True, 0.0

    # 穴の最大内接円直径を距離変換で計測
    inv = (comp_mask == 0).astype(np.uint8)
    num_lbl, lbls = cv2.connectedComponents(inv, connectivity=4)
    bg = int(lbls[0, 0])
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 5)
    max_d = 0.0
    for lbl in range(1, num_lbl):
        if lbl == bg:
            continue
        vals = dist[lbls == lbl]
        if vals.size >= 4:
            max_d = max(max_d, float(np.max(vals)))
    if max_d <= 0:
        return True, True, 0.0
    hole_diam_mm = round(max(1.0, 2.0 * max_d + 0.5) * mm_per_px, 4)
    return True, False, hole_diam_mm


class DakutenPunctCheck(CheckPlugin):
    id = "dakuten_punct"
    name = "半濁点・句読点・濁点の異常検出"
    category = "dakuten_punct"
    color = "#e91e63"
    description = "半濁点・句読点の丸の中潰れ、濁点の点欠け、不自然な位置ズレの疑いを自動検出"
    implemented = True
    phase = 3
    param_specs = (
        ParamSpec("maru_hole_ng_mm", "丸の白抜き最小径 NG（未満）", "mm", default=0.10, min_value=0.02, max_value=2.0, step=0.01),
        ParamSpec("maru_hole_warn_mm", "丸の白抜き最小径 要注意（未満）", "mm", default=0.15, min_value=0.02, max_value=2.0, step=0.01),
    )

    def run(self, doc: DocumentModel, ctx: CheckContext) -> list[Finding]:
        hole_ng = float(ctx.params.get("maru_hole_ng_mm", 0.10))
        hole_warn = max(hole_ng, float(ctx.params.get("maru_hole_warn_mm", 0.15)))

        ctx.check_cancelled()
        lines: list[TextLine] = ctx.shared.get("text_lines")
        if lines is None:
            lines = extract_text_lines(doc)
            ctx.shared["text_lines"] = lines

        obj_maps = [{o.id: o for o in p.objects} for p in doc.pages]
        findings: list[Finding] = []

        for line in lines:
            ctx.check_cancelled()
            if not line.glyphs:
                continue
            omap = obj_maps[line.page]
            hs = sorted(g.height for g in line.glyphs)
            p75_h = float(hs[min(len(hs) - 1, int(len(hs) * 0.75))])
            if p75_h <= 0.1:
                continue

            # 行の本体文字の上下範囲（位置ズレ判定の基準）
            body_gs = [g for g in line.glyphs if g.height >= p75_h * 0.55]
            if body_gs:
                line_top = min(g.bbox[1] for g in body_gs)
                line_bot = max(g.bbox[3] for g in body_gs)
            else:
                line_top = line.bbox[1]
                line_bot = line.bbox[3]
            line_span = max(line_bot - line_top, p75_h)

            for g_idx, g in enumerate(line.glyphs):
                ctx.check_cancelled()
                objs = [omap[oid] for oid in g.object_ids if oid in omap]
                if not objs:
                    continue

                is_small_mark = g.height < p75_h * 0.52 and g.width < p75_h * 0.58 and not g.is_bar

                # --- 1) 単独の小記号（句点「。」・独立半濁点「゜」・独立濁点・位置ズレ） ---
                if is_small_mark:
                    mask, _, mm_per_px, pad_px = _rasterize_glyph(objs, g.bbox)
                    is_circle, is_solid, hole_mm = _inspect_circular_component(mask, mm_per_px)
                    if is_circle:
                        # 句点「。」または独立した半濁点「゜」の丸潰れチェック
                        # ※中黒「・」やピリオド「.」は元々中実のため、
                        #   「・」は行中央 (0.35..0.65)、「.」は極小 (< 0.22 * p75_h) として区別する
                        rel_y = (g.cy - line_top) / line_span
                        is_period_or_middot = (
                            (g.height < p75_h * 0.24 and g.width < p75_h * 0.24)
                            or (0.35 <= rel_y <= 0.65 and g.height < p75_h * 0.30)
                        )
                        if is_solid and not is_period_or_middot:
                            findings.append(
                                Finding(
                                    check_id=self.id,
                                    category=self.category,
                                    severity="NG",
                                    page=g.page,
                                    bbox=g.bbox,
                                    title="句点・半濁点の丸の中が潰れている疑い",
                                    reason="丸形状の記号（。／゜）の内部に白抜き部分が検出されませんでした。中が塗りつぶされていないか確認してください。",
                                    measured=0.0,
                                    threshold=hole_ng,
                                    unit="mm",
                                    focus_point=(round(g.cx, 4), round(g.cy, 4)),
                                    related_object_ids=list(g.object_ids),
                                    extra={"kind": "maru_filled"},
                                )
                            )
                        elif not is_solid and hole_mm is not None:
                            if hole_mm < hole_ng:
                                findings.append(
                                    Finding(
                                        check_id=self.id,
                                        category=self.category,
                                        severity="NG",
                                        page=g.page,
                                        bbox=g.bbox,
                                        title=f"句点・半濁点の丸の白抜き部分不足（{hole_mm:.3f}mm < {hole_ng:.2f}mm）",
                                        reason=f"丸の中の白抜き部分が NG 閾値 {hole_ng:.2f}mm を下回っています（潰れの恐れ）。",
                                        measured=round(hole_mm, 3),
                                        threshold=hole_ng,
                                        unit="mm",
                                        focus_point=(round(g.cx, 4), round(g.cy, 4)),
                                        related_object_ids=list(g.object_ids),
                                        extra={"kind": "maru_narrow"},
                                    )
                                )
                            elif hole_mm < hole_warn:
                                findings.append(
                                    Finding(
                                        check_id=self.id,
                                        category=self.category,
                                        severity="WARN",
                                        page=g.page,
                                        bbox=g.bbox,
                                        title=f"句点・半濁点の丸の白抜き部分要注意（{hole_mm:.3f}mm < {hole_warn:.2f}mm）",
                                        reason=f"丸の中の白抜き部分が要注意閾値 {hole_warn:.2f}mm を下回っています。",
                                        measured=round(hole_mm, 3),
                                        threshold=hole_warn,
                                        unit="mm",
                                        focus_point=(round(g.cx, 4), round(g.cy, 4)),
                                        related_object_ids=list(g.object_ids),
                                        extra={"kind": "maru_narrow"},
                                    )
                                )

                    # --- 位置ズレチェック（行の上下から異常に飛び出している小パーツ） ---
                    if line.direction == "h":
                        above_out = g.bbox[1] < line_top - p75_h * 0.25
                        below_out = g.bbox[3] > line_bot + p75_h * 0.25
                        if above_out or below_out:
                            findings.append(
                                Finding(
                                    check_id=self.id,
                                    category=self.category,
                                    severity="WARN",
                                    page=g.page,
                                    bbox=g.bbox,
                                    title="濁点・半濁点・句読点の位置ズレの疑い",
                                    reason="行の上下範囲から大きく外れた位置に小記号・点があります。移動や配置ズレがないか確認してください。",
                                    measured=None,
                                    threshold=None,
                                    unit=None,
                                    focus_point=(round(g.cx, 4), round(g.cy, 4)),
                                    related_object_ids=list(g.object_ids),
                                    extra={"kind": "position_shift"},
                                )
                            )
                        else:
                            # 濁点の片方の点が欠けて 1 点だけ上部に独立しているケース
                            rel_y = (g.cy - line_top) / line_span
                            if rel_y < 0.38 and not is_circle:
                                # 左右すぐ隣にペアとなる小点があるか確認
                                has_pair = False
                                for nb_idx in (g_idx - 1, g_idx + 1):
                                    if 0 <= nb_idx < len(line.glyphs):
                                        nb = line.glyphs[nb_idx]
                                        if nb.height < p75_h * 0.45 and abs(nb.cx - g.cx) < p75_h * 0.45:
                                            has_pair = True
                                if not has_pair:
                                    # 単独の小さな上付き点（クォート等を除き、1点欠け濁点の疑いとして注意喚起）
                                    if g.height < p75_h * 0.35 and g.width < p75_h * 0.35:
                                        findings.append(
                                            Finding(
                                                check_id=self.id,
                                                category=self.category,
                                                severity="REVIEW",
                                                page=g.page,
                                                bbox=g.bbox,
                                                title="濁点の点欠け・孤立点の疑い（要確認）",
                                                reason="行の上部に単独の小点があります。濁点の片方の点が欠けていないか、不要なゴミ点でないか確認してください。",
                                                measured=None,
                                                threshold=None,
                                                unit=None,
                                                focus_point=(round(g.cx, 4), round(g.cy, 4)),
                                                related_object_ids=list(g.object_ids),
                                                extra={"kind": "dakuten_missing_dot"},
                                            )
                                        )
                    continue

                # --- 2) 本体文字内部の半濁点「゜」丸潰れ・濁点パーツの検証 ---
                if g.height < p75_h * 0.55 or g.width < p75_h * 0.55:
                    continue
                mask, scale, mm_per_px, pad_px = _rasterize_glyph(objs, g.bbox)
                n_cc, cc_labels, cc_stats, cc_centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
                if n_cc <= 2:
                    continue

                gw_px = g.width * scale
                gh_px = g.height * scale
                ur_dots: list[tuple[int, float, float, float, float]] = []

                for cid in range(1, n_cc):
                    cx_px, cy_px = float(cc_centroids[cid][0]) - pad_px, float(cc_centroids[cid][1]) - pad_px
                    cw_px = float(cc_stats[cid, cv2.CC_STAT_WIDTH])
                    ch_px = float(cc_stats[cid, cv2.CC_STAT_HEIGHT])
                    # 右上領域にある小パーツ（半濁点゜・濁点゛相当）
                    if cx_px > gw_px * 0.58 and cy_px < gh_px * 0.42:
                        if 0.12 * gh_px <= max(cw_px, ch_px) <= 0.44 * gh_px:
                            comp_mask = ((cc_labels == cid).astype(np.uint8)) * 255
                            is_circle, is_solid, hole_mm = _inspect_circular_component(comp_mask, mm_per_px)
                            pt = (
                                round(g.bbox[0] + cx_px * mm_per_px, 4),
                                round(g.bbox[1] + cy_px * mm_per_px, 4),
                            )
                            if is_circle:
                                if is_solid:
                                    findings.append(
                                        Finding(
                                            check_id=self.id,
                                            category=self.category,
                                            severity="NG",
                                            page=g.page,
                                            bbox=g.bbox,
                                            title="半濁点（゜）の丸の中が潰れている疑い",
                                            reason="文字右上の半濁点（゜）に白抜き部分が検出されませんでした。丸の中が潰れていないか確認してください。",
                                            measured=0.0,
                                            threshold=hole_ng,
                                            unit="mm",
                                            focus_point=pt,
                                            related_object_ids=list(g.object_ids),
                                            extra={"kind": "handakuten_filled"},
                                        )
                                    )
                                elif hole_mm is not None and hole_mm < hole_ng:
                                    findings.append(
                                        Finding(
                                            check_id=self.id,
                                            category=self.category,
                                            severity="NG",
                                            page=g.page,
                                            bbox=g.bbox,
                                            title=f"半濁点（゜）の丸の白抜き部分不足（{hole_mm:.3f}mm < {hole_ng:.2f}mm）",
                                            reason=f"半濁点（゜）の丸の中の白抜き部分が NG 閾値 {hole_ng:.2f}mm を下回っています。",
                                            measured=round(hole_mm, 3),
                                            threshold=hole_ng,
                                            unit="mm",
                                            focus_point=pt,
                                            related_object_ids=list(g.object_ids),
                                            extra={"kind": "handakuten_narrow"},
                                        )
                                    )
                                elif hole_mm is not None and hole_mm < hole_warn:
                                    findings.append(
                                        Finding(
                                            check_id=self.id,
                                            category=self.category,
                                            severity="WARN",
                                            page=g.page,
                                            bbox=g.bbox,
                                            title=f"半濁点（゜）の丸の白抜き部分要注意（{hole_mm:.3f}mm < {hole_warn:.2f}mm）",
                                            reason=f"半濁点（゜）の丸の中の白抜き部分が要注意閾値 {hole_warn:.2f}mm を下回っています。",
                                            measured=round(hole_mm, 3),
                                            threshold=hole_warn,
                                            unit="mm",
                                            focus_point=pt,
                                            related_object_ids=list(g.object_ids),
                                            extra={"kind": "handakuten_narrow"},
                                        )
                                    )
                            else:
                                # 丸ではない右上孤立小点（濁点パーツ候補）
                                if max(cw_px, ch_px) <= 0.34 * gh_px:
                                    ur_dots.append((cid, cx_px, cy_px, cw_px, ch_px))

                # 文字右上の極端な隅（cx > 0.72*w, cy < 0.28*h）に孤立小点が1個だけある場合
                corner_dots = [d for d in ur_dots if d[1] > gw_px * 0.72 and d[2] < gh_px * 0.28]
                if len(corner_dots) == 1 and len(ur_dots) == 1:
                    _, cx_px, cy_px, _, _ = corner_dots[0]
                    pt = (
                        round(g.bbox[0] + cx_px * mm_per_px, 4),
                        round(g.bbox[1] + cy_px * mm_per_px, 4),
                    )
                    findings.append(
                        Finding(
                            check_id=self.id,
                            category=self.category,
                            severity="REVIEW",
                            page=g.page,
                            bbox=g.bbox,
                            title="濁点の点欠けの疑い（右上孤立点が1個のみ）",
                            reason="文字右上に小さな点が1個だけ検出されました。濁点の片方の点が欠けていないか確認してください。",
                            measured=None,
                            threshold=None,
                            unit=None,
                            focus_point=pt,
                            related_object_ids=list(g.object_ids),
                            extra={"kind": "dakuten_missing_dot"},
                        )
                    )

        return findings
