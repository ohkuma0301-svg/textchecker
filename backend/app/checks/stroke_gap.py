"""チェック③: 文字内の最小線幅・白場（隙間）判定（mm）。

- 文字候補（記号・横棒も含む）ごとに 2400dpi 相当（1画素 ≒ 0.010583mm）でラスター化
- インク部の距離変換＋骨格（メディアルアクシス）から最細線幅（mm）と最細点座標を算出
- 文字内部（凸包内の白場、画と画に挟まれた隙間および閉じた穴）の距離変換＋骨格から最狭白場（mm）と座標を算出
- NG / 要注意の 2 段階閾値（画面から mm 単位で変更可能）
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ..model import DocumentModel, Finding, PathObj
from ..text_layout import GlyphCandidate, TextLine, extract_text_lines
from .base import CheckContext, CheckPlugin, ParamSpec

DPI = 3600.0
PX_PER_MM = DPI / 25.4  # 約 141.73 px/mm
MM_PER_PX = 25.4 / DPI  # 約 0.007056 mm/px
# 1文字あたりの最大ラスター辺長（巨大な見出し文字でメモリ爆発を防ぐ）
MAX_RASTER_DIM = 1600
_SUBPIXEL_SHIFT = 4
_SUBPIXEL_MUL = 1 << _SUBPIXEL_SHIFT


@dataclass
class StrokeGapMetrics:
    min_stroke_mm: float | None
    stroke_point_mm: tuple[float, float] | None
    min_gap_mm: float | None
    gap_point_mm: tuple[float, float] | None


def _skeletonize(binary_01: np.ndarray) -> np.ndarray:
    """モルフォロジー細線化（Zhang-Suen 相当の軽量版）。入力は uint8 (0 or 1)。"""
    img = (binary_01 > 0).astype(np.uint8) * 255
    skel = np.zeros_like(img)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(img, kernel)
        opened = cv2.dilate(eroded, kernel)
        temp = cv2.subtract(img, opened)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return (skel > 0).astype(np.uint8)


def _local_ridge_mask(dist: np.ndarray, binary_01: np.ndarray, max_slope: float = 0.55) -> np.ndarray:
    """距離変換の尾根（メディアルアクシス）から角・線端のヒゲを除去した真の中心線を抽出する。

    - 90° コーナーや線端・鋭角 V 字交点のヒゲ上では、内側へ 1px 進むと距離が急増する。
    - 真のストローク中心線・白場中心線では距離がほぼ一定（3x3 最大値との差 < max_slope）。
    """
    if dist.size == 0:
        return np.zeros_like(binary_01, dtype=bool)
    d = dist
    # 3x3 近傍の最大値との差で「角・線端の急勾配ヒゲ」を除去
    dil = cv2.dilate(d, np.ones((3, 3), dtype=np.uint8))
    not_spur = (dil - d) < max_slope

    p = np.pad(d, 1, mode="constant", constant_values=0.0)
    c = p[1:-1, 1:-1]
    max_h = (c >= p[1:-1, :-2]) & (c >= p[1:-1, 2:]) & ((c > p[1:-1, :-2]) | (c > p[1:-1, 2:]))
    max_v = (c >= p[:-2, 1:-1]) & (c >= p[2:, 1:-1]) & ((c > p[:-2, 1:-1]) | (c > p[2:, 1:-1]))
    max_d1 = (c >= p[:-2, :-2]) & (c >= p[2:, 2:]) & ((c > p[:-2, :-2]) | (c > p[2:, 2:]))
    max_d2 = (c >= p[:-2, 2:]) & (c >= p[2:, :-2]) & ((c > p[:-2, 2:]) | (c > p[2:, :-2]))
    ridge = (binary_01 > 0) & not_spur & (max_h | max_v | max_d1 | max_d2)
    return ridge


def _prune_ridge_tips(ridge: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """線端・角のテーパーによる極小誤検出を抑えるため、境界に近すぎる孤立先端を除外する。"""
    ys, xs = np.nonzero(ridge)
    if len(ys) == 0:
        return ridge
    # 8近傍の尾根画素数を数える
    r_u8 = ridge.astype(np.uint8)
    neigh = cv2.filter2D(r_u8, cv2.CV_16S, np.ones((3, 3), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT) - r_u8
    # 端点（近傍 <= 1）を2回だけ削る（角の尖り先端を落とす。短いセグメント全滅を防ぐため元点数が少ない場合は残す）
    pruned = ridge.copy()
    for _ in range(2):
        cand = pruned & (neigh >= 2)
        if np.count_nonzero(cand) >= max(3, int(len(ys) * 0.25)):
            pruned = cand
            r_u8 = pruned.astype(np.uint8)
            neigh = cv2.filter2D(r_u8, cv2.CV_16S, np.ones((3, 3), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT) - r_u8
        else:
            break
    return pruned


def measure_glyph_stroke_and_gap(
    objs: list[PathObj],
    glyph_bbox: tuple[float, float, float, float],
) -> StrokeGapMetrics:
    """1文字候補を構成する PathObj 群を 2400dpi 相当でラスター化し、最小線幅と最小白場を計測する。"""
    x0, y0, x1, y1 = glyph_bbox
    w_mm = x1 - x0
    h_mm = y1 - y0
    if w_mm <= 0 or h_mm <= 0:
        return StrokeGapMetrics(None, None, None, None)

    scale = PX_PER_MM
    max_dim_mm = max(w_mm, h_mm)
    if max_dim_mm * scale > MAX_RASTER_DIM:
        scale = MAX_RASTER_DIM / max_dim_mm
    mm_per_px = 1.0 / scale

    pad_px = 6
    w_px = int(math.ceil(w_mm * scale)) + pad_px * 2
    h_px = int(math.ceil(h_mm * scale)) + pad_px * 2
    if w_px < 5 or h_px < 5:
        return StrokeGapMetrics(None, None, None, None)

    mask = np.zeros((h_px, w_px), dtype=np.uint8)
    for obj in objs:
        polys = []
        for ring in obj.rings:
            if len(ring) < 2:
                continue
            pts = np.empty((len(ring), 2), dtype=np.int32)
            pts[:, 0] = np.rint(((ring[:, 0] - x0) * scale + pad_px) * _SUBPIXEL_MUL).astype(np.int32)
            pts[:, 1] = np.rint(((ring[:, 1] - y0) * scale + pad_px) * _SUBPIXEL_MUL).astype(np.int32)
            polys.append(pts)
        if not polys:
            continue
        if obj.fill is not None:
            cv2.fillPoly(mask, polys, 255, shift=_SUBPIXEL_SHIFT)
        if obj.stroke is not None and obj.stroke_width_mm > 0:
            thick = max(1, int(round(obj.stroke_width_mm * scale)))
            cv2.polylines(mask, polys, isClosed=False, color=255, thickness=thick, shift=_SUBPIXEL_SHIFT)

    ink_px = int(cv2.countNonZero(mask))
    if ink_px < 4:
        return StrokeGapMetrics(None, None, None, None)

    # --- 1. 最小線幅（Stroke width） ---
    ink_01 = (mask > 0).astype(np.uint8)
    dist_ink = cv2.distanceTransform(ink_01, cv2.DIST_L2, 5)
    ridge_ink = _local_ridge_mask(dist_ink, ink_01)
    ridge_ink = _prune_ridge_tips(ridge_ink, dist_ink)

    min_stroke_mm: float | None = None
    stroke_pt: tuple[float, float] | None = None
    ry, rx = np.nonzero(ridge_ink)
    if len(ry) > 0:
        vals = dist_ink[ry, rx]
        # 距離変換の値は「境界の0画素中心までの距離」。
        # 実際の幅 w ピクセルの帯では、中心画素の dist = (w + 1)/2 (奇数) または w/2 (偶数) に近い。
        # 実測バイアス（+0.5px 程度）を補正: width_px ≒ max(1.0, 2.0 * d - 1.0)
        # ただしノイズ1点を避けるため下位 5% パーセンタイル相当（最低点はそのまま参照）を使う
        order = np.argsort(vals)
        pick = order[min(len(order) - 1, max(0, int(len(order) * 0.03)))]
        d_min = float(vals[pick])
        # fillPoly の境界包含分（約 +1px）を補正
        width_px = max(1.0, 2.0 * d_min - 1.5)
        min_stroke_mm = round(width_px * mm_per_px, 4)
        stroke_pt = (
            round(x0 + (float(rx[pick]) - pad_px) * mm_per_px, 4),
            round(y0 + (float(ry[pick]) - pad_px) * mm_per_px, 4),
        )

    # --- 2. 最小白場・隙間（Internal gap: 潰れては困る箇所のみ判定し、鋭角交点の根元を除外） ---
    min_gap_mm: float | None = None
    gap_pt: tuple[float, float] | None = None

    ink_pts = cv2.findNonZero(mask)
    if ink_pts is not None and len(ink_pts) >= 3:
        hull = cv2.convexHull(ink_pts)
        hull_mask = np.zeros_like(mask)
        cv2.fillConvexPoly(hull_mask, hull, 255)

        white_inside = ((hull_mask > 0) & (mask == 0)).astype(np.uint8)
        if cv2.countNonZero(white_inside) >= 4:
            dist_to_ink = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
            dist_to_outside = cv2.distanceTransform((hull_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)

            inv_ink = (mask == 0).astype(np.uint8)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv_ink, connectivity=4)
            bg_label = int(labels[0, 0])

            candidates: list[tuple[float, tuple[float, float]]] = []

            # (A) 完全に閉じた内部の穴（「口」「目」「田」「A」「鬱」の内部）:
            #     鋭角コーナー（三角形 A の頂点や四角の角）での誤検出を防ぐため、
            #     各穴の「最大内接円直径（穴の中で最も広い白場）」で潰れやすさを評価する。
            for lbl in range(1, num_labels):
                if lbl == bg_label:
                    continue
                area_px = int(stats[lbl, cv2.CC_STAT_AREA])
                # 曲線離散化による極小ピンホールノイズ（面積 < 6px）は無視
                if area_px < 6:
                    continue
                hole_mask = labels == lbl
                ys, xs = np.nonzero(hole_mask)
                vals = dist_to_ink[ys, xs]
                max_idx = int(np.argmax(vals))
                d_max = float(vals[max_idx])
                gap_px = max(1.0, 2.0 * d_max + 0.5)
                gap_mm = round(gap_px * mm_per_px, 4)
                pt = (
                    round(x0 + (float(xs[max_idx]) - pad_px) * mm_per_px, 4),
                    round(y0 + (float(ys[max_idx]) - pad_px) * mm_per_px, 4),
                )
                candidates.append((gap_mm, pt))

            # (B) 開いた平行画の隙間（「三」「川」「E」「F」等の画と画の間）:
            #     鋭角に交わる V 字の根元は勾配が大きく、平行スリットは勾配がほぼ 0（平坦）。
            #     さらに「狭い状態が一定の長さ以上連続しているスリット」のみを採用し、
            #     画の交点・折れ目の角での誤検出を排除する。
            confined_open = (white_inside > 0) & (labels == bg_label) & (dist_to_outside > dist_to_ink * 1.25)
            if np.any(confined_open):
                ridge_open = _local_ridge_mask(dist_to_ink, confined_open.astype(np.uint8), max_slope=0.14)
                # 連結成分ごとに長さ（画素数）を調べ、短い角の残骸を除外
                min_slit_len_px = max(14, int(round(min(w_mm, h_mm) * scale * 0.14)))
                n_slit, slit_lbls = cv2.connectedComponents(ridge_open.astype(np.uint8), connectivity=8)
                for sl in range(1, n_slit):
                    sy, sx = np.nonzero(slit_lbls == sl)
                    if len(sy) < min_slit_len_px:
                        continue
                    svals = dist_to_ink[sy, sx]
                    # 両端の角寄りを避け、スリットの中央値で隙間幅を評価
                    order = np.argsort(svals)
                    mid = order[len(order) // 2]
                    d_mid = float(svals[mid])
                    gap_px = max(1.0, 2.0 * d_mid + 0.5)
                    gap_mm = round(gap_px * mm_per_px, 4)
                    pt = (
                        round(x0 + (float(sx[mid]) - pad_px) * mm_per_px, 4),
                        round(y0 + (float(sy[mid]) - pad_px) * mm_per_px, 4),
                    )
                    candidates.append((gap_mm, pt))

            if candidates:
                min_gap_mm, gap_pt = min(candidates, key=lambda c: c[0])

    return StrokeGapMetrics(min_stroke_mm, stroke_pt, min_gap_mm, gap_pt)


class StrokeGapCheck(CheckPlugin):
    id = "stroke_gap"
    name = "線幅・白抜き部分の計測判定"
    category = "stroke_gap"
    color = "#fb8c00"
    description = "文字内の最小線幅と白抜き部分（潰れては困る穴・平行画の隙間）を mm 単位で計測・判定"
    implemented = True
    phase = 3
    param_specs = (
        ParamSpec("stroke_ng_mm", "線幅 NG（未満）", "mm", default=0.08, min_value=0.01, max_value=2.0, step=0.01),
        ParamSpec("stroke_warn_mm", "線幅 要注意（未満）", "mm", default=0.12, min_value=0.01, max_value=2.0, step=0.01),
        ParamSpec("gap_ng_mm", "白抜き部分 NG（未満）", "mm", default=0.10, min_value=0.01, max_value=2.0, step=0.01),
        ParamSpec("gap_warn_mm", "白抜き部分 要注意（未満）", "mm", default=0.15, min_value=0.01, max_value=2.0, step=0.01),
    )

    def run(self, doc: DocumentModel, ctx: CheckContext) -> list[Finding]:
        stroke_ng = float(ctx.params.get("stroke_ng_mm", 0.08))
        stroke_warn = max(stroke_ng, float(ctx.params.get("stroke_warn_mm", 0.12)))
        gap_ng = float(ctx.params.get("gap_ng_mm", 0.10))
        gap_warn = max(gap_ng, float(ctx.params.get("gap_warn_mm", 0.15)))

        ctx.check_cancelled()
        lines: list[TextLine] = ctx.shared.get("text_lines")
        if lines is None:
            lines = extract_text_lines(doc)
            ctx.shared["text_lines"] = lines

        # object_id -> PathObj の高速参照マップ
        obj_maps = [{o.id: o for o in p.objects} for p in doc.pages]

        findings: list[Finding] = []
        for line in lines:
            ctx.check_cancelled()
            omap = obj_maps[line.page]
            for g in line.glyphs:
                ctx.check_cancelled()
                objs = [omap[oid] for oid in g.object_ids if oid in omap]
                if not objs:
                    continue
                m = measure_glyph_stroke_and_gap(objs, g.bbox)

                # 線幅判定（記号・横棒にも適用）
                if m.min_stroke_mm is not None:
                    if m.min_stroke_mm < stroke_ng:
                        findings.append(
                            Finding(
                                check_id=self.id,
                                category=self.category,
                                severity="NG",
                                page=g.page,
                                bbox=g.bbox,
                                title=f"最小線幅不足（{m.min_stroke_mm:.3f}mm < {stroke_ng:.2f}mm）",
                                reason=f"文字内の最も細い箇所が線幅 NG 閾値 {stroke_ng:.2f}mm を下回っています（かすれ・飛びの恐れ）。",
                                measured=round(m.min_stroke_mm, 3),
                                threshold=stroke_ng,
                                unit="mm",
                                focus_point=m.stroke_point_mm,
                                related_object_ids=list(g.object_ids),
                                extra={"metric": "stroke_width", "line_id": line.id},
                            )
                        )
                    elif m.min_stroke_mm < stroke_warn:
                        findings.append(
                            Finding(
                                check_id=self.id,
                                category=self.category,
                                severity="WARN",
                                page=g.page,
                                bbox=g.bbox,
                                title=f"最小線幅要注意（{m.min_stroke_mm:.3f}mm < {stroke_warn:.2f}mm）",
                                reason=f"文字内の最も細い箇所が線幅要注意閾値 {stroke_warn:.2f}mm を下回っています。",
                                measured=round(m.min_stroke_mm, 3),
                                threshold=stroke_warn,
                                unit="mm",
                                focus_point=m.stroke_point_mm,
                                related_object_ids=list(g.object_ids),
                                extra={"metric": "stroke_width", "line_id": line.id},
                            )
                        )

                # 白抜き部分（隙間）判定
                if m.min_gap_mm is not None:
                    if m.min_gap_mm < gap_ng:
                        findings.append(
                            Finding(
                                check_id=self.id,
                                category=self.category,
                                severity="NG",
                                page=g.page,
                                bbox=g.bbox,
                                title=f"白抜き部分不足（{m.min_gap_mm:.3f}mm < {gap_ng:.2f}mm）",
                                reason=f"文字内の白抜き部分（穴・平行画の隙間）が NG 閾値 {gap_ng:.2f}mm を下回っています（潰れの恐れ）。",
                                measured=round(m.min_gap_mm, 3),
                                threshold=gap_ng,
                                unit="mm",
                                focus_point=m.gap_point_mm,
                                related_object_ids=list(g.object_ids),
                                extra={"metric": "white_gap", "line_id": line.id},
                            )
                        )
                    elif m.min_gap_mm < gap_warn:
                        findings.append(
                            Finding(
                                check_id=self.id,
                                category=self.category,
                                severity="WARN",
                                page=g.page,
                                bbox=g.bbox,
                                title=f"白抜き部分要注意（{m.min_gap_mm:.3f}mm < {gap_warn:.2f}mm）",
                                reason=f"文字内の白抜き部分（穴・平行画の隙間）が要注意閾値 {gap_warn:.2f}mm を下回っています。",
                                measured=round(m.min_gap_mm, 3),
                                threshold=gap_warn,
                                unit="mm",
                                focus_point=m.gap_point_mm,
                                related_object_ids=list(g.object_ids),
                                extra={"metric": "white_gap", "line_id": line.id},
                            )
                        )
        return findings
