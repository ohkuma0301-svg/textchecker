"""印刷シミュレーション物理判定メトリクス・文字領域抽出・白抜き候補自動検出モジュール。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import cv2
import numpy as np

from ..model import PROCESS_INKS, BBox, Finding, PathObj
from ..sim import SimResult
from ..sim.tile_renderer import WORLD_TILE_MM, PlateTileSlice
from ..text_layout import GlyphCandidate

_MAX_GLYPH_MM = 20.0
_MIN_GLYPH_MM = 0.22


@dataclass
class _GlyphSimBundle:
    glyph: GlyphCandidate
    negative: bool
    eff_dpi: float
    origin_mm: tuple[float, float]
    letter_before: np.ndarray  # uint8 0/1 (1=文字形状)
    letter_after: np.ndarray   # uint8 0/1 (1=シミュレート後の文字形状)
    sim: SimResult | None = None
    plate_name: str | None = None
    reasons_a: list[str] = field(default_factory=list)
    reasons_b: list[str] = field(default_factory=list)
    focus_point: tuple[float, float] | None = None
    max_hole_shrink_pct: float = 0.0
    total_hole_shrink_pct: float = 0.0
    collapsed_holes: int = 0
    lost_area_pct: float = 0.0
    bridged_strokes: int = 0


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


def _page_neg_boxes(page_idx: int, negative_regions: list[dict[str, Any]]) -> list[tuple[float, float, float, float]]:
    out: list[tuple[float, float, float, float]] = []
    for reg in negative_regions:
        try:
            if int(reg.get("page", 0)) != page_idx:
                continue
            bx0, by0, bx1, by1 = reg["bbox"]
            out.append(
                (
                    min(float(bx0), float(bx1)),
                    min(float(by0), float(by1)),
                    max(float(bx0), float(bx1)),
                    max(float(by0), float(by1)),
                )
            )
        except Exception:
            continue
    return out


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


def _build_before_breakup_meta(before_fg: np.ndarray, px_per_mm: float) -> dict[str, Any]:
    """文字の連結成分構造（before_fg のみ依存・不変）を事前計算して breakup/bridging で共有する。"""
    min_comp_px = max(4, int(round((0.04 * px_per_mm) ** 2)))
    n_b, lbl_b, stats_b, cent_b = cv2.connectedComponentsWithStats(
        before_fg, connectivity=8, ltype=cv2.CV_16U
    )
    valid_b = [i for i in range(1, n_b) if int(stats_b[i, cv2.CC_STAT_AREA]) >= min_comp_px]
    return {
        "shape": before_fg.shape,
        "n_b": n_b,
        "lbl_b": lbl_b,
        "stats_b": stats_b,
        "cent_b": cent_b,
        "valid_b": valid_b,
        "min_comp_px": min_comp_px,
    }


_K3_RING: np.ndarray = np.ones((3, 3), dtype=np.uint8)


def _check_breakup_or_disappearance(
    before_fg: np.ndarray,
    after_fg: np.ndarray,
    px_per_mm: float,
    origin_mm: tuple[float, float],
    negative: bool,
    *,
    breakup_meta: dict[str, Any] | None = None,
) -> tuple[list[str], float, tuple[float, float] | None]:
    """(a) 連結成分の分断・消滅を検出する。ハライ先端の軽微な短縮は無視する。"""
    reasons: list[str] = []
    focus: tuple[float, float] | None = None

    area_before = cv2.countNonZero(before_fg)
    if area_before == 0:
        return reasons, 0.0, None
    area_after = cv2.countNonZero(after_fg)
    lost_pct = max(0.0, (1.0 - area_after / area_before) * 100.0)

    min_comp_px = max(4, int(round((0.04 * px_per_mm) ** 2)))
    sig_comp_px = max(12, int(round((0.08 * px_per_mm) ** 2)))

    # 100% 厳密な位相的リング連結早期終了:
    # 消失画素の各 8 連結成分 L_k について、その 8 近傍リング R_k = dilate(L_k, 3x3) & after_fg が
    # 単一 8 連結成分 (n_r == 2) なら、before_fg の分断・孤立島消滅は数学的に絶対不可能。
    if area_after * 25 >= area_before * 2:  # >= 8% 残存
        lost_mask = cv2.subtract(before_fg, after_fg)
        lost_px = cv2.countNonZero(lost_mask)
        if lost_px == 0:
            return reasons, lost_pct, None
        if lost_px < int(0.88 * sig_comp_px):
            bx_l, by_l, bw_l, bh_l = cv2.boundingRect(lost_mask)
            if bw_l > 0 and bh_l > 0:
                n_l, lbl_l, stats_l, _ = cv2.connectedComponentsWithStats(
                    lost_mask[by_l : by_l + bh_l, bx_l : bx_l + bw_l],
                    connectivity=8,
                    ltype=cv2.CV_16U,
                )
                if 1 <= (n_l - 1) <= 16:
                    h_fg, w_fg = after_fg.shape
                    all_safe = True
                    for li in range(1, n_l):
                        lx = int(stats_l[li, cv2.CC_STAT_LEFT])
                        ly = int(stats_l[li, cv2.CC_STAT_TOP])
                        lw = int(stats_l[li, cv2.CC_STAT_WIDTH])
                        lh = int(stats_l[li, cv2.CC_STAT_HEIGHT])
                        gx0 = max(0, bx_l + lx - 1)
                        gy0 = max(0, by_l + ly - 1)
                        gx1 = min(w_fg, bx_l + lx + lw + 1)
                        gy1 = min(h_fg, by_l + ly + lh + 1)
                        lk_patch = np.zeros((gy1 - gy0, gx1 - gx0), dtype=np.uint8)
                        ox0 = bx_l + lx - gx0
                        oy0 = by_l + ly - gy0
                        lk_patch[oy0 : oy0 + lh, ox0 : ox0 + lw] = (
                            lbl_l[ly : ly + lh, lx : lx + lw] == li
                        ).astype(np.uint8)
                        ring = cv2.bitwise_and(
                            cv2.dilate(lk_patch, _K3_RING),
                            after_fg[gy0:gy1, gx0:gx1],
                        )
                        n_r, _ = cv2.connectedComponents(ring, connectivity=8, ltype=cv2.CV_16U)
                        if n_r != 2:
                            all_safe = False
                            break
                    if all_safe:
                        return reasons, lost_pct, None

    if breakup_meta is not None and breakup_meta.get("shape") == before_fg.shape and breakup_meta.get("min_comp_px") == min_comp_px:
        n_b = breakup_meta["n_b"]
        lbl_b = breakup_meta["lbl_b"]
        stats_b = breakup_meta["stats_b"]
        cent_b = breakup_meta["cent_b"]
        valid_b = breakup_meta["valid_b"]
    else:
        bx_f, by_f, bw_f, bh_f = cv2.boundingRect(cv2.bitwise_or(before_fg, after_fg))
        if bw_f > 0 and bh_f > 0:
            origin_mm = (origin_mm[0] + bx_f / px_per_mm, origin_mm[1] + by_f / px_per_mm)
            before_fg = before_fg[by_f : by_f + bh_f, bx_f : bx_f + bw_f]
            after_fg = after_fg[by_f : by_f + bh_f, bx_f : bx_f + bw_f]
        if breakup_meta is not None and breakup_meta.get("shape") == before_fg.shape and breakup_meta.get("min_comp_px") == min_comp_px:
            n_b = breakup_meta["n_b"]
            lbl_b = breakup_meta["lbl_b"]
            stats_b = breakup_meta["stats_b"]
            cent_b = breakup_meta["cent_b"]
            valid_b = breakup_meta["valid_b"]
        else:
            n_b, lbl_b, stats_b, cent_b = cv2.connectedComponentsWithStats(
                before_fg, connectivity=8, ltype=cv2.CV_16U
            )
            valid_b = [i for i in range(1, n_b) if int(stats_b[i, cv2.CC_STAT_AREA]) >= min_comp_px]
    n_a, lbl_a, stats_a, _ = cv2.connectedComponentsWithStats(
        after_fg, connectivity=8, ltype=cv2.CV_16U
    )
    valid_a = [i for i in range(1, n_a) if int(stats_a[i, cv2.CC_STAT_AREA]) >= min_comp_px]

    if area_after / area_before < 0.08 or not valid_a:
        kind = "白抜き文字の完全潰れ" if negative else "画線の消滅（カスレ）"
        reasons.append(f"{kind}（残存面積 {100.0 - lost_pct:.0f}%）")
        ys, xs = np.nonzero(before_fg)
        focus = (
            origin_mm[0] + float(xs.mean()) / px_per_mm,
            origin_mm[1] + float(ys.mean()) / px_per_mm,
        )
        return reasons, lost_pct, focus

    # 単一連結成分のまま保持（分断なし・残存面積十分）のケースは bincount / 配列抽出を完全スキップ
    if len(valid_b) == 1 and len(valid_a) == 1:
        surviving_px = cv2.countNonZero(cv2.bitwise_and(before_fg, after_fg))
        bi = valid_b[0]
        b_area = int(stats_b[bi, cv2.CC_STAT_AREA])
        if b_area >= sig_comp_px and (surviving_px / b_area) < 0.12:
            kind = "白抜きパーツ潰れ" if negative else "一部画線・点の欠落"
            reasons.append(f"{kind}（1箇所消滅）")
            focus = (
                origin_mm[0] + float(cent_b[bi][0]) / px_per_mm,
                origin_mm[1] + float(cent_b[bi][1]) / px_per_mm,
            )
        return reasons, lost_pct, focus

    split_count = 0
    vanished_parts = 0
    fg_idx = before_fg > 0
    lb_fg = lbl_b[fg_idx]
    la_fg = lbl_a[fg_idx]
    nz = la_fg > 0
    lb_nz = lb_fg[nz]
    la_nz = la_fg[nz]

    surviving_by_b = np.bincount(lb_nz, minlength=n_b) if lb_nz.size > 0 else np.zeros(n_b, dtype=np.int64)

    pair_counts: dict[int, list[tuple[int, int]]] = {}
    if lb_nz.size > 0:
        if n_b * n_a <= 65536:
            mat = np.bincount(lb_nz * n_a + la_nz, minlength=n_b * n_a).reshape(n_b, n_a)
            for bi in valid_b:
                row = mat[bi]
                albls = np.flatnonzero(row)
                if albls.size > 0:
                    pair_counts[bi] = [(int(al), int(row[al])) for al in albls]
        else:
            keys = lb_nz.astype(np.int64) * n_a + la_nz.astype(np.int64)
            ukeys, ucnts = np.unique(keys, return_counts=True)
            for uk, uc in zip(ukeys.tolist(), ucnts.tolist()):
                bi_k = uk // n_a
                al_k = uk % n_a
                pair_counts.setdefault(bi_k, []).append((al_k, uc))

    for bi in valid_b:
        b_area = int(stats_b[bi, cv2.CC_STAT_AREA])
        surviving_px = int(surviving_by_b[bi])
        matched_a_parts = 0
        min_ov = max(min_comp_px, int(b_area * 0.05))
        for albl, cnt in pair_counts.get(bi, ()):
            if int(stats_a[albl, cv2.CC_STAT_AREA]) >= min_comp_px and cnt >= min_ov:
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
                bx = int(stats_b[bi, cv2.CC_STAT_LEFT])
                by = int(stats_b[bi, cv2.CC_STAT_TOP])
                bw = int(stats_b[bi, cv2.CC_STAT_WIDTH])
                bh = int(stats_b[bi, cv2.CC_STAT_HEIGHT])
                sub_gap = (lbl_b[by : by + bh, bx : bx + bw] == bi) & (after_fg[by : by + bh, bx : bx + bw] == 0)
                gap_ys, gap_xs = np.nonzero(sub_gap)
                if len(gap_xs) > 0:
                    focus = (
                        origin_mm[0] + float(bx + gap_xs.mean()) / px_per_mm,
                        origin_mm[1] + float(by + gap_ys.mean()) / px_per_mm,
                    )

    if split_count > 0:
        reasons.append(f"画線の分断（{split_count}箇所で線が途切れ）")
    if vanished_parts > 0:
        kind = "白抜きパーツ潰れ" if negative else "一部画線・点の欠落"
        reasons.append(f"{kind}（{vanished_parts}箇所消滅）")

    return reasons, lost_pct, focus


def _build_before_hole_meta(before_fg: np.ndarray, px_per_mm: float) -> dict[str, Any]:
    """文字の閉じた白抜き穴構造（before_fg のみ依存・不変）を事前計算してキャッシュ可能にする。"""
    pad = 1
    x0_t, y0_t, bw_t, bh_t = cv2.boundingRect(before_fg)
    if bw_t == 0 or bh_t == 0:
        return {"has_holes": False}
    b_crop = before_fg[y0_t : y0_t + bh_t, x0_t : x0_t + bw_t]
    b_pad = cv2.copyMakeBorder(b_crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    n_holes, hole_lbl, hole_stats, hole_cent = cv2.connectedComponentsWithStats(
        cv2.bitwise_xor(b_pad, 1), connectivity=4, ltype=cv2.CV_16U
    )
    if n_holes <= 2:
        return {"has_holes": False}
    ext_label = int(hole_lbl[0, 0])
    min_hole_area = max(9, int(round(math.pi * ((0.0225 * px_per_mm) ** 2))))
    max_hole_area = int(round(25.0 * (px_per_mm ** 2)))
    valid_holes = [
        hi
        for hi in range(1, n_holes)
        if hi != ext_label and min_hole_area <= int(hole_stats[hi, cv2.CC_STAT_AREA]) <= max_hole_area
    ]
    if not valid_holes:
        return {"has_holes": False}
    hole_valid_lut = np.zeros(n_holes, dtype=np.uint8)
    for hi in valid_holes:
        hole_valid_lut[hi] = 1
    hole_lbl_inner = np.ascontiguousarray(hole_lbl[pad : pad + bh_t, pad : pad + bw_t])
    hole_mask_any = np.ascontiguousarray(hole_valid_lut[hole_lbl_inner])
    return {
        "has_holes": True,
        "x0_t": x0_t,
        "y0_t": y0_t,
        "bw_t": bw_t,
        "bh_t": bh_t,
        "n_holes": n_holes,
        "hole_lbl_inner": hole_lbl_inner,
        "hole_stats": hole_stats,
        "hole_cent": hole_cent,
        "valid_holes": valid_holes,
        "hole_mask_inner": hole_mask_any,
    }


def _check_hole_collapse(
    before_fg: np.ndarray,
    after_fg: np.ndarray,
    px_per_mm: float,
    origin_mm: tuple[float, float],
    *,
    hole_meta: dict[str, Any] | None = None,
) -> tuple[list[str], int, float, float, tuple[float, float] | None]:
    """(b) 文字内部の閉じた白抜き穴（口・日・歯・療・質・賞等）の閉塞・大幅縮小を検出する。"""
    reasons: list[str] = []
    focus: tuple[float, float] | None = None
    pad = 1

    meta = hole_meta if hole_meta is not None else _build_before_hole_meta(before_fg, px_per_mm)
    if not meta["has_holes"]:
        return [], 0, 0.0, 0.0, None

    x0_t = meta["x0_t"]
    y0_t = meta["y0_t"]
    bw_t = meta["bw_t"]
    bh_t = meta["bh_t"]
    a_crop = after_fg[y0_t : y0_t + bh_t, x0_t : x0_t + bw_t]
    # 高速アーリーアウト + 侵入ピクセルのみ bincount（a_pad コピー＆全面スキャンを完全排除！）
    intruded = cv2.bitwise_and(a_crop, meta["hole_mask_inner"])
    if cv2.countNonZero(intruded) == 0:
        return [], 0, 0.0, 0.0, None

    n_holes = meta["n_holes"]
    hole_lbl_inner = meta["hole_lbl_inner"]
    hole_stats = meta["hole_stats"]
    hole_cent = meta["hole_cent"]
    valid_holes = meta["valid_holes"]

    intruded_arr = np.bincount(hole_lbl_inner[intruded > 0], minlength=n_holes)

    collapsed = 0
    shrunk = 0
    max_shrink_pct = 0.0
    sum_before_hole = 0
    sum_after_hole = 0

    for hi in valid_holes:
        h_area = int(hole_stats[hi, cv2.CC_STAT_AREA])
        surviving = max(0, h_area - int(intruded_arr[hi]))
        sum_before_hole += h_area
        sum_after_hole += surviving

        shrink_ratio = 1.0 - (surviving / h_area)
        shrink_pct = shrink_ratio * 100.0
        if shrink_pct > max_shrink_pct:
            max_shrink_pct = shrink_pct

        if surviving <= 3 or shrink_ratio >= 0.92:
            collapsed += 1
            if focus is None:
                focus = (
                    origin_mm[0] + float(hole_cent[hi][0] - pad + x0_t) / px_per_mm,
                    origin_mm[1] + float(hole_cent[hi][1] - pad + y0_t) / px_per_mm,
                )
        elif shrink_ratio >= 0.60:
            shrunk += 1
            if focus is None:
                focus = (
                    origin_mm[0] + float(hole_cent[hi][0] - pad + x0_t) / px_per_mm,
                    origin_mm[1] + float(hole_cent[hi][1] - pad + y0_t) / px_per_mm,
                )

    total_hole_shrink_pct = (
        (1.0 - (sum_after_hole / sum_before_hole)) * 100.0 if sum_before_hole > 0 else 0.0
    )

    if collapsed > 0:
        reasons.append(f"白抜き穴の完全閉塞（{collapsed}箇所潰れ）")
    if shrunk > 0:
        reasons.append(f"白抜き穴の大幅縮小（{shrunk}箇所、最大 -{max_shrink_pct:.0f}%）")

    return reasons, collapsed, max_shrink_pct, total_hole_shrink_pct, focus


def _check_stroke_bridging(
    before_fg: np.ndarray,
    after_fg: np.ndarray,
    px_per_mm: float,
    origin_mm: tuple[float, float],
    *,
    breakup_meta: dict[str, Any] | None = None,
) -> tuple[int, tuple[float, float] | None]:
    """文字内の独立した画線パーツ同士（例: 三・川・は・に・濁点等）がインキ太りで癒着した箇所数を返す。"""
    min_comp_px = max(8, int(round((0.05 * px_per_mm) ** 2)))
    if breakup_meta is not None and breakup_meta.get("shape") == before_fg.shape:
        # breakup_meta の min_comp_px は bridging より小さいため、valid_b < 2 なら即 0 を返せる
        if len(breakup_meta.get("valid_b", ())) < 2:
            return 0, None
        n_b = breakup_meta["n_b"]
        lbl_b = breakup_meta["lbl_b"]
        stats_b = breakup_meta["stats_b"]
    else:
        n_b, lbl_b, stats_b, _ = cv2.connectedComponentsWithStats(
            before_fg, connectivity=8, ltype=cv2.CV_16U
        )
    valid_b = [i for i in range(1, n_b) if int(stats_b[i, cv2.CC_STAT_AREA]) >= min_comp_px]
    if len(valid_b) < 2:
        return 0, None

    n_a, lbl_a, _, _ = cv2.connectedComponentsWithStats(
        after_fg, connectivity=4, ltype=cv2.CV_16U
    )
    if n_a <= 1:
        return 0, None

    # ベクトル化 bincount で各 before 成分の最大重なり after 成分を一括集計（O(N_comp * H * W) を排除）
    fg_idx = before_fg > 0
    lb_fg = lbl_b[fg_idx]
    la_fg = lbl_a[fg_idx]
    nz = la_fg > 0
    if not np.any(nz):
        return 0, None
    lb_nz = lb_fg[nz]
    la_nz = la_fg[nz]

    a_to_bs: dict[int, list[int]] = {}
    if n_b * n_a <= 65536:
        mat = np.bincount(lb_nz * n_a + la_nz, minlength=n_b * n_a).reshape(n_b, n_a)
        for bi in valid_b:
            row = mat[bi]
            best_a = int(np.argmax(row))
            if best_a != 0 and int(row[best_a]) > 0:
                a_to_bs.setdefault(best_a, []).append(bi)
    else:
        valid_b_set = set(valid_b)
        keys = lb_nz.astype(np.int64) * n_a + la_nz.astype(np.int64)
        ukeys, ucnts = np.unique(keys, return_counts=True)
        best_for_b: dict[int, tuple[int, int]] = {}
        for uk, uc in zip(ukeys.tolist(), ucnts.tolist()):
            bi_k = uk // n_a
            if bi_k not in valid_b_set:
                continue
            al_k = uk % n_a
            prev = best_for_b.get(bi_k)
            if prev is None or uc > prev[1]:
                best_for_b[bi_k] = (al_k, uc)
        for bi_k, (al_k, _) in best_for_b.items():
            a_to_bs.setdefault(al_k, []).append(bi_k)

    bridged = 0
    focus: tuple[float, float] | None = None
    for al, blist in a_to_bs.items():
        if len(blist) >= 2:
            bridged += len(blist) - 1
            if focus is None:
                added = (lbl_a == al) & (before_fg == 0)
                ys, xs = np.nonzero(added)
                if len(xs) > 0:
                    focus = (
                        origin_mm[0] + float(xs.mean()) / px_per_mm,
                        origin_mm[1] + float(ys.mean()) / px_per_mm,
                    )
    return bridged, focus


def _find_active_world_tiles(
    cov_u8: np.ndarray,
    page_w_mm: float,
    page_h_mm: float,
    reg_mask: np.ndarray | None,
    extra_boxes: list[tuple[float, float, float, float]],
) -> list[tuple[int, int]]:
    """事前分版済みのページ画像から、インキが存在する文字候補の 24mm ワールドタイル座標 (tx, ty) を O(N_comp) で返す。"""
    h, w = cov_u8.shape
    if h == 0 or w == 0:
        return []

    px_per_mm_x = w / max(page_w_mm, 1e-6)
    px_per_mm_y = h / max(page_h_mm, 1e-6)

    _, binary = cv2.threshold(cov_u8, 24, 1, cv2.THRESH_BINARY)
    if reg_mask is not None and reg_mask.shape == binary.shape:
        binary[reg_mask] = 0

    nx = max(1, int(math.ceil(page_w_mm / WORLD_TILE_MM)))
    ny = max(1, int(math.ceil(page_h_mm / WORLD_TILE_MM)))
    active_cells: set[tuple[int, int]] = set()

    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    max_bg_w = int(w * 0.45)
    max_bg_h = int(h * 0.45)
    tile_w_px = WORLD_TILE_MM * px_per_mm_x
    tile_h_px = WORLD_TILE_MM * px_per_mm_y

    for i in range(1, n):
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if cw > max_bg_w or ch > max_bg_h:
            continue
        w_mm = cw / px_per_mm_x
        h_mm = ch / px_per_mm_y
        if w_mm > 18.0 and h_mm > 18.0 and area / max(1, cw * ch) > 0.82:
            continue
        if max(w_mm, h_mm) >= 4.0 and area / max(1, cw * ch) < 0.05:
            continue
        left = int(stats[i, cv2.CC_STAT_LEFT])
        top = int(stats[i, cv2.CC_STAT_TOP])
        tx0 = max(0, min(nx - 1, int(left / tile_w_px)))
        ty0 = max(0, min(ny - 1, int(top / tile_h_px)))
        tx1 = max(tx0, min(nx - 1, int((left + cw - 1) / tile_w_px)))
        ty1 = max(ty0, min(ny - 1, int((top + ch - 1) / tile_h_px)))
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                active_cells.add((tx, ty))

    for bx0, by0, bx1, by1 in extra_boxes:
        tx0 = max(0, int(math.floor(bx0 / WORLD_TILE_MM)))
        ty0 = max(0, int(math.floor(by0 / WORLD_TILE_MM)))
        tx1 = min(nx - 1, int(math.floor(max(bx1 - 1e-6, bx0) / WORLD_TILE_MM)))
        ty1 = min(ny - 1, int(math.floor(max(by1 - 1e-6, by0) / WORLD_TILE_MM)))
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                active_cells.add((tx, ty))

    return sorted(active_cells, key=lambda c: (c[1], c[0]))


def _stitch_tile_with_collar(
    center: PlateTileSlice,
    neighbors: dict[tuple[int, int], PlateTileSlice],
    tx: int,
    ty: int,
    collar_px: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """24mm タイル境界をまたぐ文字を欠損なく判定するため、隣接キャッシュ済みタイルが存在する辺のみ余白帯を合成する。"""
    ch, cw = center.before.shape
    c_px = max(0, min(collar_px, ch, cw))
    if c_px == 0:
        return center.before, center.after, 0, 0

    has_left = any((tx - 1, ty + dy) in neighbors for dy in (-1, 0, 1))
    has_right = any((tx + 1, ty + dy) in neighbors for dy in (-1, 0, 1))
    has_top = any((tx + dx, ty - 1) in neighbors for dx in (-1, 0, 1))
    has_bot = any((tx + dx, ty + 1) in neighbors for dx in (-1, 0, 1))
    if not (has_left or has_right or has_top or has_bot):
        return center.before, center.after, 0, 0

    # タイル境界の 2px 内側に一切インキが触れていない辺はカラー結合をスキップ（ゼロコピー高速化）
    if has_left and int(cv2.minMaxLoc(center.before[:, : min(2, cw)])[1]) == 0:
        has_left = False
    if has_right and int(cv2.minMaxLoc(center.before[:, max(0, cw - 2) :])[1]) == 0:
        has_right = False
    if has_top and int(cv2.minMaxLoc(center.before[: min(2, ch), :])[1]) == 0:
        has_top = False
    if has_bot and int(cv2.minMaxLoc(center.before[max(0, ch - 2) :, :])[1]) == 0:
        has_bot = False
    if not (has_left or has_right or has_top or has_bot):
        return center.before, center.after, 0, 0

    left_c = c_px if has_left else 0
    right_c = c_px if has_right else 0
    top_c = c_px if has_top else 0
    bot_c = c_px if has_bot else 0

    out_b = np.zeros((ch + top_c + bot_c, cw + left_c + right_c), dtype=np.uint8)
    out_a = np.zeros((ch + top_c + bot_c, cw + left_c + right_c), dtype=np.uint8)
    out_b[top_c : top_c + ch, left_c : left_c + cw] = center.before
    out_a[top_c : top_c + ch, left_c : left_c + cw] = center.after

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            if (dx == -1 and not has_left) or (dx == 1 and not has_right):
                continue
            if (dy == -1 and not has_top) or (dy == 1 and not has_bot):
                continue
            nb = neighbors.get((tx + dx, ty + dy))
            if nb is None:
                continue
            nh, nw = nb.before.shape
            if dy == -1:
                sy0, sy1 = max(0, nh - top_c), nh
                dy0, dy1 = top_c - (sy1 - sy0), top_c
            elif dy == 0:
                sy0, sy1 = 0, min(nh, ch)
                dy0, dy1 = top_c, top_c + (sy1 - sy0)
            else:
                sy0, sy1 = 0, min(nh, bot_c)
                dy0, dy1 = top_c + ch, top_c + ch + (sy1 - sy0)

            if dx == -1:
                sx0, sx1 = max(0, nw - left_c), nw
                dx0, dx1 = left_c - (sx1 - sx0), left_c
            elif dx == 0:
                sx0, sx1 = 0, min(nw, cw)
                dx0, dx1 = left_c, left_c + (sx1 - sx0)
            else:
                sx0, sx1 = 0, min(nw, right_c)
                dx0, dx1 = left_c + cw, left_c + cw + (sx1 - sx0)

            if dy1 > dy0 and dx1 > dx0:
                out_b[dy0:dy1, dx0:dx1] = nb.before[sy0:sy1, sx0:sx1]
                out_a[dy0:dy1, dx0:dx1] = nb.after[sy0:sy1, sx0:sx1]

    return out_b, out_a, left_c, top_c


def _segment_glyph_boxes_from_raster(
    fg_bin: np.ndarray,
    tile_x0: float,
    tile_y0: float,
    px_per_mm: float,
) -> list[tuple[int, int, int, int]]:
    """2400 dpi 2値マスクから文字単位のピクセルバウンディングボックス (x0, y0, x1, y1) を抽出する。

    - 表の枠線・極細長罫線・巨大図形・ヘアライン十字トンボ・バーコード縞を自動除外
    - 同一文字の分離パーツ（偏旁・濁点・半濁点・い/は/に/こ 等）は近接統合
    """
    bx_t, by_t, bw_t, bh_t = cv2.boundingRect(fg_bin)
    if bw_t == 0 or bh_t == 0:
        return []
    rx0, ry0, rx1, ry1 = bx_t, by_t, bx_t + bw_t, by_t + bh_t
    fg_crop = np.ascontiguousarray(fg_bin[ry0:ry1, rx0:rx1])

    # 大領域は 2x 縮小 (1200dpi, INTER_AREA で 1px 細線完全保持) で高速連結成分抽出
    ch_c, cw_c = fg_crop.shape
    ds_factor = 2 if max(ch_c, cw_c) >= 512 else 1
    if ds_factor == 2:
        # 0/255 入力時は *255 コピーを完全スキップ（INTER_AREA で 1px 細線も平均 >= 63 > 0 で完全保持）
        src_ds = fg_crop if int(cv2.minMaxLoc(fg_crop)[1]) > 1 else (fg_crop * 255)
        fg_ds = cv2.resize(src_ds, ((cw_c + 1) // 2, (ch_c + 1) // 2), interpolation=cv2.INTER_AREA)
        _, cc_in = cv2.threshold(fg_ds, 0, 1, cv2.THRESH_BINARY)
        sx_back = cw_c / float(cc_in.shape[1])
        sy_back = ch_c / float(cc_in.shape[0])
    else:
        cc_in = fg_crop
        sx_back = sy_back = 1.0

    n, _, stats, _ = cv2.connectedComponentsWithStats(cc_in, connectivity=8, ltype=cv2.CV_16U)
    if n <= 1:
        return []

    raw_boxes: list[tuple[int, int, int, int, int]] = []  # (x0, y0, x1, y1, area)
    min_px = max(4, int(round(_MIN_GLYPH_MM * px_per_mm)))
    max_px = int(round(_MAX_GLYPH_MM * px_per_mm))
    min_area = max(12, int(round((0.04 * px_per_mm) ** 2)))
    area_scale = sx_back * sy_back

    for i in range(1, n):
        lx = int(round(int(stats[i, cv2.CC_STAT_LEFT]) * sx_back))
        ly = int(round(int(stats[i, cv2.CC_STAT_TOP]) * sy_back))
        bw = max(1, int(round(int(stats[i, cv2.CC_STAT_WIDTH]) * sx_back)))
        bh = max(1, int(round(int(stats[i, cv2.CC_STAT_HEIGHT]) * sy_back)))
        area = int(round(int(stats[i, cv2.CC_STAT_AREA]) * area_scale))
        if area < min_area:
            continue
        if max(bw, bh) < min_px or max(bw, bh) > max_px:
            continue
        # 2x 縮小時は 2400dpi 原画像上のタイト bbox に補正
        if ds_factor == 2:
            qx0 = max(0, lx - 2)
            qy0 = max(0, ly - 2)
            qx1 = min(cw_c, lx + bw + 2)
            qy1 = min(ch_c, ly + bh + 2)
            tbx, tby, tbw, tbh = cv2.boundingRect(fg_crop[qy0:qy1, qx0:qx1])
            if tbw == 0 or tbh == 0:
                continue
            x = qx0 + tbx + rx0
            y = qy0 + tby + ry0
            bw, bh = tbw, tbh
            area = cv2.countNonZero(fg_crop[qy0 + tby : qy0 + tby + tbh, qx0 + tbx : qx0 + tbx + tbw])
            if area < min_area or max(bw, bh) < min_px or max(bw, bh) > max_px:
                continue
        else:
            x = lx + rx0
            y = ly + ry0
        w_mm = bw / px_per_mm
        h_mm = bh / px_per_mm
        long_mm = max(w_mm, h_mm)
        short_mm = min(w_mm, h_mm)
        fill = area / max(1, bw * bh)
        # ヘアライン十字トンボ・細い枠断片を除外
        if long_mm >= 4.0 and fill < 0.06:
            continue
        # 表の極細水平・垂直罫線（長さ >= 8mm かつ太さ <= 0.35mm かつ純直線）を除外
        if long_mm >= 8.0 and short_mm <= 0.35 and (long_mm / max(short_mm, 1e-4)) >= 14.0 and fill >= 0.85:
            continue
        # 大きなベタ塗り矩形（スウォッチチップや背景片）を除外
        if w_mm > 8.0 and h_mm > 8.0 and fill > 0.88:
            continue
        raw_boxes.append((x, y, x + bw, y + bh, area))

    if not raw_boxes:
        return []

    # バーコード縞（高さ/幅が揃った純ベタ細長矩形が 6 本以上平行整列）を検出して除外
    bar_indices = [
        idx
        for idx, (x0, y0, x1, y1, area) in enumerate(raw_boxes)
        if (max(x1 - x0, y1 - y0) / max(1, min(x1 - x0, y1 - y0)) >= 4.0)
        and (area / max(1, (x1 - x0) * (y1 - y0)) >= 0.86)
        and (max(x1 - x0, y1 - y0) / px_per_mm >= 4.0)
    ]
    skip_bars: set[int] = set()
    if len(bar_indices) >= 6:
        for bi in bar_indices:
            bx0, by0, bx1, by1, _ = raw_boxes[bi]
            bh = by1 - by0
            bw = bx1 - bx0
            is_vert_bar = bh > bw
            peers = 0
            for bj in bar_indices:
                ox0, oy0, ox1, oy1, _ = raw_boxes[bj]
                if is_vert_bar:
                    if abs((oy1 - oy0) - bh) <= bh * 0.28 and abs(oy0 - by0) <= bh * 0.28:
                        peers += 1
                else:
                    if abs((ox1 - ox0) - bw) <= bw * 0.28 and abs(ox0 - bx0) <= bw * 0.28:
                        peers += 1
            if peers >= 6:
                skip_bars.add(bi)

    boxes = [(x0, y0, x1, y1) for idx, (x0, y0, x1, y1, _) in enumerate(raw_boxes) if idx not in skip_bars]
    if len(boxes) <= 1:
        return boxes

    m = len(boxes)
    parent = list(range(m))
    gbox: list[list[int]] = [[x0, y0, x1, y1] for x0, y0, x1, y1 in boxes]

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
            ga, gb = gbox[ri], gbox[rj]
            ga[0] = min(ga[0], gb[0])
            ga[1] = min(ga[1], gb[1])
            ga[2] = max(ga[2], gb[2])
            ga[3] = max(ga[3], gb[3])

    order = sorted(range(m), key=lambda idx: (boxes[idx][0], boxes[idx][1]))
    for pos_a, i in enumerate(order):
        ax0, ay0, ax1, ay1 = boxes[i]
        aw, ah = ax1 - ax0, ay1 - ay0
        sa = max(aw, ah)
        for pos_b in range(pos_a + 1, m):
            j = order[pos_b]
            bx0, by0, bx1, by1 = boxes[j]
            if bx0 - ax1 > max(sa * 0.35, int(round(0.45 * px_per_mm))):
                break
            ri, rj = find(i), find(j)
            if ri == rj:
                continue

            bw, bh = bx1 - bx0, by1 - by0
            ga, gb = gbox[ri], gbox[rj]
            gaw, gah = ga[2] - ga[0], ga[3] - ga[1]
            gbw, gbh = gb[2] - gb[0], gb[3] - gb[1]
            ref = max(gaw, gah, gbw, gbh)

            ux0 = min(ga[0], gb[0])
            uy0 = min(ga[1], gb[1])
            ux1 = max(ga[2], gb[2])
            uy1 = max(ga[3], gb[3])
            uw, uh = ux1 - ux0, uy1 - uy0
            if max(uw, uh) > ref * 1.38:
                continue

            ov_x = max(0, min(ax1, bx1) - max(ax0, bx0))
            ov_y = max(0, min(ay1, by1) - max(ay0, by0))
            gap_x = max(0, max(ax0 - bx1, bx0 - ax1))
            gap_y = max(0, max(ay0 - by1, by0 - ay1))

            if ov_x > 0 and ov_y > 0:
                if ov_x / max(1, min(aw, bw)) >= 0.25 and ov_y / max(1, min(ah, bh)) >= 0.25:
                    if max(uw, uh) / max(1, min(uw, uh)) <= 1.45:
                        union(i, j)
                        continue

            is_frag_a = (min(gaw, gah) < max(gaw, gah) * 0.72) or (max(gaw, gah) < ref * 0.65)
            is_frag_b = (min(gbw, gbh) < max(gbw, gbh) * 0.72) or (max(gbw, gbh) < ref * 0.65)
            if not (is_frag_a or is_frag_b):
                continue

            tight_gap = ref * 0.18
            if (
                (ov_y / max(1, min(ah, bh)) >= 0.45 and gap_x <= tight_gap)
                or (ov_x / max(1, min(aw, bw)) >= 0.45 and gap_y <= tight_gap)
            ):
                if max(uw, uh) / max(1, min(uw, uh)) <= 1.35:
                    union(i, j)

    groups: dict[int, list[int]] = {}
    for idx in range(m):
        groups.setdefault(find(idx), []).append(idx)

    return [(gbox[root][0], gbox[root][1], gbox[root][2], gbox[root][3]) for root in groups]


def _emit_line_findings(
    *,
    page_idx: int,
    plate_label: str | None,
    line_bbox: BBox,
    bundles: list[_GlyphSimBundle],
    ocr_ng_reason: str | None,
    ocr_extra: dict[str, Any],
    severe_crushing_is_ng: bool,
    check_id: str,
    findings: list[Finding],
) -> None:
    """1行分の物理異常＆OCR異常を重複なく Finding リストへ追加する。"""
    prefix = f"【{plate_label}版】" if plate_label else ""
    warn_bundles = [b for b in bundles if b.reasons_a or b.reasons_b]

    if ocr_ng_reason is not None:
        phys_notes: list[str] = []
        for b in warn_bundles:
            phys_notes.extend(b.reasons_a)
            phys_notes.extend(b.reasons_b)
        uniq_phys = list(dict.fromkeys(phys_notes))
        full_reason = prefix + ocr_ng_reason
        if uniq_phys:
            full_reason += " ／ 物理要因: " + "・".join(uniq_phys[:3])

        if len(warn_bundles) == 1:
            target_bbox = warn_bundles[0].glyph.bbox
            target_focus = warn_bundles[0].focus_point
            rel_ids = list(warn_bundles[0].glyph.object_ids)
        else:
            target_bbox = line_bbox
            worst = (
                max(
                    warn_bundles,
                    key=lambda b: (b.collapsed_holes * 100 + b.max_hole_shrink_pct + b.lost_area_pct),
                )
                if warn_bundles
                else None
            )
            target_focus = worst.focus_point if worst is not None else None
            rel_ids = [oid for b in bundles for oid in b.glyph.object_ids]

        findings.append(
            Finding(
                check_id=check_id,
                category="print_sim_ng",
                severity="NG",
                page=page_idx,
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
                    "plate": plate_label,
                    "physical_reasons": uniq_phys,
                    "negative": any(b.negative for b in bundles),
                },
            )
        )
        return

    for b in warn_bundles:
        all_reasons = b.reasons_a + b.reasons_b
        is_severe_crush = severe_crushing_is_ng and (
            b.collapsed_holes >= 2
            or (b.collapsed_holes >= 1 and b.total_hole_shrink_pct >= 85.0)
            or b.lost_area_pct >= 92.0
        )
        if is_severe_crush:
            sev = "NG"
            cat = "print_sim_ng"
            if b.lost_area_pct >= 92.0:
                title = "印刷不可の恐れ（文字・画線の消滅）"
                sub_type = "severe_loss"
            else:
                title = "印刷不可の恐れ（文字潰れ・白抜き穴閉塞）"
                sub_type = "severe_crush"
        else:
            sev = "WARN"
            cat = "print_sim_warn"
            is_bridging_only = (
                not b.reasons_a
                and b.bridged_strokes > 0
                and b.collapsed_holes == 0
                and b.max_hole_shrink_pct < 60.0
            )
            if b.reasons_a and b.reasons_b:
                title = "品質注意（画線異常＋白抜き穴潰れ）"
                sub_type = "breakup_and_hole"
            elif b.reasons_a:
                title = "品質注意（画線分断・消滅）"
                sub_type = "breakup"
            elif is_bridging_only:
                title = "品質注意（画線同士の癒着・潰れ）"
                sub_type = "bridging"
            else:
                title = "品質注意（白抜き穴の縮小・閉塞）"
                sub_type = "hole_collapse"

        if sub_type == "bridging":
            meas_val = float(b.bridged_strokes)
            thr_val = 1.0
            unit_val = "箇所"
        else:
            meas_val = round(b.max_hole_shrink_pct if b.reasons_b else b.lost_area_pct, 1)
            thr_val = 60.0 if b.reasons_b else 12.0
            unit_val = "%"

        findings.append(
            Finding(
                check_id=check_id,
                category=cat,
                severity=sev,  # type: ignore[arg-type]
                page=page_idx,
                bbox=b.glyph.bbox,
                title=title,
                reason=prefix + "／".join(all_reasons),
                measured=meas_val,
                threshold=thr_val,
                unit=unit_val,
                focus_point=b.focus_point,
                related_object_ids=list(b.glyph.object_ids),
                extra={
                    "plate": plate_label,
                    "sub_type": sub_type,
                    "reasons_a": b.reasons_a,
                    "reasons_b": b.reasons_b,
                    "collapsed_holes": b.collapsed_holes,
                    "max_hole_shrink_pct": round(b.max_hole_shrink_pct, 1),
                    "total_hole_shrink_pct": round(b.total_hole_shrink_pct, 1),
                    "lost_area_pct": round(b.lost_area_pct, 1),
                    "bridged_strokes": b.bridged_strokes,
                    "bridged_merges": b.bridged_strokes,
                    "negative": b.negative,
                },
            )
        )


def detect_negative_text_regions(
    base_covs: dict[str, np.ndarray],
    page_w_mm: float,
    page_h_mm: float,
    *,
    target_plates: list[str] | None = None,
    max_regions: int = 24,
) -> list[dict[str, Any]]:
    """事前分版済み画像から「高網%ベタ領域内に抜かれた白抜き文字（ネガ領域）候補」を自動検出する。"""
    if not base_covs or page_w_mm <= 0 or page_h_mm <= 0:
        return []

    plate_names = list(base_covs.keys()) if target_plates is None else [p for p in target_plates if p in base_covs]
    raw_candidates: list[tuple[float, float, float, float, str, int]] = []

    for pname in plate_names:
        cov = base_covs.get(pname)
        if cov is None or cov.size == 0 or int(cv2.minMaxLoc(cov)[1]) < 180:
            continue
        h, w = cov.shape
        px_per_mm_x = w / max(page_w_mm, 1e-6)
        px_per_mm_y = h / max(page_h_mm, 1e-6)

        # 高網%（>= 70%）ベタ領域内の白抜き（<= 20%）成分を抽出
        solid = (cov >= 178).astype(np.uint8)
        if int(np.count_nonzero(solid)) < 120:
            continue

        # 外部背景と繋がらない、ベタ領域に囲まれた白抜き穴のみを抽出
        holes_mask = (cov <= 52).astype(np.uint8)
        padded = np.pad(holes_mask, 1, mode="constant", constant_values=1)
        n_c, lbl, stats, _ = cv2.connectedComponentsWithStats(padded, connectivity=4)
        ext_label = int(lbl[0, 0])

        glyph_boxes: list[tuple[float, float, float, float]] = []
        for i in range(1, n_c):
            if i == ext_label:
                continue
            bx = int(stats[i, cv2.CC_STAT_LEFT]) - 1
            by = int(stats[i, cv2.CC_STAT_TOP]) - 1
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            if bx < 0 or by < 0 or bx + bw > w or by + bh > h:
                continue
            w_mm = bw / px_per_mm_x
            h_mm = bh / px_per_mm_y
            long_mm = max(w_mm, h_mm)
            short_mm = min(w_mm, h_mm)
            if long_mm < 0.7 or long_mm > 18.0 or short_mm < 0.15:
                continue
            fill = area / max(1, bw * bh)
            # 大きな丸抜き・窓抜き（> 10mm かつ高充填率）は白抜き文字ではない
            if w_mm > 8.5 and h_mm > 8.5 and fill > 0.65:
                continue
            # 周囲 2px が実際にベタインキ（>= 70%）で囲まれているか確認
            rx0 = max(0, bx - 2)
            ry0 = max(0, by - 2)
            rx1 = min(w, bx + bw + 2)
            ry1 = min(h, by + bh + 2)
            ring_solid = int(np.count_nonzero(solid[ry0:ry1, rx0:rx1]))
            ring_total = max(1, (rx1 - rx0) * (ry1 - ry0) - area)
            if ring_solid / ring_total < 0.55:
                continue
            glyph_boxes.append((bx / px_per_mm_x, by / px_per_mm_y, (bx + bw) / px_per_mm_x, (by + bh) / px_per_mm_y))

        if len(glyph_boxes) < 2:
            continue

        # 近接する白抜き文字同士をクラスタリングして 1 つの白抜き領域枠へ統合
        m = len(glyph_boxes)
        parent = list(range(m))

        def find(k: int) -> int:
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k

        for i in range(m):
            ax0, ay0, ax1, ay1 = glyph_boxes[i]
            sa = max(ax1 - ax0, ay1 - ay0)
            for j in range(i + 1, m):
                bx0, by0, bx1, by1 = glyph_boxes[j]
                sb = max(bx1 - bx0, by1 - by0)
                if max(sa, sb) > min(sa, sb) * 3.5:
                    continue
                gap_x = max(0.0, max(ax0 - bx1, bx0 - ax1))
                gap_y = max(0.0, max(ay0 - by1, by0 - ay1))
                max_gap = max(2.2, max(sa, sb) * 1.4)
                if gap_x <= max_gap and gap_y <= max_gap:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri

        clusters: dict[int, list[tuple[float, float, float, float]]] = {}
        for idx, b in enumerate(glyph_boxes):
            clusters.setdefault(find(idx), []).append(b)

        for cl in clusters.values():
            if len(cl) < 2:
                continue
            x0 = max(0.0, min(b[0] for b in cl) - 0.8)
            y0 = max(0.0, min(b[1] for b in cl) - 0.8)
            x1 = min(page_w_mm, max(b[2] for b in cl) + 0.8)
            y1 = min(page_h_mm, max(b[3] for b in cl) + 0.8)
            if x1 - x0 < 1.5 or y1 - y0 < 1.0:
                continue
            raw_candidates.append((x0, y0, x1, y1, pname, len(cl)))

    # 複数版で重なる同一白抜き領域をマージ
    raw_candidates.sort(key=lambda c: -c[5])
    merged: list[list[Any]] = []
    for x0, y0, x1, y1, pname, cnt in raw_candidates:
        placed = False
        for item in merged:
            mx0, my0, mx1, my1 = item[0], item[1], item[2], item[3]
            ix0, iy0 = max(x0, mx0), max(y0, my0)
            ix1, iy1 = min(x1, mx1), min(y1, my1)
            if ix1 > ix0 and iy1 > iy0:
                ov = (ix1 - ix0) * (iy1 - iy0)
                min_area = min((x1 - x0) * (y1 - y0), (mx1 - mx0) * (my1 - my0))
                if ov / max(min_area, 1e-6) >= 0.4:
                    item[0] = min(mx0, x0)
                    item[1] = min(my0, y0)
                    item[2] = max(mx1, x1)
                    item[3] = max(my1, y1)
                    if pname not in item[4]:
                        item[4].append(pname)
                    item[5] = max(item[5], cnt)
                    placed = True
                    break
        if not placed:
            merged.append([x0, y0, x1, y1, [pname], cnt])

    merged.sort(key=lambda it: (round(it[1], 1), round(it[0], 1)))
    return [
        {
            "bbox": [round(it[0], 2), round(it[1], 2), round(it[2], 2), round(it[3], 2)],
            "plates": it[4],
            "glyph_count": int(it[5]),
        }
        for it in merged[:max_regions]
    ]
