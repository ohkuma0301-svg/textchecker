"""印刷結果シミュレーター判定プラグイン（Before vs After 3基準比較）。

プレビュー表示と完全に同じ 2400 dpi 版別ラスター（Ghostscript / PyMuPDF 分版）上で
直接シミュレーション＆判定を行う WYSIWYG 方式を採用し、90°/180°/270° 回転文字・
特色版・複合パス・Form XObject 内の文字も取りこぼさずに検出する:
  (c) 4方向自動正立 OCR 再読込比較（物理劣化ガード付きで誤検出を排除） -> NG（最優先）
  (b) 閉じた白抜き穴（0.045mm〜）の完全閉塞・大幅縮小／画線癒着         -> NG（重度潰れ）または WARN
  (a) 連結成分の分断・消滅（線が途切れた・画線／濁点が消えた）           -> WARN（完全消滅は NG）

※ 単体テスト等で pdf_path が渡されない合成 DocumentModel では従来のベクターパス経路へ自動フォールバック。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import re
import unicodedata
from typing import Any

import cv2
import numpy as np

from ..model import PROCESS_INKS, BBox, DocumentModel, Finding, PathObj
from ..ocr import OcrAdapter, get_default_ocr
from ..render import is_mupdf_spot_available
from ..render.separations import find_ghostscript, is_white_ink_name
from ..sim import SIM_DPI, SimParams, SimResult, simulate_mask
from ..sim.engine import cv2_single_thread_pool_guard
from ..sim.tile_renderer import (
    WORLD_TILE_MM,
    PlateTileSlice,
    SimTileCache,
    _ensure_exact_raw_tiles,
    _extract_raw_rect_tile,
    _normalize_neg_and_params,
    _warm_sim_slices_parallel,
)
from ..text_layout import GlyphCandidate, TextLine, extract_text_lines
from .base import CheckContext, CheckPlugin, ParamSpec

MAX_GLYPH_RASTER_DIM = 1400
_SUBPIXEL_SHIFT = 4
_SUBPIXEL_MUL = 1 << _SUBPIXEL_SHIFT

# OCR 行画像の高さ（RapidOCR の PP-OCRv4 最適サイズ）
_OCR_TARGET_HEIGHT_PX = 56
_OCR_PAD_PX = 16

# 2400 dpi 分版直接判定のタイルサイズ（プレビューと同じ 24mm ワールドグリッドを完全共有）
_PLATE_ROI_STRIDE_MM = WORLD_TILE_MM
_PLATE_ROI_OVERLAP_MM = 2.5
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
            out.append((min(float(bx0), float(bx1)), min(float(by0), float(by1)), max(float(bx0), float(bx1)), max(float(by0), float(by1))))
        except Exception:
            continue
    return out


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

    # 2) 各連結成分ごとの「分断」または「パーツ消滅（濁点・画線欠落）」をベクトル化 bincount で一括判定
    #    （lbl_b == bi の全画面スキャンと np.unique を完全排除し 100% ビット完全一致）
    split_count = 0
    vanished_parts = 0
    fg_idx = before_fg > 0
    lb_fg = lbl_b[fg_idx]
    la_fg = lbl_a[fg_idx]
    nz = la_fg > 0
    lb_nz = lb_fg[nz]
    la_nz = la_fg[nz]

    surviving_by_b = np.bincount(lb_nz, minlength=n_b) if lb_nz.size > 0 else np.zeros(n_b, dtype=np.int64)

    # (bi, albl) の重複カウントを高速集計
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
                # フォーカス座標は異常発生時の 1 回だけ厳密計算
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


def _check_hole_collapse(
    before_fg: np.ndarray,
    after_fg: np.ndarray,
    px_per_mm: float,
    origin_mm: tuple[float, float],
) -> tuple[list[str], int, float, float, tuple[float, float] | None]:
    """(b) 文字内部の閉じた白抜き穴（口・日・歯・療・質・賞等）の閉塞・大幅縮小を検出する。

    最小等価直径 0.045mm（2400dpi で約 14px）以上の穴を対象とし、
    5.5pt 程度の極小漢字の穴潰れも回転角度に関係なく正確に捕捉する。
    外周と繋がった鋭角の谷・ハライ隙間は外部背景成分となるため誤検出しない。
    """
    reasons: list[str] = []
    focus: tuple[float, float] | None = None

    pad = 1
    # before_fg のタイト bbox のみに限定して連結成分＋bincount を実行（余白ゼロで ~5x 高速）
    row_nz = np.flatnonzero(np.any(before_fg, axis=1))
    if row_nz.size == 0:
        return [], 0, 0.0, 0.0, None
    y0_t, y1_t = int(row_nz[0]), int(row_nz[-1]) + 1
    col_nz = np.flatnonzero(np.any(before_fg[y0_t:y1_t, :], axis=0))
    if col_nz.size == 0:
        return [], 0, 0.0, 0.0, None
    x0_t, x1_t = int(col_nz[0]), int(col_nz[-1]) + 1
    b_crop = before_fg[y0_t:y1_t, x0_t:x1_t]
    a_crop = after_fg[y0_t:y1_t, x0_t:x1_t]

    b_pad = np.pad(b_crop, pad, mode="constant", constant_values=0)
    a_pad = np.pad(a_crop, pad, mode="constant", constant_values=0)

    n_holes, hole_lbl, hole_stats, hole_cent = cv2.connectedComponentsWithStats(
        (1 - b_pad).astype(np.uint8), connectivity=4
    )
    ext_label = int(hole_lbl[0, 0])

    # 最小等価直径 0.045mm 以上（極小漢字の閉じた穴まで捕捉）〜最大 25mm² 以下（表枠セルを除外）
    min_hole_area = max(9, int(round(math.pi * ((0.0225 * px_per_mm) ** 2))))
    max_hole_area = int(round(25.0 * (px_per_mm ** 2)))

    # 全穴の残存白ピクセル数を単一 C ベクトル演算 np.bincount で一括取得
    surviving_arr = np.bincount(hole_lbl[a_pad == 0], minlength=n_holes)

    collapsed = 0
    shrunk = 0
    max_shrink_pct = 0.0
    sum_before_hole = 0
    sum_after_hole = 0

    for hi in range(1, n_holes):
        if hi == ext_label:
            continue
        h_area = int(hole_stats[hi, cv2.CC_STAT_AREA])
        if h_area < min_hole_area or h_area > max_hole_area:
            continue
        surviving = int(surviving_arr[hi])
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
) -> tuple[int, tuple[float, float] | None]:
    """文字内の独立した画線パーツ同士（例: 三・川・は・に・濁点等）がインキ太りで癒着した箇所数を返す。"""
    min_comp_px = max(8, int(round((0.05 * px_per_mm) ** 2)))
    n_b, lbl_b, stats_b, _ = cv2.connectedComponentsWithStats(before_fg, connectivity=8)
    valid_b = [i for i in range(1, n_b) if int(stats_b[i, cv2.CC_STAT_AREA]) >= min_comp_px]
    if len(valid_b) < 2:
        return 0, None

    n_a, lbl_a, _, _ = cv2.connectedComponentsWithStats(after_fg, connectivity=4)
    if n_a <= 1:
        return 0, None

    # 各 after 連結成分に何個の元 before 成分が吸収されたかを確認
    a_to_bs: dict[int, list[int]] = {}
    for bi in valid_b:
        vals, cnts = np.unique(lbl_a[lbl_b == bi], return_counts=True)
        best_a = 0
        best_cnt = 0
        for al, cnt in zip(vals, cnts):
            if al != 0 and int(cnt) > best_cnt:
                best_a = int(al)
                best_cnt = int(cnt)
        if best_a != 0:
            a_to_bs.setdefault(best_a, []).append(bi)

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
    """物理劣化ガード付き OCR NG 判定。

    大きな正常文字（例: 図番:261106i-mb）で物理的な潰れ・欠落が一切起きていないのに
    OCR が1文字だけ揺れたケース（mら → mb 等）を確実に除外する。
    """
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
        # 物理劣化が一切ない場合は、信頼度が壊滅的に急落したケース以外は OCR の揺れとみなして無視
        if conf_drop >= 0.25 and conf_after < 0.55:
            return True, f"印刷後にOCR誤読・欠落（元:「{norm_before}」→ 印刷後:「{norm_after}」）"
        return False, None

    if phys_changed and conf_before >= 0.70 and (conf_after < 0.45 or conf_drop >= 0.25):
        return True, f"印刷後に判読性が急落（「{norm_before}」信頼度 {conf_before:.0%} → {conf_after:.0%}）"

    return False, None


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


# ---------------------------------------------------------------------------
# WYSIWYG 2400 dpi 分版ラスター直接判定エンジン
# ---------------------------------------------------------------------------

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

    # ページ全体を覆う巨大ベタ背景は除外し、文字・シンボル等の小〜中成分だけ stats bbox から直接セル化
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
        # 大きなベタ面（> 18x18mm で充填率 > 82%）は背景矩形とみなして除外
        if w_mm > 18.0 and h_mm > 18.0 and area / max(1, cw * ch) > 0.82:
            continue
        # ヘアライン十字トンボ（> 4mm で充填率 < 5%）も除外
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

    # 白抜き指定領域が重なるタイルも必ず含める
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

    - 表の枠線・巨大図形・ヘアライン十字トンボ・バーコード縞を自動除外
    - 同一文字の分離パーツ（偏旁・濁点・半濁点・い/は/に/こ 等）は近接統合
    """
    # タイト非ゼロ bbox にクロップしてから連結成分抽出（白余白の多いタイルを大幅高速化）
    row_nz = np.flatnonzero(np.any(fg_bin, axis=1))
    if row_nz.size == 0:
        return []
    ry0, ry1 = int(row_nz[0]), int(row_nz[-1]) + 1
    col_nz = np.flatnonzero(np.any(fg_bin[ry0:ry1, :], axis=0))
    if col_nz.size == 0:
        return []
    rx0, rx1 = int(col_nz[0]), int(col_nz[-1]) + 1
    fg_crop = np.ascontiguousarray(fg_bin[ry0:ry1, rx0:rx1])

    n, _, stats, _ = cv2.connectedComponentsWithStats(fg_crop, connectivity=8)
    if n <= 1:
        return []

    raw_boxes: list[tuple[int, int, int, int, int]] = []  # (x0, y0, x1, y1, area)
    min_px = max(4, int(round(_MIN_GLYPH_MM * px_per_mm)))
    max_px = int(round(_MAX_GLYPH_MM * px_per_mm))
    min_area = max(12, int(round((0.04 * px_per_mm) ** 2)))

    for i in range(1, n):
        x = int(stats[i, cv2.CC_STAT_LEFT]) + rx0
        y = int(stats[i, cv2.CC_STAT_TOP]) + ry0
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        if max(bw, bh) < min_px or max(bw, bh) > max_px:
            continue
        w_mm = bw / px_per_mm
        h_mm = bh / px_per_mm
        fill = area / max(1, bw * bh)
        # ヘアライン十字トンボ・細い枠断片を除外
        if max(w_mm, h_mm) >= 4.0 and fill < 0.06:
            continue
        # 大きなベタ塗り矩形（スウォッチチップや背景片）を除外
        if w_mm > 8.0 and h_mm > 8.0 and fill > 0.88:
            continue
        raw_boxes.append((x, y, x + bw, y + bh, area))

    if not raw_boxes:
        return []

    # バーコード縞（高さ/幅が揃った純ベタ細長矩形が 8 本以上平行整列）を検出して除外
    bar_indices = [
        idx
        for idx, (x0, y0, x1, y1, area) in enumerate(raw_boxes)
        if (max(x1 - x0, y1 - y0) / max(1, min(x1 - x0, y1 - y0)) >= 4.5)
        and (area / max(1, (x1 - x0) * (y1 - y0)) >= 0.88)
        and (max(x1 - x0, y1 - y0) / px_per_mm >= 5.0)
    ]
    skip_bars: set[int] = set()
    if len(bar_indices) >= 8:
        # 同じ縦位置・同じ長さ帯に 8 本以上集まる縞群のみバーコードとみなす
        for bi in bar_indices:
            bx0, by0, bx1, by1, _ = raw_boxes[bi]
            bh = by1 - by0
            bw = bx1 - bx0
            is_vert_bar = bh > bw
            peers = 0
            for bj in bar_indices:
                ox0, oy0, ox1, oy1, _ = raw_boxes[bj]
                if is_vert_bar:
                    if abs((oy1 - oy0) - bh) <= bh * 0.25 and abs(oy0 - by0) <= bh * 0.25:
                        peers += 1
                else:
                    if abs((ox1 - ox0) - bw) <= bw * 0.25 and abs(ox0 - bx0) <= bw * 0.25:
                        peers += 1
            if peers >= 8:
                skip_bars.add(bi)

    boxes = [(x0, y0, x1, y1) for idx, (x0, y0, x1, y1, _) in enumerate(raw_boxes) if idx not in skip_bars]
    if len(boxes) <= 1:
        return boxes

    # Union-Find で包含・重なり・極近接パーツ（濁点・偏旁・こ/い/は 等）を 1 文字に統合
    # ※ グループ全体の統合外接ボックスを追跡し、隣り合う別文字同士の連鎖結合を確実に防ぐ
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
            sb = max(bw, bh)
            ga, gb = gbox[ri], gbox[rj]
            gaw, gah = ga[2] - ga[0], ga[3] - ga[1]
            gbw, gbh = gb[2] - gb[0], gb[3] - gb[1]
            ref = max(gaw, gah, gbw, gbh)

            # 結合後のグループ全体枠が 1 文字の正方形枠から逸脱する場合は別文字として結合しない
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

            # 1) 外接矩形が強く重なっている（包含・交差する同一漢字のパーツ）
            if ov_x > 0 and ov_y > 0:
                if ov_x / max(1, min(aw, bw)) >= 0.25 and ov_y / max(1, min(ah, bh)) >= 0.25:
                    if max(uw, uh) / max(1, min(uw, uh)) <= 1.45:
                        union(i, j)
                        continue

            # 2) 少なくとも一方が文字の断片（偏旁・冠脚・濁点等）であり、
            #    隙間が極小（文字サイズの 18% 以下）かつ結合後がほぼ正方形（縦横比 <= 1.35）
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

    merged: list[tuple[int, int, int, int]] = []
    for root in groups:
        x0, y0, x1, y1 = gbox[root]
        merged.append((x0, y0, x1, y1))
    return merged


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
            # 最も潰れ・欠落が激しい文字位置へ自動ズームするようフォーカスを合わせる
            worst = max(
                warn_bundles,
                key=lambda b: (b.collapsed_holes * 100 + b.max_hole_shrink_pct + b.lost_area_pct),
            ) if warn_bundles else None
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


class PrintSimCheck(CheckPlugin):
    id = "print_sim"
    name = "印刷結果シミュレーション判定"
    category = "print_sim"
    color = "#DC2626"
    description = (
        "2400 dpi の物理印刷シミュレーション（欠落・カスレ・インキ太り）を実行し、"
        "Before/After 比較で OCR 誤読・欠落（NG）および画線分断・白抜き穴潰れ（品質注意）を検出します。"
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

        pdf_path = ctx.shared.get("pdf_path")
        if pdf_path is not None and Path(pdf_path).is_file():
            return self._run_plate_raster_check(
                doc=doc,
                ctx=ctx,
                pdf_path=Path(pdf_path),
                params=params,
                negative_regions=negative_regions,
                target_plate_set=target_plate_set,
            )

        ocr: OcrAdapter | None = None
        if enable_ocr:
            ocr = ctx.shared.get("ocr_adapter")
            if ocr is None:
                try:
                    ocr = get_default_ocr()
                except Exception:
                    ocr = None

        return self._run_vector_check(
            doc=doc,
            ctx=ctx,
            params=params,
            negative_regions=negative_regions,
            target_plate_set=target_plate_set,
            ocr=ocr,
        )

    # ------------------------------------------------------------------
    # Path A: 2400 dpi 分版ラスター直接・個別ピンポイント判定（プレビューと 24mm タイルキャッシュ完全共有）
    # ------------------------------------------------------------------
    def _run_plate_raster_check(
        self,
        *,
        doc: DocumentModel,
        ctx: CheckContext,
        pdf_path: Path,
        params: SimParams,
        negative_regions: list[dict[str, Any]],
        target_plate_set: set[str] | None,
    ) -> list[Finding]:
        """プレビューと同一の 24mm ワールドタイルキャッシュ上で 2400 dpi 物理判定を実行する。

        行・列単位のざっくり OCR 枠は一切出さず、実際に潰れ・閉塞・分断・消滅・癒着が起きた
        個別の文字／箇所だけをピンポイントで NG / 品質注意 として抽出する。
        同時に job.sim_tile_cache を事前ウォームアップするため、判定後の拡大確認も 0ms 化する。
        """
        ctx.report_progress(3, 0, 0, "extract")
        base_plate_covs: dict[int, dict[str, np.ndarray]] = ctx.shared.get("base_plate_covs") or {}
        tile_cache: SimTileCache = ctx.shared.get("tile_cache") or SimTileCache()
        known_spots = [name for name, info in doc.inks.items() if info.kind == "spot"]
        use_gs = bool(known_spots and find_ghostscript())

        if target_plate_set is not None:
            plates_to_check = [n for n in doc.inks.keys() if n in target_plate_set]
        else:
            plates_to_check = [n for n in doc.inks.keys() if not is_white_ink_name(n)]
            if not plates_to_check:
                plates_to_check = list(doc.inks.keys())

        # 1) 全ページ・全対象版の活性 24mm ワールドタイル (tx, ty) を特定
        page_tile_jobs: list[
            tuple[int, list[tuple[int, int, float, float, float, float, tuple, tuple]], dict[tuple[int, int], list[str]]]
        ] = []
        total_tile_plate_steps = 0

        for pg in doc.pages:
            ctx.check_cancelled()
            cov_map = base_plate_covs.get(pg.index)
            if not cov_map:
                raw_low = _extract_raw_rect_tile(
                    pdf_path, pg.index, pg.width_mm, pg.height_mm, 0.0, 0.0, pg.width_mm, pg.height_mm, 120.0, known_spots
                )
                cov_map = {k: v for k, v in raw_low.before_crops.items() if v is not None}

            # 4版以上に同時100%で乗っているピクセル（トンボ等のレジストレーションマーク）を自動識別
            reg_mask: np.ndarray | None = None
            valid_covs = [arr for arr in cov_map.values() if arr is not None and arr.size > 0]
            if len(valid_covs) >= 4:
                ref_shape = valid_covs[0].shape
                stack_cnt = np.zeros(ref_shape, dtype=np.uint8)
                for arr in valid_covs:
                    if arr.shape == ref_shape:
                        _, m200 = cv2.threshold(arr, 199, 1, cv2.THRESH_BINARY)
                        cv2.add(stack_cnt, m200, dst=stack_cnt)
                reg_mask = stack_cnt >= 4

            neg_boxes = _page_neg_boxes(pg.index, negative_regions)
            norm_neg, _ = _normalize_neg_and_params(params, neg_boxes)

            coord_to_plates: dict[tuple[int, int], list[str]] = {}
            has_base_covs = pg.index in base_plate_covs
            for pname in plates_to_check:
                cov = cov_map.get(pname)
                if cov is None or cv2.minMaxLoc(cov)[1] < 40:
                    continue
                if has_base_covs:
                    at_key = (pg.index, pname, norm_neg)
                    cached_at = tile_cache.get_active_tiles(at_key)
                    if cached_at is not None:
                        coords = cached_at
                    else:
                        coords = _find_active_world_tiles(cov, pg.width_mm, pg.height_mm, reg_mask, neg_boxes)
                        tile_cache.put_active_tiles(at_key, coords)
                else:
                    coords = _find_active_world_tiles(cov, pg.width_mm, pg.height_mm, reg_mask, neg_boxes)
                for tx, ty in coords:
                    coord_to_plates.setdefault((tx, ty), []).append(pname)

            if not coord_to_plates:
                continue

            jobs_here: list[tuple[int, int, float, float, float, float, tuple, tuple]] = []
            for tx, ty in sorted(coord_to_plates.keys(), key=lambda c: (c[1], c[0])):
                tile_x0 = tx * WORLD_TILE_MM
                tile_y0 = ty * WORLD_TILE_MM
                tile_x1 = min(pg.width_mm, (tx + 1) * WORLD_TILE_MM)
                tile_y1 = min(pg.height_mm, (ty + 1) * WORLD_TILE_MM)
                if tile_x1 <= tile_x0 or tile_y1 <= tile_y0:
                    continue
                local_neg = tuple(
                    b
                    for b in norm_neg
                    if b[2] > tile_x0 - 2.0 and b[0] < tile_x1 + 2.0 and b[3] > tile_y0 - 2.0 and b[1] < tile_y1 + 2.0
                )
                raw_key = ("raw_tile", pg.index, tx, ty)
                jobs_here.append((tx, ty, tile_x0, tile_y0, tile_x1, tile_y1, local_neg, raw_key))
                total_tile_plate_steps += len(coord_to_plates[(tx, ty)])

            if jobs_here:
                page_tile_jobs.append((pg.index, jobs_here, coord_to_plates))

        if total_tile_plate_steps == 0:
            ctx.report_progress(100, 0, 0, "done")
            return []

        px_per_mm = SIM_DPI / 25.4
        collar_px = int(round(2.5 * px_per_mm))
        pad_px = max(4, int(round(max(params.gain_v_mm, params.gain_h_mm, 0.08) * 1.8 * px_per_mm)))
        reach_rx = max(2, int(math.ceil((params.gain_h_mm + 0.06) * px_per_mm)))
        reach_ry = max(2, int(math.ceil((params.gain_v_mm + 0.06) * px_per_mm)))
        # 分離可能矩形カーネル (O(Kx+Ky)) で近傍エンベロープを高速化
        reach_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (reach_rx * 2 + 1, reach_ry * 2 + 1))

        findings: list[Finding] = []
        seen_centers: list[tuple[int, str, float, float]] = []
        done_steps = 0
        ctx.report_progress(10, 0, total_tile_plate_steps, "simulate")

        for page_idx, jobs_here, coord_to_plates in page_tile_jobs:
            ctx.check_cancelled()
            pg = doc.pages[page_idx]
            neg_boxes = _page_neg_boxes(page_idx, negative_regions)
            _, params_key = _normalize_neg_and_params(params, neg_boxes)

            # 2) + 3) プロデューサー・コンシューマー パイプライン:
            #    MuPDF による未キャッシュタイル抽出と、抽出済みタイルの並列 uint8 シミュレーションを重ね合わせる
            page_base_covs = base_plate_covs.get(page_idx)
            raw_tiles_map: dict[tuple, Any] = {}
            sim_map: dict[tuple[tuple, str], PlateTileSlice | None] = {}

            if is_mupdf_spot_available() and len(jobs_here) > 1:
                sim_workers = min(6, max(1, (os.cpu_count() or 4) - 1))
                pending_futs: list[tuple[tuple[tuple, str], Any]] = []
                with cv2_single_thread_pool_guard(1):
                    with ThreadPoolExecutor(max_workers=sim_workers) as sim_pool:
                        def _submit_tile_sims(tx_s: int, ty_s: int, rt_s, lneg_s: tuple, rkey_s: tuple) -> None:
                            for pname_s in coord_to_plates[(tx_s, ty_s)]:
                                if rt_s.padded_plates.get(pname_s) is None:
                                    sim_map[(rkey_s, pname_s)] = None
                                    continue
                                skey_s = (rkey_s, pname_s, params_key, lneg_s)
                                hit_s, cached_s = tile_cache.get_sim(skey_s)
                                if hit_s:
                                    sim_map[(rkey_s, pname_s)] = cached_s
                                else:
                                    fut_s = sim_pool.submit(
                                        tile_cache.get_or_compute_sim,
                                        rkey_s, rt_s, pname_s, params, params_key, lneg_s,
                                        compute_haze=False,
                                    )
                                    pending_futs.append(((rkey_s, pname_s), fut_s))

                        for j in jobs_here:
                            ctx.check_cancelled()
                            tx_j, ty_j, x0_j, y0_j, x1_j, y1_j, lneg_j, rkey_j = j
                            rt_j = tile_cache.get_raw(rkey_j)
                            if rt_j is None:
                                rt_j = _extract_raw_rect_tile(
                                    pdf_path, page_idx, pg.width_mm, pg.height_mm,
                                    x0_j, y0_j, x1_j, y1_j, SIM_DPI, known_spots,
                                    base_plate_covs=page_base_covs,
                                )
                                tile_cache.put_raw(rkey_j, rt_j)
                            raw_tiles_map[rkey_j] = rt_j
                            _submit_tile_sims(tx_j, ty_j, rt_j, lneg_j, rkey_j)

                        for k_s, fut_s in pending_futs:
                            sim_map[k_s] = fut_s.result()
                ctx.check_cancelled()
            else:
                raw_tiles_map = _ensure_exact_raw_tiles(
                    pdf_path=pdf_path,
                    page_idx=page_idx,
                    page_w_mm=pg.width_mm,
                    page_h_mm=pg.height_mm,
                    tile_jobs=jobs_here,
                    known_spots=known_spots,
                    use_gs=use_gs,
                    tile_cache=tile_cache,
                    base_plate_covs=page_base_covs,
                )
                ctx.check_cancelled()

                sim_tasks = []
                for tx, ty, _, _, _, _, local_neg, raw_key in jobs_here:
                    rt = raw_tiles_map.get(raw_key)
                    if rt is None:
                        continue
                    for pname in coord_to_plates[(tx, ty)]:
                        sim_tasks.append((raw_key, rt, pname, params, params_key, local_neg))

                sim_map = _warm_sim_slices_parallel(tile_cache, sim_tasks, compute_haze=False)
                ctx.check_cancelled()

            # 版ごとに隣接タイル検索辞書を構築（24mm 境界をまたぐ文字を欠損なく復元するため）
            slices_by_plate: dict[str, dict[tuple[int, int], PlateTileSlice]] = {}
            for tx, ty, _, _, _, _, _, raw_key in jobs_here:
                for pname in coord_to_plates[(tx, ty)]:
                    sl = sim_map.get((raw_key, pname))
                    if sl is not None:
                        slices_by_plate.setdefault(pname, {})[(tx, ty)] = sl

            # 4) 各タイル・各版で個別文字ごとのピンポイント物理判定を並列実行
            work_items: list[tuple[int, int, float, float, float, float, str, PlateTileSlice]] = []
            for tx, ty, tile_x0, tile_y0, tile_x1, tile_y1, _, _ in jobs_here:
                for pname in coord_to_plates[(tx, ty)]:
                    ps = slices_by_plate.get(pname, {}).get((tx, ty))
                    if ps is None or cv2.minMaxLoc(ps.before)[1] < 50:
                        done_steps += 1
                        continue
                    work_items.append((tx, ty, tile_x0, tile_y0, tile_x1, tile_y1, pname, ps))

            def _eval_one_tile_plate(
                item: tuple[int, int, float, float, float, float, str, PlateTileSlice],
            ) -> list[_GlyphSimBundle]:
                tx, ty, tile_x0, tile_y0, tile_x1, tile_y1, pname, ps = item
                ctx.check_cancelled()
                nb_map = slices_by_plate.get(pname, {})
                has_l = any((tx - 1, ty + dy) in nb_map for dy in (-1, 0, 1))
                has_r = any((tx + 1, ty + dy) in nb_map for dy in (-1, 0, 1))
                has_t = any((tx + dx, ty - 1) in nb_map for dx in (-1, 0, 1))
                has_b = any((tx + dx, ty + 1) in nb_map for dx in (-1, 0, 1))
                gb_key = (page_idx, tx, ty, pname, collar_px, has_l, has_r, has_t, has_b)
                cached_gb = tile_cache.get_glyph_boxes(gb_key)
                has_local_neg = any(
                    not (bx1 <= tile_x0 - 2.5 or bx0 >= tile_x1 + 2.5 or by1 <= tile_y0 - 2.5 or by0 >= tile_y1 + 2.5)
                    for bx0, by0, bx1, by1 in neg_boxes
                )
                # キャッシュ済みで文字枠 0 件かつ白抜き領域もなければステッチ・2値化を完全スキップ
                if cached_gb is not None and not cached_gb and not has_local_neg:
                    return []

                stitched_b, stitched_a, off_x, off_y = _stitch_tile_with_collar(
                    ps, nb_map, tx, ty, collar_px
                )
                ex0 = tile_x0 - off_x / px_per_mm
                ey0 = tile_y0 - off_y / px_per_mm
                ex1 = ex0 + stitched_b.shape[1] / px_per_mm
                ey1 = ey0 + stitched_b.shape[0] / px_per_mm
                th, tw = stitched_b.shape

                # キャッシュ済み文字枠があり白抜き領域がない場合は、全画面 2値化をスキップし文字クロップ単位のみ 2値化
                lazy_crop_thresh = cached_gb is not None and not has_local_neg
                if lazy_crop_thresh:
                    before_bin = None
                    after_bin = None
                    glyph_px_boxes = cached_gb
                else:
                    _, before_bin = cv2.threshold(stitched_b, 127, 1, cv2.THRESH_BINARY)
                    _, after_bin = cv2.threshold(stitched_a, 127, 1, cv2.THRESH_BINARY)
                    if cached_gb is not None:
                        glyph_px_boxes = cached_gb
                    else:
                        glyph_px_boxes = _segment_glyph_boxes_from_raster(before_bin, ex0, ey0, px_per_mm)
                        tile_cache.put_glyph_boxes(gb_key, glyph_px_boxes)
                tile_bundles: list[_GlyphSimBundle] = []

                # ポジ文字の個別チェック
                for gx0, gy0, gx1, gy1 in glyph_px_boxes:
                    ctx.check_cancelled()
                    mm_x0 = ex0 + gx0 / px_per_mm
                    mm_y0 = ey0 + gy0 / px_per_mm
                    mm_x1 = ex0 + gx1 / px_per_mm
                    mm_y1 = ey0 + gy1 / px_per_mm
                    cx = (mm_x0 + mm_x1) * 0.5
                    cy = (mm_y0 + mm_y1) * 0.5
                    in_x = tile_x0 <= cx < tile_x1 or (tile_x1 >= pg.width_mm - 1e-3 and cx <= tile_x1 + 1e-3)
                    in_y = tile_y0 <= cy < tile_y1 or (tile_y1 >= pg.height_mm - 1e-3 and cy <= tile_y1 + 1e-3)
                    if not (in_x and in_y):
                        continue
                    if _point_in_negative_regions(page_idx, cx, cy, negative_regions):
                        continue

                    cx0_p = max(0, gx0 - pad_px)
                    cy0_p = max(0, gy0 - pad_px)
                    cx1_p = min(tw, gx1 + pad_px)
                    cy1_p = min(th, gy1 + pad_px)
                    b_sub = np.zeros((cy1_p - cy0_p, cx1_p - cx0_p), dtype=np.uint8)
                    if lazy_crop_thresh:
                        _, b_tight = cv2.threshold(stitched_b[gy0:gy1, gx0:gx1], 127, 1, cv2.THRESH_BINARY)
                        _, a_crop_bin = cv2.threshold(stitched_a[cy0_p:cy1_p, cx0_p:cx1_p], 127, 1, cv2.THRESH_BINARY)
                        b_sub[gy0 - cy0_p : gy1 - cy0_p, gx0 - cx0_p : gx1 - cx0_p] = b_tight
                        reach_mask = cv2.dilate(b_sub, reach_kernel)
                        a_sub = cv2.bitwise_and(a_crop_bin, reach_mask)
                    else:
                        assert before_bin is not None and after_bin is not None
                        b_tight = before_bin[gy0:gy1, gx0:gx1]
                        b_sub[gy0 - cy0_p : gy1 - cy0_p, gx0 - cx0_p : gx1 - cx0_p] = b_tight
                        reach_mask = cv2.dilate(b_sub, reach_kernel)
                        a_sub = cv2.bitwise_and(after_bin[cy0_p:cy1_p, cx0_p:cx1_p], reach_mask)
                    # 画素変化の向き（欠落あり／太りあり）を SIMD 判定し、不要な連結成分計算を完全スキップ
                    has_loss = cv2.countNonZero(cv2.subtract(b_sub, a_sub)) > 0
                    has_gain = cv2.countNonZero(cv2.subtract(a_sub, b_sub)) > 0
                    if not has_loss and not has_gain:
                        continue

                    orig_mm = (ex0 + cx0_p / px_per_mm, ey0 + cy0_p / px_per_mm)
                    if has_loss:
                        reasons_a, lost_pct, focus_a = _check_breakup_or_disappearance(
                            b_sub, a_sub, px_per_mm, orig_mm, negative=False
                        )
                    else:
                        reasons_a, lost_pct, focus_a = [], 0.0, None

                    if has_gain:
                        reasons_b, collapsed_holes, max_shrink_pct, total_shrink_pct, focus_b = _check_hole_collapse(
                            b_sub, a_sub, px_per_mm, orig_mm
                        )
                    else:
                        reasons_b, collapsed_holes, max_shrink_pct, total_shrink_pct, focus_b = [], 0, 0.0, 0.0, None

                    bridged_cnt = 0
                    focus_br = None
                    glyph_max_mm = max(mm_x1 - mm_x0, mm_y1 - mm_y0)
                    if has_gain and not reasons_b and glyph_max_mm >= 0.85:
                        # 先に白抜き余白縮小率 >= 28% を確認してから連結成分ブリッジ検査を呼ぶ（>90% スキップ）
                        a_tight = a_sub[gy0 - cy0_p : gy1 - cy0_p, gx0 - cx0_p : gx1 - cx0_p]
                        w_before = int(np.count_nonzero(b_tight == 0))
                        w_after = int(np.count_nonzero(a_tight == 0))
                        white_shrink_pct = (1.0 - (w_after / w_before)) * 100.0 if w_before > 0 else 0.0
                        if white_shrink_pct >= 28.0:
                            bridged_cnt, focus_br = _check_stroke_bridging(b_sub, a_sub, px_per_mm, orig_mm)
                            if bridged_cnt > 0:
                                reasons_b.append(
                                    f"画線同士の癒着・潰れ（{bridged_cnt}箇所・白抜き余白 -{white_shrink_pct:.0f}%）"
                                )
                            else:
                                focus_br = None

                    if not (reasons_a or reasons_b):
                        continue

                    gc = GlyphCandidate(
                        id=len(tile_bundles),
                        page=page_idx,
                        object_ids=[],
                        bbox=(round(mm_x0, 3), round(mm_y0, 3), round(mm_x1, 3), round(mm_y1, 3)),
                        ink_signature=((pname, 100),),
                        ring_count=1,
                        vertex_count=4,
                        fill_area_ratio=0.5,
                    )
                    tile_bundles.append(
                        _GlyphSimBundle(
                            glyph=gc,
                            negative=False,
                            eff_dpi=SIM_DPI,
                            origin_mm=orig_mm,
                            letter_before=b_sub,
                            letter_after=a_sub,
                            plate_name=pname,
                            reasons_a=reasons_a,
                            reasons_b=reasons_b,
                            focus_point=focus_a or focus_b or focus_br,
                            max_hole_shrink_pct=max_shrink_pct,
                            total_hole_shrink_pct=total_shrink_pct,
                            collapsed_holes=collapsed_holes,
                            lost_area_pct=lost_pct,
                            bridged_strokes=bridged_cnt,
                        )
                    )

                # 白抜き（ネガ）領域内の白抜き文字の個別チェック
                for bx0, by0, bx1, by1 in neg_boxes:
                    if bx1 <= ex0 or bx0 >= ex1 or by1 <= ey0 or by0 >= ey1:
                        continue
                    nx0 = max(0, int(round((bx0 - ex0) * px_per_mm)))
                    ny0 = max(0, int(round((by0 - ey0) * px_per_mm)))
                    nx1 = min(tw, int(round((bx1 - ex0) * px_per_mm)))
                    ny1 = min(th, int(round((by1 - ey0) * px_per_mm)))
                    if nx1 - nx0 < 8 or ny1 - ny0 < 8:
                        continue
                    neg_before = (1 - before_bin[ny0:ny1, nx0:nx1]).astype(np.uint8)
                    neg_after = (1 - after_bin[ny0:ny1, nx0:nx1]).astype(np.uint8)
                    neg_boxes_px = _segment_glyph_boxes_from_raster(
                        neg_before, ex0 + nx0 / px_per_mm, ey0 + ny0 / px_per_mm, px_per_mm
                    )
                    for ngx0, ngy0, ngx1, ngy1 in neg_boxes_px:
                        mm_x0 = ex0 + (nx0 + ngx0) / px_per_mm
                        mm_y0 = ey0 + (ny0 + ngy0) / px_per_mm
                        mm_x1 = ex0 + (nx0 + ngx1) / px_per_mm
                        mm_y1 = ey0 + (ny0 + ngy1) / px_per_mm
                        cx, cy = (mm_x0 + mm_x1) * 0.5, (mm_y0 + mm_y1) * 0.5
                        in_x = tile_x0 <= cx < tile_x1 or (tile_x1 >= pg.width_mm - 1e-3 and cx <= tile_x1 + 1e-3)
                        in_y = tile_y0 <= cy < tile_y1 or (tile_y1 >= pg.height_mm - 1e-3 and cy <= tile_y1 + 1e-3)
                        if not (in_x and in_y):
                            continue
                        b_sub = neg_before[ngy0:ngy1, ngx0:ngx1]
                        a_sub = neg_after[ngy0:ngy1, ngx0:ngx1]
                        if np.array_equal(b_sub, a_sub):
                            continue
                        orig_mm = (mm_x0, mm_y0)
                        reasons_a, lost_pct, focus_a = _check_breakup_or_disappearance(
                            b_sub, a_sub, px_per_mm, orig_mm, negative=True
                        )
                        if reasons_a:
                            gc = GlyphCandidate(
                                id=len(tile_bundles),
                                page=page_idx,
                                object_ids=[],
                                bbox=(round(mm_x0, 3), round(mm_y0, 3), round(mm_x1, 3), round(mm_y1, 3)),
                                ink_signature=((pname, 100),),
                                ring_count=1,
                                vertex_count=4,
                                fill_area_ratio=0.5,
                            )
                            tile_bundles.append(
                                _GlyphSimBundle(
                                    glyph=gc,
                                    negative=True,
                                    eff_dpi=SIM_DPI,
                                    origin_mm=orig_mm,
                                    letter_before=b_sub,
                                    letter_after=a_sub,
                                    plate_name=pname,
                                    reasons_a=reasons_a,
                                    reasons_b=[],
                                    focus_point=focus_a,
                                    lost_area_pct=lost_pct,
                                )
                            )
                return tile_bundles

            # OpenCV C++ 処理は GIL を解放するため、cv2_single_thread_pool_guard(1) 下での並列実行が最速
            if len(work_items) > 1:
                workers = min(6, os.cpu_count() or 4, len(work_items))
                with cv2_single_thread_pool_guard(1):
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        eval_results = list(pool.map(_eval_one_tile_plate, work_items))
            else:
                eval_results = [_eval_one_tile_plate(it) for it in work_items]

            # 決定論的な (ty, tx, pname) 順で重複除去・指摘出力
            for item, tile_bundles in zip(work_items, eval_results):
                _, _, tile_x0, tile_y0, tile_x1, tile_y1, pname, _ = item
                deduped: list[_GlyphSimBundle] = []
                for b in tile_bundles:
                    if b.negative:
                        deduped.append(b)
                        continue
                    cx = (b.glyph.bbox[0] + b.glyph.bbox[2]) * 0.5
                    cy = (b.glyph.bbox[1] + b.glyph.bbox[3]) * 0.5
                    if any(
                        sp == page_idx and sn == pname and abs(sx - cx) < 0.25 and abs(sy - cy) < 0.25
                        for sp, sn, sx, sy in seen_centers
                    ):
                        continue
                    seen_centers.append((page_idx, pname, cx, cy))
                    deduped.append(b)

                if deduped:
                    _emit_line_findings(
                        page_idx=page_idx,
                        plate_label=pname,
                        line_bbox=(tile_x0, tile_y0, tile_x1, tile_y1),
                        bundles=deduped,
                        ocr_ng_reason=None,
                        ocr_extra={},
                        severe_crushing_is_ng=True,
                        check_id=self.id,
                        findings=findings,
                    )

                done_steps += 1
                pct_done = min(98, 25 + int(round((done_steps / total_tile_plate_steps) * 73)))
                ctx.report_progress(pct_done, done_steps, total_tile_plate_steps, "simulate")

        # NG（重大）を先に、同じ重要度内はページ・上から下・左から右に並べ替え
        findings.sort(key=lambda f: (0 if f.severity == "NG" else 1, f.page, round(f.bbox[1], 1), round(f.bbox[0], 1)))
        ctx.report_progress(100, total_tile_plate_steps, total_tile_plate_steps, "done")
        return findings

    # ------------------------------------------------------------------
    # Path B: ベクターパス直接判定（pdf_path がない合成 DocumentModel 単体テスト用）
    # ------------------------------------------------------------------
    def _run_vector_check(
        self,
        *,
        doc: DocumentModel,
        ctx: CheckContext,
        params: SimParams,
        negative_regions: list[dict[str, Any]],
        target_plate_set: set[str] | None,
        ocr: OcrAdapter | None,
    ) -> list[Finding]:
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
                check_id=self.id,
                findings=findings,
            )

            pct_done = min(98, 8 + int(round(((line_idx + 1) / total_lines) * 90)))
            ctx.report_progress(pct_done, line_idx + 1, total_lines, "simulate")

        ctx.report_progress(100, total_lines, total_lines, "done")
        return findings
