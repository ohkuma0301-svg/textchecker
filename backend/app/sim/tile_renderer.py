"""ズーム倍率に依存しない固定 2400 dpi ワールドグリッド・タイルシミュレーター。

従来の「表示範囲サイズに合わせてシミュレーション DPI を可変にする方式」では、
ズームアウト時に DPI が低下して最小再現線幅カーネルが丸められ、
倍率を変えるたびに欠落・潰れ表現が変化する問題があった。

本モジュールはページを固定ワールド座標グリッド（24mm × 24mm タイル）に分割し、
常に一定解像度（2400 dpi）で物理シミュレーションを実行・キャッシュした上で、
要求された表示領域と出力サイズ（max_px）へ高品質リサンプリング（INTER_AREA）する。
これにより、どの拡大・縮小率でも欠落・潰れ表現が 100% 一致する。
"""

from __future__ import annotations

from collections import OrderedDict
import math
import os
from pathlib import Path
import threading
from typing import Literal

import cv2
import numpy as np
import pymupdf

from .engine import SIM_DPI, simulate_mask
from .presets import SimParams

WORLD_TILE_MM: float = 24.0
MM_TO_PT: float = 72.0 / 25.4
# 2400 dpi タイルで直接処理する最大タイル数（例: 7×7 = 49 タイル ≒ 168mm × 168mm まで完全 2400 dpi）
MAX_EXACT_TILES: int = 49
# 広域俯瞰（> 49 タイル、例: 1139×775mm 全体表示）時の固定概略 DPI
OVERVIEW_FIXED_DPI: float = 600.0

# 1バイト状態コード（after / diff の両モードを同一キャッシュから瞬時生成）
STATE_PAPER = 0          # before=0, after=0
STATE_KEPT = 1           # before=1, after=1 (安定)
STATE_DROPOUT = 2        # before=1, after=0 (欠落 = 青)
STATE_FILL_IN = 3        # before=0, after=1 (潰れ・太り = 赤)
STATE_HAZE_POS = 4       # before=1, after=1, haze=1 (ポジ境界カスレ)
STATE_HAZE_NEG = 5       # before=0, after=0, haze=1 (白抜き境界カスレ)


def _pack_states(
    before: np.ndarray,
    after: np.ndarray,
    haze: np.ndarray,
    negative_mask: np.ndarray | None = None,
) -> np.ndarray:
    state = np.zeros(before.shape, dtype=np.uint8)
    kept = (before > 0) & (after > 0)
    dropout = (before > 0) & (after == 0)
    fill_in = (before == 0) & (after > 0)
    state[kept] = STATE_KEPT
    state[dropout] = STATE_DROPOUT
    state[fill_in] = STATE_FILL_IN
    if np.any(haze):
        if negative_mask is None:
            state[kept & (haze > 0)] = STATE_HAZE_POS
        else:
            state[kept & (haze > 0) & (~negative_mask)] = STATE_HAZE_POS
            state[(before == 0) & (after == 0) & (haze > 0) & negative_mask] = STATE_HAZE_NEG
    return state


def _colorize_packed_state(
    state: np.ndarray,
    mode: Literal["after", "diff"],
    world_origin_px: tuple[int, int],
) -> np.ndarray:
    """パック済み状態マップから印刷シミュレーション(after) または差分(diff) RGB画像を生成する。"""
    h, w = state.shape
    out = np.empty((h, w, 3), dtype=np.uint8)

    if mode == "diff":
        out[:, :] = (252, 252, 254)
        out[state == STATE_KEPT] = (35, 38, 46)
        out[state == STATE_HAZE_POS] = (96, 165, 250)  # 水色: カスレ危険域
        out[state == STATE_DROPOUT] = (37, 99, 235)    # 青: 欠落
        out[state == STATE_FILL_IN] = (239, 68, 68)    # 赤: 潰れ・太り
        return out

    # mode == "after"
    ink_rgb = (20, 22, 28)
    paper_rgb = (255, 255, 255)
    out[:, :] = paper_rgb
    ink_pixels = (state == STATE_KEPT) | (state == STATE_FILL_IN) | (state == STATE_HAZE_POS)
    out[ink_pixels] = ink_rgb

    has_haze_pos = np.any(state == STATE_HAZE_POS)
    has_haze_neg = np.any(state == STATE_HAZE_NEG)
    if has_haze_pos or has_haze_neg:
        ox, oy = world_origin_px
        yy = np.arange(oy, oy + h, dtype=np.int64)[:, None]
        xx = np.arange(ox, ox + w, dtype=np.int64)[None, :]
        # ワールド座標固定のマルチスケール途切れパターン（ベタ潰れと一目で区別できる強いカスレ表現）
        bx = xx // 3
        by = yy // 3
        coarse_hash = ((bx * 73856093) ^ (by * 19349663)) & 0xFF
        fine_hash = ((xx * 83492791) ^ (yy * 49979687)) & 0xFF

        if has_haze_pos:
            target = state == STATE_HAZE_POS
            pale_ink = tuple(int(ink_rgb[c] * 0.32 + paper_rgb[c] * 0.68) for c in range(3))
            mid_ink = tuple(int(ink_rgb[c] * 0.62 + paper_rgb[c] * 0.38) for c in range(3))
            out[target] = paper_rgb
            out[target & (coarse_hash < 92) & (fine_hash < 165)] = pale_ink
            out[target & (coarse_hash < 42) & (fine_hash < 110)] = mid_ink
        if has_haze_neg:
            target = state == STATE_HAZE_NEG
            clog_ink = tuple(int(ink_rgb[c] * 0.72 + paper_rgb[c] * 0.28) for c in range(3))
            out[target & (coarse_hash < 155)] = clog_ink

    return out


def _simulate_rect_packed(
    pdf_path: Path,
    page_idx: int,
    page_w_mm: float,
    page_h_mm: float,
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
    sim_params: SimParams,
    neg_boxes: tuple[tuple[float, float, float, float], ...],
    dpi: float,
) -> np.ndarray:
    """指定矩形 [rx0, ry0, rx1, ry1] を固定 DPI でレンダリング＆物理シミュレートし、パック済み状態配列を返す。"""
    pad_mm = min(1.5, max(0.30, max(sim_params.gain_v_mm, sim_params.gain_h_mm) * 2.5 + 0.18))
    px0 = max(0.0, rx0 - pad_mm)
    py0 = max(0.0, ry0 - pad_mm)
    px1 = min(page_w_mm, rx1 + pad_mm)
    py1 = min(page_h_mm, ry1 + pad_mm)

    clip_pad = pymupdf.Rect(px0 * MM_TO_PT, py0 * MM_TO_PT, px1 * MM_TO_PT, py1 * MM_TO_PT)
    with pymupdf.open(pdf_path) as src:
        pix = src[page_idx].get_pixmap(clip=clip_pad, dpi=int(round(dpi)), alpha=False)
        rgb_full = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n > 3:
            rgb_full = rgb_full[:, :, :3]

    gray = cv2.cvtColor(rgb_full, cv2.COLOR_RGB2GRAY)
    ink_mask = (gray < 215).astype(np.uint8)
    h_px, w_px = ink_mask.shape

    span_x = max(px1 - px0, 1e-6)
    span_y = max(py1 - py0, 1e-6)
    tx0 = max(0, min(w_px - 1, int(round(((rx0 - px0) / span_x) * w_px))))
    ty0 = max(0, min(h_px - 1, int(round(((ry0 - py0) / span_y) * h_px))))
    tx1 = max(tx0 + 1, min(w_px, int(round(((rx1 - px0) / span_x) * w_px))))
    ty1 = max(ty0 + 1, min(h_px, int(round(((ry1 - py0) / span_y) * h_px))))

    # 高速化: 全面白紙 or 全面ベタのタイルは物理シミュレーションで不変なので即座に返す
    min_v = int(ink_mask.min())
    max_v = int(ink_mask.max())
    if min_v == max_v:
        val = STATE_KEPT if min_v > 0 else STATE_PAPER
        return np.full((ty1 - ty0, tx1 - tx0), val, dtype=np.uint8)

    res = simulate_mask(ink_mask, sim_params, dpi=dpi, negative=False)
    neg_mask: np.ndarray | None = None

    if neg_boxes:
        for bx0, by0, bx1, by1 in neg_boxes:
            if bx1 <= px0 or bx0 >= px1 or by1 <= py0 or by0 >= py1:
                continue
            ix0 = max(0, int(round(((bx0 - px0) / span_x) * w_px)))
            iy0 = max(0, int(round(((by0 - py0) / span_y) * h_px)))
            ix1 = min(w_px, int(round(((bx1 - px0) / span_x) * w_px)))
            iy1 = min(h_px, int(round(((by1 - py0) / span_y) * h_px)))
            if ix1 - ix0 >= 4 and iy1 - iy0 >= 4:
                if neg_mask is None:
                    neg_mask = np.zeros((h_px, w_px), dtype=bool)
                neg_mask[iy0:iy1, ix0:ix1] = True
                sub_res = simulate_mask(ink_mask[iy0:iy1, ix0:ix1], sim_params, dpi=dpi, negative=True)
                res.after[iy0:iy1, ix0:ix1] = sub_res.after
                res.haze[iy0:iy1, ix0:ix1] = sub_res.haze

    packed = _pack_states(res.before, res.after, res.haze, neg_mask)
    return packed[ty0:ty1, tx0:tx1].copy()


class SimTileCache:
    """ジョブ単位の 2400 dpi 固定ワールドタイル LRU キャッシュ。"""

    def __init__(self, max_tiles: int | None = None) -> None:
        if max_tiles is None:
            # デスクトップ版は 48 タイル（約 240MB 上限）、クラウド無料枠は 12 タイル
            max_tiles = 48 if os.environ.get("TC_DESKTOP_MODE") == "1" else 12
        self._max_tiles = max(4, max_tiles)
        self._cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    def get_or_compute(
        self,
        key: tuple,
        compute_fn,
    ) -> np.ndarray:
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
        val = compute_fn()
        with self._lock:
            self._cache[key] = val
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_tiles:
                self._cache.popitem(last=False)
        return val


def render_viewport_sim(
    *,
    pdf_path: Path,
    page_idx: int,
    page_w_mm: float,
    page_h_mm: float,
    cx0: float,
    cy0: float,
    cx1: float,
    cy1: float,
    mode: Literal["after", "diff"],
    sim_params: SimParams,
    neg_boxes: list[tuple[float, float, float, float]],
    max_px: int,
    tile_cache: SimTileCache,
) -> tuple[np.ndarray, float, bool]:
    """ズーム倍率に依存しない固定 2400 dpi タイル合成でシミュレーション RGB 画像を生成する。

    Returns:
        (rgb_image, used_dpi, is_overview)
    """
    view_w_mm = max(cx1 - cx0, 0.2)
    view_h_mm = max(cy1 - cy0, 0.2)
    if view_w_mm >= view_h_mm:
        out_w = max_px
        out_h = max(1, int(round(max_px * (view_h_mm / view_w_mm))))
    else:
        out_h = max_px
        out_w = max(1, int(round(max_px * (view_w_mm / view_h_mm))))

    norm_neg = tuple(
        sorted(
            (
                round(min(b[0], b[2]), 3),
                round(min(b[1], b[3]), 3),
                round(max(b[0], b[2]), 3),
                round(max(b[1], b[3]), 3),
            )
            for b in neg_boxes
        )
    )
    params_key = (
        round(sim_params.min_line_v_mm, 4),
        round(sim_params.min_line_h_mm, 4),
        round(sim_params.min_knockout_v_mm, 4),
        round(sim_params.min_knockout_h_mm, 4),
        round(sim_params.gain_v_mm, 4),
        round(sim_params.gain_h_mm, 4),
        round(sim_params.bleed_strength, 4),
    )

    tx_start = max(0, int(math.floor(cx0 / WORLD_TILE_MM)))
    ty_start = max(0, int(math.floor(cy0 / WORLD_TILE_MM)))
    tx_end = int(math.floor(max(cx1 - 1e-6, cx0) / WORLD_TILE_MM))
    ty_end = int(math.floor(max(cy1 - 1e-6, cy0) / WORLD_TILE_MM))
    num_tiles = (tx_end - tx_start + 1) * (ty_end - ty_start + 1)

    # 広域俯瞰（> 49 タイル、例: 1139mm 全体表示）のみ固定 600 dpi の軽量概略表示へフォールバック
    if num_tiles > MAX_EXACT_TILES:
        long_mm = max(view_w_mm, view_h_mm)
        overview_dpi = min(OVERVIEW_FIXED_DPI, max(150.0, (max_px * 25.4) / long_mm))
        packed = _simulate_rect_packed(
            pdf_path,
            page_idx,
            page_w_mm,
            page_h_mm,
            cx0,
            cy0,
            cx1,
            cy1,
            sim_params,
            norm_neg,
            dpi=overview_dpi,
        )
        px_per_mm = overview_dpi / 25.4
        rgb = _colorize_packed_state(
            packed,
            mode,
            world_origin_px=(int(round(cx0 * px_per_mm)), int(round(cy0 * px_per_mm))),
        )
        if rgb.shape[1] != out_w or rgb.shape[0] != out_h:
            interp = cv2.INTER_AREA if out_w < rgb.shape[1] else cv2.INTER_LINEAR
            rgb = cv2.resize(rgb, (out_w, out_h), interpolation=interp)
        return rgb, overview_dpi, True

    # 通常〜超拡大（<= 49 タイル ≒ 168mm × 168mm 以内）: 常に完全固定 2400 dpi ワールドタイルで計算
    out_canvas = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
    px_per_mm = SIM_DPI / 25.4

    for ty in range(ty_start, ty_end + 1):
        tile_y0 = ty * WORLD_TILE_MM
        tile_y1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)
        if tile_y1 <= tile_y0:
            continue
        for tx in range(tx_start, tx_end + 1):
            tile_x0 = tx * WORLD_TILE_MM
            tile_x1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
            if tile_x1 <= tile_x0:
                continue

            # このタイルに重なる白抜き枠だけをキャッシュキーに含める（無関係な白抜き枠変更でキャッシュ無効化しない）
            local_neg = tuple(
                b
                for b in norm_neg
                if b[2] > tile_x0 - 2.0 and b[0] < tile_x1 + 2.0 and b[3] > tile_y0 - 2.0 and b[1] < tile_y1 + 2.0
            )
            cache_key = (page_idx, tx, ty, params_key, local_neg)
            packed_tile = tile_cache.get_or_compute(
                cache_key,
                lambda _x0=tile_x0, _y0=tile_y0, _x1=tile_x1, _y1=tile_y1, _neg=local_neg: _simulate_rect_packed(
                    pdf_path,
                    page_idx,
                    page_w_mm,
                    page_h_mm,
                    _x0,
                    _y0,
                    _x1,
                    _y1,
                    sim_params,
                    _neg,
                    dpi=SIM_DPI,
                ),
            )

            # 表示領域 [cx0, cy0, cx1, cy1] との交差範囲を算出
            ix0 = max(cx0, tile_x0)
            iy0 = max(cy0, tile_y0)
            ix1 = min(cx1, tile_x1)
            iy1 = min(cy1, tile_y1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue

            th, tw = packed_tile.shape
            tile_w_mm = max(tile_x1 - tile_x0, 1e-6)
            tile_h_mm = max(tile_y1 - tile_y0, 1e-6)

            sx0 = max(0, min(tw - 1, int(round(((ix0 - tile_x0) / tile_w_mm) * tw))))
            sy0 = max(0, min(th - 1, int(round(((iy0 - tile_y0) / tile_h_mm) * th))))
            sx1 = max(sx0 + 1, min(tw, int(round(((ix1 - tile_x0) / tile_w_mm) * tw))))
            sy1 = max(sy0 + 1, min(th, int(round(((iy1 - tile_y0) / tile_h_mm) * th))))

            dx0 = max(0, min(out_w - 1, int(round(((ix0 - cx0) / view_w_mm) * out_w))))
            dy0 = max(0, min(out_h - 1, int(round(((iy0 - cy0) / view_h_mm) * out_h))))
            dx1 = max(dx0 + 1, min(out_w, int(round(((ix1 - cx0) / view_w_mm) * out_w))))
            dy1 = max(dy0 + 1, min(out_h, int(round(((iy1 - cy0) / view_h_mm) * out_h))))

            sub_state = packed_tile[sy0:sy1, sx0:sx1]
            world_ox = int(round(tile_x0 * px_per_mm)) + sx0
            world_oy = int(round(tile_y0 * px_per_mm)) + sy0
            sub_rgb = _colorize_packed_state(sub_state, mode, world_origin_px=(world_ox, world_oy))

            dst_w = dx1 - dx0
            dst_h = dy1 - dy0
            if sub_rgb.shape[1] != dst_w or sub_rgb.shape[0] != dst_h:
                interp = cv2.INTER_AREA if dst_w < sub_rgb.shape[1] else cv2.INTER_LINEAR
                sub_rgb = cv2.resize(sub_rgb, (dst_w, dst_h), interpolation=interp)

            out_canvas[dy0:dy1, dx0:dx1] = sub_rgb

    return out_canvas, SIM_DPI, False
