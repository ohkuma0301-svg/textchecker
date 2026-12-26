"""24mm ワールドタイルの 2 層 LRU キャッシュと単版シミュレーション・カスレ表現コア。"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import os
import sys
import threading

import cv2
import numpy as np

from ..model import InkInfo
from ..render import is_white_ink_name
from .engine import compute_plate_haze, simulate_plate_coverage
from .presets import SimParams

WORLD_TILE_MM: float = 24.0
# 元データ／見当ズレ表示専用タイル DPI（深拡大: 1200dpi=1134px / 中倍率: 600dpi=567px で超高速化）
BEFORE_TILE_DPI: float = 1200.0
BEFORE_TILE_MED_DPI: float = 600.0
# 生分版タイルの固定余白（mm）。任意の太り量変更でも生分版キャッシュを破棄せず流用できる
# （段ボール等の最大 0.25mm 線幅 + 0.15mm 太り = 0.40mm に対して安全マージン込みで 0.60mm）
RAW_TILE_PAD_MM: float = 0.6
MM_TO_PT: float = 72.0 / 25.4
# PyMuPDF(CMYK/RGB) 時の 2400 dpi 最大タイル数（7×7 = 49 タイル ≒ 168mm × 168mm）
MAX_EXACT_TILES: int = 49
# Ghostscript(特色あり) 時: デスクトップは 4×4 = 16 タイル（96mm × 96mm）まで完全 2400 dpi、クラウドは 9 タイル
MAX_EXACT_TILES_GS: int = 9
MAX_EXACT_TILES_GS_DESKTOP: int = 16
# 広域〜中倍率（100%〜400%）でも微小文字が一切潰れないよう、AA4＋高解像度スーパーサンプリング上限を設定
OVERVIEW_FIXED_DPI: float = 600.0
OVERVIEW_FIXED_DPI_DESKTOP: float = 1200.0


def _is_desktop_mode() -> bool:
    return os.environ.get("TC_DESKTOP_MODE") == "1"


def _exact_tile_limit(use_gs: bool) -> int:
    if not use_gs:
        return MAX_EXACT_TILES
    return MAX_EXACT_TILES_GS_DESKTOP if _is_desktop_mode() else MAX_EXACT_TILES_GS


def _calc_overview_dpi(view_w_mm: float, view_h_mm: float, max_px: int, use_gs: bool) -> float:
    """中倍率・広域表示で文字潰れを防ぐスーパーサンプリング DPI を決定する。"""
    long_mm = max(view_w_mm, view_h_mm, 0.2)
    if _is_desktop_mode():
        cap_px = min(4200, max(int(max_px * 2), 3600))
        max_dpi = OVERVIEW_FIXED_DPI_DESKTOP
    else:
        cap_px = min(2400, max(int(max_px * 1.35), 2000)) if use_gs else min(2800, max(int(max_px * 1.5), 2200))
        max_dpi = OVERVIEW_FIXED_DPI
    return min(max_dpi, max(150.0, (cap_px * 25.4) / long_mm))


def _plate_display_rgb(inks: dict[str, InkInfo], pname: str) -> tuple[int, int, int]:
    info = inks.get(pname)
    if info is not None:
        return info.display_rgb
    if is_white_ink_name(pname):
        return (255, 255, 255)
    return (160, 160, 160)


def _normalize_neg_and_params(
    sim_params: SimParams,
    neg_boxes: list[tuple[float, float, float, float]],
) -> tuple[tuple[tuple[float, float, float, float], ...], tuple]:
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
    return norm_neg, params_key


@dataclass
class PlateTileSlice:
    """1タイル・1版分のシミュレーション結果（すべて uint8 2D 配列）。`haze` はプレビュー時に遅延計算可。"""

    before: np.ndarray           # 0..255 元の網%
    after: np.ndarray            # 0..255 シミュレート後の網%
    haze: np.ndarray | None      # 0..255 カスレ強度（None = 未計算）
    neg_haze: np.ndarray         # 0/1 白抜きカスレフラグ（空 (0,0) = 全画素非ネガ）


_EMPTY_U8 = np.empty((0, 0), dtype=np.uint8)
_EMPTY_U8.setflags(write=False)


@dataclass
class RawMultiPlateTile:
    """1タイル分の生分版結果（印刷条件に依存しない第1層キャッシュ用）。"""

    height: int
    width: int
    dpi: float
    pad_box: tuple[float, float, float, float]  # (px0, py0, px1, py1) in mm
    crop_box: tuple[int, int, int, int]         # (tx0, ty0, tx1, ty1) inside padded_plates
    padded_plates: dict[str, np.ndarray | None]
    before_crops: dict[str, np.ndarray | None]
    extracted_plates: frozenset[str] | None = None  # None = 全版抽出済み


def _compute_single_plate_sim_slice_impl(
    raw_tile: RawMultiPlateTile,
    pname: str,
    sim_params: SimParams,
    neg_boxes: tuple[tuple[float, float, float, float], ...],
    *,
    compute_haze: bool = True,
) -> PlateTileSlice | None:
    """生分版タイルの 1 版だけに対して uint8 高速物理シミュレーションを実行する。"""
    cov_u8 = raw_tile.padded_plates.get(pname)
    if cov_u8 is None:
        return None

    h_px, w_px = cov_u8.shape
    px0, py0, px1, py1 = raw_tile.pad_box
    tx0, ty0, tx1, ty1 = raw_tile.crop_box
    span_x = max(px1 - px0, 1e-6)
    span_y = max(py1 - py0, 1e-6)

    local_neg_rects: list[tuple[int, int, int, int]] = []
    if neg_boxes:
        for bx0, by0, bx1, by1 in neg_boxes:
            if bx1 <= px0 or bx0 >= px1 or by1 <= py0 or by0 >= py1:
                continue
            ix0 = max(0, int(round(((bx0 - px0) / span_x) * w_px)))
            iy0 = max(0, int(round(((by0 - py0) / span_y) * h_px)))
            ix1 = min(w_px, int(round(((bx1 - px0) / span_x) * w_px)))
            iy1 = min(h_px, int(round(((by1 - py0) / span_y) * h_px)))
            if ix1 - ix0 >= 4 and iy1 - iy0 >= 4:
                local_neg_rects.append((ix0, iy0, ix1, iy1))

    res = simulate_plate_coverage(
        cov_u8, sim_params, dpi=raw_tile.dpi, negative=False, compute_diff=False, compute_haze=compute_haze
    )
    if local_neg_rects:
        neg_haze_full = np.zeros((h_px, w_px), dtype=np.uint8)
        for ix0, iy0, ix1, iy1 in local_neg_rects:
            sub_res = simulate_plate_coverage(
                cov_u8[iy0:iy1, ix0:ix1],
                sim_params,
                dpi=raw_tile.dpi,
                negative=True,
                compute_diff=False,
                compute_haze=compute_haze,
            )
            res.after[iy0:iy1, ix0:ix1] = sub_res.after
            if compute_haze:
                res.haze[iy0:iy1, ix0:ix1] = sub_res.haze
            neg_haze_full[iy0:iy1, ix0:ix1] = 1
        neg_haze_crop = np.ascontiguousarray(neg_haze_full[ty0:ty1, tx0:tx1])
    else:
        neg_haze_crop = _EMPTY_U8

    b_crop = res.before[ty0:ty1, tx0:tx1]
    a_crop = res.after[ty0:ty1, tx0:tx1]
    if cv2.minMaxLoc(b_crop)[1] == 0 and cv2.minMaxLoc(a_crop)[1] == 0:
        return None

    # b_crop は不変キャッシュ raw_tile.padded_plates のゼロコピー view として保持
    # a_crop / haze_crop は余白込み配列への参照を保持して 2400dpi の巨大 memcpy を完全回避
    return PlateTileSlice(
        before=b_crop,
        after=a_crop,
        haze=res.haze[ty0:ty1, tx0:tx1] if compute_haze else None,
        neg_haze=neg_haze_crop,
    )


def _compute_single_plate_sim_slice(
    raw_tile: RawMultiPlateTile,
    pname: str,
    sim_params: SimParams,
    neg_boxes: tuple[tuple[float, float, float, float], ...],
) -> PlateTileSlice | None:
    """生分版タイルの 1 版シミュレーション（4 引数シグネチャ後方互換ラッパー）。"""
    return _compute_single_plate_sim_slice_impl(raw_tile, pname, sim_params, neg_boxes, compute_haze=True)


def _ensure_slice_haze(
    raw_tile: RawMultiPlateTile,
    pname: str,
    ps: PlateTileSlice,
    sim_params: SimParams,
    neg_boxes: tuple[tuple[float, float, float, float], ...],
) -> np.ndarray:
    """`PlateTileSlice.haze` が未計算（None）のときだけ境界カスレ帯を遅延計算してキャッシュに書き戻す。"""
    if ps.haze is not None:
        return ps.haze
    cov_u8 = raw_tile.padded_plates.get(pname)
    if cov_u8 is None:
        haze_crop = np.zeros_like(ps.after, dtype=np.uint8)
        ps.haze = haze_crop
        return haze_crop

    h_px, w_px = cov_u8.shape
    px0, py0, px1, py1 = raw_tile.pad_box
    tx0, ty0, tx1, ty1 = raw_tile.crop_box
    span_x = max(px1 - px0, 1e-6)
    span_y = max(py1 - py0, 1e-6)

    haze_full = compute_plate_haze(cov_u8, sim_params, dpi=raw_tile.dpi, negative=False)
    for bx0, by0, bx1, by1 in neg_boxes:
        if bx1 <= px0 or bx0 >= px1 or by1 <= py0 or by0 >= py1:
            continue
        ix0 = max(0, int(round(((bx0 - px0) / span_x) * w_px)))
        iy0 = max(0, int(round(((by0 - py0) / span_y) * h_px)))
        ix1 = min(w_px, int(round(((bx1 - px0) / span_x) * w_px)))
        iy1 = min(h_px, int(round(((by1 - py0) / span_y) * h_px)))
        if ix1 - ix0 >= 4 and iy1 - iy0 >= 4:
            haze_full[iy0:iy1, ix0:ix1] = compute_plate_haze(
                cov_u8[iy0:iy1, ix0:ix1], sim_params, dpi=raw_tile.dpi, negative=True
            )
    ps.haze = haze_full[ty0:ty1, tx0:tx1].copy()
    return ps.haze


def _apply_haze_to_coverage_u8(
    after_u8: np.ndarray,
    haze_u8: np.ndarray,
    neg_haze_u8: np.ndarray,
    world_origin_px: tuple[int, int],
) -> np.ndarray:
    """境界カスレ帯（1.0x〜1.45x）にワールド座標固定の強い白抜け途切れ・掠れ表現を uint8 のまま高速適用する。"""
    _, max_haze, _, _ = cv2.minMaxLoc(haze_u8)
    if max_haze < 20:
        return after_u8

    ys, xs = np.nonzero(haze_u8 >= 20)
    if ys.size == 0:
        return after_u8

    out = after_u8.copy()
    ox, oy = world_origin_px
    wx = xs.astype(np.int64) + int(ox)
    wy = ys.astype(np.int64) + int(oy)
    mx = wx // 11
    my = wy // 11
    bx = wx // 4
    by = wy // 4
    macro_hash = ((mx * 2654435761) ^ (my * 2246822519)) & 0xFF
    coarse_hash = ((bx * 73856093) ^ (by * 19349663)) & 0xFF
    fine_hash = ((wx * 83492791) ^ (wy * 49979687)) & 0xFF

    hz_vals = haze_u8[ys, xs].astype(np.float32)
    aft_vals = after_u8[ys, xs].astype(np.float32)
    if neg_haze_u8.size == 0:
        mh = macro_hash
        ch = coarse_hash
        fh = fine_hash
        keep_scale = np.zeros(ch.shape, dtype=np.float32)
        keep_patch = mh < 112
        keep_scale[keep_patch & (ch < 125) & (fh < 180)] = 0.28
        keep_scale[keep_patch & (ch < 62) & (fh < 130)] = 0.64
        out[ys, xs] = np.clip(aft_vals + hz_vals * keep_scale, 0.0, 255.0).astype(np.uint8)
        return out
    is_neg = neg_haze_u8[ys, xs] > 0

    pos_idx = ~is_neg
    if np.any(pos_idx):
        mh = macro_hash[pos_idx]
        ch = coarse_hash[pos_idx]
        fh = fine_hash[pos_idx]
        # 基準未達 (0.65x〜1.0x) の未太り細線: 大半は紙白へ抜け落ち、元の細線幅の内側に不安定な掠れ片だけ残る
        keep_scale = np.zeros(ch.shape, dtype=np.float32)
        keep_patch = mh < 112
        keep_scale[keep_patch & (ch < 125) & (fh < 180)] = 0.28
        keep_scale[keep_patch & (ch < 62) & (fh < 130)] = 0.64
        new_pos = np.clip(aft_vals[pos_idx] + hz_vals[pos_idx] * keep_scale, 0.0, 255.0).astype(np.uint8)
        out[ys[pos_idx], xs[pos_idx]] = new_pos

    if np.any(is_neg):
        # 白抜き基準未達 (0.65x〜1.0x): 大半がインキで埋まり、ごく一部のピンホール状白抜けだけ残る
        pinhole = is_neg & (macro_hash < 92) & (coarse_hash < 110)
        if np.any(pinhole):
            new_neg = np.clip(aft_vals[pinhole] - hz_vals[pinhole] * 0.72, 0.0, 255.0).astype(np.uint8)
            out[ys[pinhole], xs[pinhole]] = new_neg

    return out


def _apply_haze_to_coverage(
    after_u8: np.ndarray,
    haze_u8: np.ndarray,
    neg_haze_u8: np.ndarray,
    world_origin_px: tuple[int, int],
) -> np.ndarray:
    """境界カスレ帯（1.0x〜1.45x）にワールド座標固定の強い白抜け途切れ・掠れ表現を適用した 0..1 網%を返す。"""
    return _apply_haze_to_coverage_u8(after_u8, haze_u8, neg_haze_u8, world_origin_px).astype(np.float32) * (1.0 / 255.0)


class SimTileCache:
    """2層 LRU キャッシュ（第1層: 生分版タイル / 第2層: 版・条件別シミュレーション結果）。"""

    def __init__(self, max_tiles: int | None = None) -> None:
        desktop = _is_desktop_mode()
        if max_tiles is None:
            max_tiles = 120 if desktop else 32
        self._max_raw = max(8, max_tiles)
        self._max_sim = max(32, self._max_raw * 6)
        self._raw_cache: OrderedDict[tuple, RawMultiPlateTile] = OrderedDict()
        self._sim_cache: OrderedDict[tuple, PlateTileSlice | None] = OrderedDict()
        self._layer_png_cache: OrderedDict[tuple, bytes] = OrderedDict()
        self._max_layer_png = 400 if desktop else 160
        self._active_tiles_cache: dict[tuple, list[tuple[int, int]]] = {}
        self._glyph_boxes_cache: OrderedDict[tuple, list[tuple[int, int, int, int]]] = OrderedDict()
        self._glyph_meta_cache: OrderedDict[tuple, dict] = OrderedDict()
        self._lock = threading.Lock()

    def clear(self) -> None:
        """ジョブ破棄時に保持中の全配列参照を即時解放する。"""
        with self._lock:
            self._raw_cache.clear()
            self._sim_cache.clear()
            self._layer_png_cache.clear()
            self._active_tiles_cache.clear()
            self._glyph_boxes_cache.clear()
            self._glyph_meta_cache.clear()

    def invalidate_tiles(self, page_idx: int, coords: list[tuple[int, int]]) -> None:
        """手動再計算時に指定ページ・タイル座標群のキャッシュをピンポイント破棄する。"""
        if not coords:
            return
        coord_set = {(int(tx), int(ty)) for tx, ty in coords}
        with self._lock:
            for tx, ty in coord_set:
                self._raw_cache.pop(("raw_tile", page_idx, tx, ty), None)
                self._raw_cache.pop(("before_tile", page_idx, tx, ty), None)
                self._raw_cache.pop(("before_tile_600", page_idx, tx, ty), None)
            raw_keys_to_drop = {("raw_tile", page_idx, tx, ty) for tx, ty in coord_set}
            drop_sim = [k for k in self._sim_cache if k and k[0] in raw_keys_to_drop]
            for k in drop_sim:
                self._sim_cache.pop(k, None)
            drop_png = [
                k
                for k in self._layer_png_cache
                if len(k) >= 3 and k[0] == page_idx and (k[1], k[2]) in coord_set
            ]
            for k in drop_png:
                self._layer_png_cache.pop(k, None)

    def get_layer_png(self, key: tuple) -> bytes | None:
        with self._lock:
            val = self._layer_png_cache.get(key)
            if val is not None:
                self._layer_png_cache.move_to_end(key)
            return val

    def put_layer_png(self, key: tuple, val: bytes) -> None:
        with self._lock:
            self._layer_png_cache[key] = val
            self._layer_png_cache.move_to_end(key)
            while len(self._layer_png_cache) > self._max_layer_png:
                self._layer_png_cache.popitem(last=False)

    def get_active_tiles(self, key: tuple) -> list[tuple[int, int]] | None:
        with self._lock:
            val = self._active_tiles_cache.get(key)
            return list(val) if val is not None else None

    def put_active_tiles(self, key: tuple, coords: list[tuple[int, int]]) -> None:
        with self._lock:
            self._active_tiles_cache[key] = list(coords)

    def get_glyph_boxes(self, key: tuple) -> list[tuple[int, int, int, int]] | None:
        with self._lock:
            val = self._glyph_boxes_cache.get(key)
            if val is not None:
                self._glyph_boxes_cache.move_to_end(key)
                return list(val)
            return None

    def put_glyph_boxes(self, key: tuple, boxes: list[tuple[int, int, int, int]]) -> None:
        with self._lock:
            self._glyph_boxes_cache[key] = list(boxes)
            self._glyph_boxes_cache.move_to_end(key)
            while len(self._glyph_boxes_cache) > 256:
                self._glyph_boxes_cache.popitem(last=False)

    def get_glyph_meta(self, key: tuple) -> dict | None:
        with self._lock:
            val = self._glyph_meta_cache.get(key)
            if val is not None:
                self._glyph_meta_cache.move_to_end(key)
            return val

    def put_glyph_meta(self, key: tuple, meta: dict) -> None:
        with self._lock:
            self._glyph_meta_cache[key] = meta
            self._glyph_meta_cache.move_to_end(key)
            while len(self._glyph_meta_cache) > 2048:
                self._glyph_meta_cache.popitem(last=False)

    def get_raw(self, key: tuple) -> RawMultiPlateTile | None:
        with self._lock:
            cached = self._raw_cache.get(key)
            if cached is not None:
                self._raw_cache.move_to_end(key)
            return cached

    def put_raw(self, key: tuple, val: RawMultiPlateTile) -> None:
        with self._lock:
            self._raw_cache[key] = val
            self._raw_cache.move_to_end(key)
            while len(self._raw_cache) > self._max_raw:
                self._raw_cache.popitem(last=False)

    def get_or_compute_raw(self, key: tuple, compute_fn) -> RawMultiPlateTile:
        cached = self.get_raw(key)
        if cached is not None:
            return cached
        val = compute_fn()
        self.put_raw(key, val)
        return val

    def get_sim(self, key: tuple) -> tuple[bool, PlateTileSlice | None]:
        with self._lock:
            if key in self._sim_cache:
                self._sim_cache.move_to_end(key)
                return True, self._sim_cache[key]
            return False, None

    def put_sim(self, key: tuple, val: PlateTileSlice | None) -> None:
        with self._lock:
            self._sim_cache[key] = val
            self._sim_cache.move_to_end(key)
            while len(self._sim_cache) > self._max_sim:
                self._sim_cache.popitem(last=False)

    def get_or_compute_sim(
        self,
        raw_key: tuple,
        raw_tile: RawMultiPlateTile,
        pname: str,
        sim_params: SimParams,
        params_key: tuple,
        local_neg: tuple[tuple[float, float, float, float], ...],
        *,
        compute_haze: bool = True,
    ) -> PlateTileSlice | None:
        sim_key = (raw_key, pname, params_key, local_neg)
        hit, cached = self.get_sim(sim_key)
        if hit:
            if cached is not None and compute_haze and cached.haze is None:
                _ensure_slice_haze(raw_tile, pname, cached, sim_params, local_neg)
            return cached
        if compute_haze:
            tr_mod = sys.modules.get("app.sim.tile_renderer")
            sim_fn = getattr(tr_mod, "_compute_single_plate_sim_slice", _compute_single_plate_sim_slice)
            val = sim_fn(raw_tile, pname, sim_params, local_neg)
        else:
            val = _compute_single_plate_sim_slice_impl(raw_tile, pname, sim_params, local_neg, compute_haze=False)
        self.put_sim(sim_key, val)
        return val
