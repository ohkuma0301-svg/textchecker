"""事前分版済みフルページ画像からの広域シミュレート版／差分／透過差分マーク生成。"""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Literal

import cv2
import numpy as np

from ..model import PROCESS_INKS, InkInfo
from ..render import (
    encode_empty_diff_marks_png,
    encode_fast_png,
    encode_single_plate_png,
    make_plate_lut,
)
from .engine import simulate_plate_coverage
from .presets import SimParams
from .tile_cache import (
    PlateTileSlice,
    _apply_haze_to_coverage_u8,
    _normalize_neg_and_params,
    _plate_display_rgb,
)
from .tile_composite import (
    _composite_diff_bg_rgb,
    _downsample_mask_preserve_any,
    build_diff_marks_png,
)


def _scale_dims_to_max_px(h: int, w: int, max_px: int) -> tuple[int, int]:
    long_side = max(h, w)
    if max_px > 0 and long_side > max_px:
        scale = max_px / float(long_side)
        return max(4, int(round(h * scale))), max(4, int(round(w * scale)))
    return h, w


def _get_or_sim_base_plate(
    pname: str,
    cov_u8: np.ndarray,
    base_dpi: float,
    page_w_mm: float,
    page_h_mm: float,
    sim_params: SimParams,
    neg_boxes: list[tuple[float, float, float, float]],
    *,
    sim_slice_cache: OrderedDict[tuple, PlateTileSlice] | None = None,
    sim_slice_lock: threading.Lock | None = None,
    page_idx: int = 0,
) -> PlateTileSlice:
    """フルページ事前分版1版のシミュレーション結果をキャッシュ付きで取得する（Color/Mono/Diff で完全共有）。"""
    h_px, w_px = cov_u8.shape
    norm_neg, params_key = _normalize_neg_and_params(sim_params, neg_boxes)
    cache_key = (page_idx, pname, params_key, norm_neg, w_px, h_px)

    if sim_slice_cache is not None:
        if sim_slice_lock is not None:
            with sim_slice_lock:
                cached = sim_slice_cache.get(cache_key)
                if cached is not None:
                    sim_slice_cache.move_to_end(cache_key)
                    return cached
        else:
            cached = sim_slice_cache.get(cache_key)
            if cached is not None:
                sim_slice_cache.move_to_end(cache_key)
                return cached

    res = simulate_plate_coverage(cov_u8, sim_params, dpi=base_dpi, negative=False, compute_diff=False)
    neg_haze = np.zeros((h_px, w_px), dtype=np.uint8)
    for bx0, by0, bx1, by1 in norm_neg:
        ix0 = max(0, int(round((bx0 / max(page_w_mm, 1e-6)) * w_px)))
        iy0 = max(0, int(round((by0 / max(page_h_mm, 1e-6)) * h_px)))
        ix1 = min(w_px, int(round((bx1 / max(page_w_mm, 1e-6)) * w_px)))
        iy1 = min(h_px, int(round((by1 / max(page_h_mm, 1e-6)) * h_px)))
        if ix1 - ix0 >= 4 and iy1 - iy0 >= 4:
            sub = simulate_plate_coverage(
                cov_u8[iy0:iy1, ix0:ix1], sim_params, dpi=base_dpi, negative=True, compute_diff=False
            )
            res.after[iy0:iy1, ix0:ix1] = sub.after
            res.haze[iy0:iy1, ix0:ix1] = sub.haze
            neg_haze[iy0:iy1, ix0:ix1] = 1
    ps = PlateTileSlice(before=res.before, after=res.after, haze=res.haze, neg_haze=neg_haze)

    if sim_slice_cache is not None:
        if sim_slice_lock is not None:
            with sim_slice_lock:
                sim_slice_cache[cache_key] = ps
                sim_slice_cache.move_to_end(cache_key)
                while len(sim_slice_cache) > 24:
                    sim_slice_cache.popitem(last=False)
        else:
            sim_slice_cache[cache_key] = ps
            sim_slice_cache.move_to_end(cache_key)
            while len(sim_slice_cache) > 24:
                sim_slice_cache.popitem(last=False)
    return ps


def render_base_sim_layer(
    *,
    base_covs: dict[str, np.ndarray],
    page_w_mm: float,
    page_h_mm: float,
    inks: dict[str, InkInfo],
    sim_params: SimParams,
    neg_boxes: list[tuple[float, float, float, float]],
    mode: Literal["after", "diff"] = "after",
    plate: str | None = None,
    enabled_plates: list[str] | None = None,
    sim_plates: list[str] | None = None,
    mono: bool = False,
    page_idx: int = 0,
    sim_slice_cache: OrderedDict[tuple, PlateTileSlice] | None = None,
    sim_slice_lock: threading.Lock | None = None,
) -> np.ndarray:
    """事前分版済みフルページ画像（最大 4200px）から広域プレビュー用のシミュレート版／差分を 0 Ghostscript で生成する。"""
    any_arr = next((a for a in base_covs.values() if a is not None and a.size > 0), None)
    if any_arr is None:
        return np.full((16, 16, 3), 255, dtype=np.uint8)
    h_px, w_px = any_arr.shape
    base_dpi = max(72.0, (w_px / max(page_w_mm, 1e-6)) * 25.4)

    if mode == "after" and plate:
        cov_u8 = base_covs.get(plate)
        if cov_u8 is None or cv2.minMaxLoc(cov_u8)[1] == 0:
            return np.full((h_px, w_px, 3), 255, dtype=np.uint8)
        ps = _get_or_sim_base_plate(
            plate, cov_u8, base_dpi, page_w_mm, page_h_mm, sim_params, neg_boxes,
            sim_slice_cache=sim_slice_cache, sim_slice_lock=sim_slice_lock, page_idx=page_idx,
        )
        cov_after_u8 = _apply_haze_to_coverage_u8(ps.after, ps.haze, ps.neg_haze, (0, 0))
        return make_plate_lut(_plate_display_rgb(inks, plate), mono=mono)[cov_after_u8]

    all_ink_names = list(inks.keys()) if inks else list(PROCESS_INKS)
    sel = all_ink_names if enabled_plates is None else [p for p in enabled_plates if p in all_ink_names]
    sim_set = set(all_ink_names) if sim_plates is None else set(sim_plates)

    if not sel:
        return np.full((h_px, w_px, 3), 255, dtype=np.uint8)

    out = _composite_diff_bg_rgb(lambda pn: base_covs.get(pn), sel, inks, h_px, w_px, mono)

    any_haze = np.zeros((h_px, w_px), dtype=bool)
    any_drop = np.zeros((h_px, w_px), dtype=bool)
    any_fill = np.zeros((h_px, w_px), dtype=bool)
    for pname in sel:
        if pname not in sim_set:
            continue
        bc = base_covs.get(pname)
        if bc is None or cv2.minMaxLoc(bc)[1] == 0:
            continue
        ps = _get_or_sim_base_plate(
            pname, bc, base_dpi, page_w_mm, page_h_mm, sim_params, neg_boxes,
            sim_slice_cache=sim_slice_cache, sim_slice_lock=sim_slice_lock, page_idx=page_idx,
        )
        if ps.haze is not None:
            any_haze |= ps.haze >= 30
        any_drop |= cv2.subtract(ps.before, ps.after) >= 30
        any_fill |= cv2.subtract(ps.after, ps.before) >= 30

    out[any_haze] = (96, 165, 250)
    out[any_drop] = (37, 99, 235)
    out[any_fill] = (239, 68, 68)
    return out


def render_base_sim_layer_png(
    *,
    base_covs: dict[str, np.ndarray],
    page_w_mm: float,
    page_h_mm: float,
    inks: dict[str, InkInfo],
    sim_params: SimParams,
    neg_boxes: list[tuple[float, float, float, float]],
    mode: Literal["after", "diff", "diff_marks"] = "after",
    plate: str | None = None,
    enabled_plates: list[str] | None = None,
    sim_plates: list[str] | None = None,
    mono: bool = False,
    page_idx: int = 0,
    sim_slice_cache: OrderedDict[tuple, PlateTileSlice] | None = None,
    sim_slice_lock: threading.Lock | None = None,
    diff_max_px: int = 2048,
) -> bytes:
    """広域プレビュー用シミュレート版／差分／透過差分マークを高速 PNG エンコードして返す。"""
    any_arr = next((a for a in base_covs.values() if a is not None and a.size > 0), None)
    if any_arr is None:
        if mode == "diff_marks":
            return encode_empty_diff_marks_png(16, 16)
        return encode_single_plate_png(np.zeros((16, 16), dtype=np.uint8), (255, 255, 255), mono=mono)
    h_px, w_px = any_arr.shape

    if mode == "after" and plate:
        cov_u8 = base_covs.get(plate)
        if cov_u8 is None or cv2.minMaxLoc(cov_u8)[1] == 0:
            return encode_single_plate_png(np.zeros((h_px, w_px), dtype=np.uint8), (255, 255, 255), mono=mono)
        base_dpi = max(72.0, (w_px / max(page_w_mm, 1e-6)) * 25.4)
        ps = _get_or_sim_base_plate(
            plate, cov_u8, base_dpi, page_w_mm, page_h_mm, sim_params, neg_boxes,
            sim_slice_cache=sim_slice_cache, sim_slice_lock=sim_slice_lock, page_idx=page_idx,
        )
        cov_after_u8 = _apply_haze_to_coverage_u8(ps.after, ps.haze, ps.neg_haze, (0, 0))
        return encode_single_plate_png(cov_after_u8, _plate_display_rgb(inks, plate), mono=mono)

    if mode == "diff_marks" and plate:
        dst_h, dst_w = _scale_dims_to_max_px(h_px, w_px, diff_max_px)
        bc = base_covs.get(plate)
        if bc is None or cv2.minMaxLoc(bc)[1] == 0:
            return encode_empty_diff_marks_png(dst_h, dst_w)
        base_dpi = max(72.0, (w_px / max(page_w_mm, 1e-6)) * 25.4)
        ps = _get_or_sim_base_plate(
            plate, bc, base_dpi, page_w_mm, page_h_mm, sim_params, neg_boxes,
            sim_slice_cache=sim_slice_cache, sim_slice_lock=sim_slice_lock, page_idx=page_idx,
        )
        haze_u8 = cv2.threshold(ps.haze, 29, 255, cv2.THRESH_BINARY)[1] if ps.haze is not None else None
        drop_u8 = cv2.threshold(cv2.subtract(ps.before, ps.after), 29, 255, cv2.THRESH_BINARY)[1]
        fill_u8 = cv2.threshold(cv2.subtract(ps.after, ps.before), 29, 255, cv2.THRESH_BINARY)[1]
        return build_diff_marks_png(haze_u8, drop_u8, fill_u8, dst_w, dst_h)

    all_ink_names = list(inks.keys()) if inks else list(PROCESS_INKS)
    sel = all_ink_names if enabled_plates is None else [p for p in enabled_plates if p in all_ink_names]
    sim_set = set(all_ink_names) if sim_plates is None else set(sim_plates)

    dst_h, dst_w = _scale_dims_to_max_px(h_px, w_px, diff_max_px)
    if not sel:
        if mode == "diff_marks":
            return encode_empty_diff_marks_png(dst_h, dst_w)
        return encode_fast_png(np.full((dst_h, dst_w, 3), 255, dtype=np.uint8), color_type=2)

    base_dpi = max(72.0, (w_px / max(page_w_mm, 1e-6)) * 25.4)
    any_haze_u8 = np.zeros((h_px, w_px), dtype=np.uint8)
    any_drop_u8 = np.zeros((h_px, w_px), dtype=np.uint8)
    any_fill_u8 = np.zeros((h_px, w_px), dtype=np.uint8)
    for pname in sel:
        if pname not in sim_set:
            continue
        bc = base_covs.get(pname)
        if bc is None or cv2.minMaxLoc(bc)[1] == 0:
            continue
        ps = _get_or_sim_base_plate(
            pname, bc, base_dpi, page_w_mm, page_h_mm, sim_params, neg_boxes,
            sim_slice_cache=sim_slice_cache, sim_slice_lock=sim_slice_lock, page_idx=page_idx,
        )
        if ps.haze is not None:
            cv2.bitwise_or(any_haze_u8, cv2.threshold(ps.haze, 29, 255, cv2.THRESH_BINARY)[1], dst=any_haze_u8)
        cv2.bitwise_or(
            any_drop_u8,
            cv2.threshold(cv2.subtract(ps.before, ps.after), 29, 255, cv2.THRESH_BINARY)[1],
            dst=any_drop_u8,
        )
        cv2.bitwise_or(
            any_fill_u8,
            cv2.threshold(cv2.subtract(ps.after, ps.before), 29, 255, cv2.THRESH_BINARY)[1],
            dst=any_fill_u8,
        )

    if mode == "diff_marks":
        return build_diff_marks_png(any_haze_u8, any_drop_u8, any_fill_u8, dst_w, dst_h)

    def _resized_base_cov(pname: str) -> np.ndarray | int | None:
        bc = base_covs.get(pname)
        if bc is None:
            return None
        min_v, max_v, _, _ = cv2.minMaxLoc(bc)
        if min_v == max_v:
            return int(min_v)
        if dst_w != w_px or dst_h != h_px:
            return cv2.resize(bc, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
        return bc

    out = _composite_diff_bg_rgb(_resized_base_cov, sel, inks, dst_h, dst_w, mono)
    out[_downsample_mask_preserve_any(any_haze_u8, dst_w, dst_h)] = (96, 165, 250)
    out[_downsample_mask_preserve_any(any_drop_u8, dst_w, dst_h)] = (37, 99, 235)
    out[_downsample_mask_preserve_any(any_fill_u8, dst_w, dst_h)] = (239, 68, 68)
    return encode_fast_png(out, color_type=2)
