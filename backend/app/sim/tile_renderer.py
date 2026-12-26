"""ズーム倍率に依存しない固定 2400 dpi・版別ワールドグリッドタイルシミュレーター（公開エントリポイント）。

実体モジュール:
- `tile_cache.py`    : 2層 LRU キャッシュ（SimTileCache）、PlateTileSlice、単版シミュレーション＆カスレ生成
- `tile_extract.py`  : MuPDF C-native / Ghostscript / PyMuPDF 生分版抽出と並列シミュレーション起動
- `tile_composite.py`: RGB/モノクロ減法混色・差分背景合成・透過差分マーク PNG 生成
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import struct
import threading
from typing import Callable, Literal

import cv2
import numpy as np

from ..model import PROCESS_INKS, InkInfo
from ..render import (
    encode_empty_diff_marks_png,
    encode_fast_png,
    encode_single_plate_png,
    encode_uniform_plate_png,
    encode_white_plate_png,
    find_ghostscript,
    is_mupdf_spot_available,
    is_white_ink_name,
    make_plate_lut,
    render_rect_plates_mupdf,
    render_super_tile_crops_mupdf,
)
from .engine import SIM_DPI, cv2_single_thread_pool_guard, simulate_plate_coverage
from .presets import SimParams
from .tile_cache import (
    BEFORE_TILE_DPI,
    BEFORE_TILE_MED_DPI,
    MAX_EXACT_TILES,
    MAX_EXACT_TILES_GS,
    MAX_EXACT_TILES_GS_DESKTOP,
    MM_TO_PT,
    OVERVIEW_FIXED_DPI,
    OVERVIEW_FIXED_DPI_DESKTOP,
    RAW_TILE_PAD_MM,
    WORLD_TILE_MM,
    PlateTileSlice,
    RawMultiPlateTile,
    SimTileCache,
    _apply_haze_to_coverage,
    _apply_haze_to_coverage_u8,
    _calc_overview_dpi,
    _compute_single_plate_sim_slice,
    _compute_single_plate_sim_slice_impl,
    _ensure_slice_haze,
    _exact_tile_limit,
    _is_desktop_mode,
    _normalize_neg_and_params,
    _plate_display_rgb,
)
from .tile_composite import (
    _composite_diff_bg_rgb,
    _composite_subtile_rgb,
    _downsample_mask_preserve_any,
    _make_diff_bg_luts,
    build_diff_marks_png,
)
from .tile_extract import (
    _build_raw_tile_from_padded,
    _compute_tile_hint_from_base_covs,
    _ensure_exact_raw_tiles,
    _extract_raw_rect_tile,
    _extract_rect_plates_ghostscript,
    _extract_rect_plates_pymupdf_cmyk,
    _parse_spot_names_from_gs,
    _warm_sim_slices_parallel,
)

__all__ = [
    "MAX_EXACT_TILES",
    "MAX_EXACT_TILES_GS",
    "MAX_EXACT_TILES_GS_DESKTOP",
    "MM_TO_PT",
    "OVERVIEW_FIXED_DPI",
    "OVERVIEW_FIXED_DPI_DESKTOP",
    "PlateTileSlice",
    "RAW_TILE_PAD_MM",
    "RawMultiPlateTile",
    "SimTileCache",
    "WORLD_TILE_MM",
    "build_world_tiles_bundle",
    "prepare_viewport_sim",
    "prepare_world_tiles",
    "render_base_sim_layer",
    "render_base_sim_layer_png",
    "render_viewport_sim",
    "render_world_tile_layer",
    "render_world_tile_layer_png",
    "try_get_cached_world_tile_layer_png",
]


def _scale_dims_to_max_px(h: int, w: int, max_px: int) -> tuple[int, int]:
    long_side = max(h, w)
    if max_px > 0 and long_side > max_px:
        scale = max_px / float(long_side)
        return max(4, int(round(h * scale))), max(4, int(round(w * scale)))
    return h, w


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
    mode: Literal["before", "after", "diff"],
    sim_params: SimParams,
    neg_boxes: list[tuple[float, float, float, float]],
    max_px: int,
    tile_cache: SimTileCache,
    inks: dict[str, InkInfo],
    enabled_plates: list[str] | None = None,
    sim_plates: list[str] | None = None,
    mono: bool = False,
) -> tuple[np.ndarray, float, bool]:
    """ズーム倍率に依存しない固定 2400 dpi / AA4 スーパーサンプリング版別タイル合成で RGB 画像を生成する。"""
    view_w_mm = max(cx1 - cx0, 0.2)
    view_h_mm = max(cy1 - cy0, 0.2)
    if view_w_mm >= view_h_mm:
        out_w = max_px
        out_h = max(1, int(round(max_px * (view_h_mm / view_w_mm))))
    else:
        out_h = max_px
        out_w = max(1, int(round(max_px * (view_w_mm / view_h_mm))))

    all_ink_names = list(inks.keys()) if inks else list(PROCESS_INKS)
    selected_plates = (
        all_ink_names if enabled_plates is None else [p for p in enabled_plates if p in all_ink_names]
    )
    sim_plate_set = set(all_ink_names) if sim_plates is None else set(sim_plates)

    known_spots = [name for name, info in inks.items() if info.kind == "spot"]
    use_gs = bool(known_spots and find_ghostscript())
    exact_tile_limit = _exact_tile_limit(use_gs)
    norm_neg, params_key = _normalize_neg_and_params(sim_params, neg_boxes)

    tx_start = max(0, int(math.floor(cx0 / WORLD_TILE_MM)))
    ty_start = max(0, int(math.floor(cy0 / WORLD_TILE_MM)))
    tx_end = int(math.floor(max(cx1 - 1e-6, cx0) / WORLD_TILE_MM))
    ty_end = int(math.floor(max(cy1 - 1e-6, cy0) / WORLD_TILE_MM))
    num_tiles = (tx_end - tx_start + 1) * (ty_end - ty_start + 1)

    if num_tiles > exact_tile_limit:
        overview_dpi = _calc_overview_dpi(view_w_mm, view_h_mm, max_px, use_gs)
        raw_ov_key = (
            "raw_ov",
            page_idx,
            round(cx0, 1),
            round(cy0, 1),
            round(cx1, 1),
            round(cy1, 1),
            int(round(overview_dpi)),
        )
        raw_ov = tile_cache.get_or_compute_raw(
            raw_ov_key,
            lambda: _extract_raw_rect_tile(
                pdf_path, page_idx, page_w_mm, page_h_mm, cx0, cy0, cx1, cy1, overview_dpi, known_spots
            ),
        )

        sim_slices: dict[str, PlateTileSlice | None] = {}
        if mode in ("after", "diff"):
            need_sim = [p for p in selected_plates if p in sim_plate_set]
            sim_map = _warm_sim_slices_parallel(
                tile_cache,
                [(raw_ov_key, raw_ov, p, sim_params, params_key, norm_neg) for p in need_sim],
            )
            for p in need_sim:
                sim_slices[p] = sim_map.get((raw_ov_key, p))

        px_per_mm = overview_dpi / 25.4
        rgb = _composite_subtile_rgb(
            raw_ov,
            sim_slices,
            0,
            raw_ov.height,
            0,
            raw_ov.width,
            selected_plates,
            sim_plate_set,
            inks,
            mode,
            mono,
            world_origin_px=(int(round(cx0 * px_per_mm)), int(round(cy0 * px_per_mm))),
        )
        if rgb.shape[1] != out_w or rgb.shape[0] != out_h:
            interp = cv2.INTER_AREA if out_w < rgb.shape[1] else cv2.INTER_LINEAR
            rgb = cv2.resize(rgb, (out_w, out_h), interpolation=interp)
        return rgb, overview_dpi, True

    tile_jobs: list[tuple[int, int, float, float, float, float, tuple, tuple]] = []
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
            local_neg = tuple(
                b
                for b in norm_neg
                if b[2] > tile_x0 - 2.0 and b[0] < tile_x1 + 2.0 and b[3] > tile_y0 - 2.0 and b[1] < tile_y1 + 2.0
            )
            raw_key = ("raw_tile", page_idx, tx, ty)
            tile_jobs.append((tx, ty, tile_x0, tile_y0, tile_x1, tile_y1, local_neg, raw_key))

    raw_tiles_map = _ensure_exact_raw_tiles(
        pdf_path=pdf_path,
        page_idx=page_idx,
        page_w_mm=page_w_mm,
        page_h_mm=page_h_mm,
        tile_jobs=tile_jobs,
        known_spots=known_spots,
        use_gs=use_gs,
        tile_cache=tile_cache,
    )

    sim_map: dict[tuple[tuple, str], PlateTileSlice | None] = {}
    if mode in ("after", "diff"):
        need_sim_plates = [p for p in selected_plates if p in sim_plate_set]
        if need_sim_plates:
            sim_tasks = []
            for _, _, _, _, _, _, local_neg, raw_key in tile_jobs:
                rt = raw_tiles_map.get(raw_key)
                if rt is None:
                    continue
                for p in need_sim_plates:
                    sim_tasks.append((raw_key, rt, p, sim_params, params_key, local_neg))
            sim_map = _warm_sim_slices_parallel(tile_cache, sim_tasks)

    out_canvas = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
    px_per_mm = SIM_DPI / 25.4

    for tx, ty, tile_x0, tile_y0, tile_x1, tile_y1, local_neg, raw_key in tile_jobs:
        raw_tile = raw_tiles_map.get(raw_key)
        if raw_tile is None:
            raw_tile = tile_cache.get_or_compute_raw(
                raw_key,
                lambda _x0=tile_x0, _y0=tile_y0, _x1=tile_x1, _y1=tile_y1: _extract_raw_rect_tile(
                    pdf_path, page_idx, page_w_mm, page_h_mm, _x0, _y0, _x1, _y1, SIM_DPI, known_spots
                ),
            )

        ix0 = max(cx0, tile_x0)
        iy0 = max(cy0, tile_y0)
        ix1 = min(cx1, tile_x1)
        iy1 = min(cy1, tile_y1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue

        th, tw = raw_tile.height, raw_tile.width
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

        world_ox = int(round(tile_x0 * px_per_mm)) + sx0
        world_oy = int(round(tile_y0 * px_per_mm)) + sy0
        local_slices: dict[str, PlateTileSlice | None] = {}
        if mode in ("after", "diff"):
            for p in selected_plates:
                if p not in sim_plate_set:
                    continue
                if (raw_key, p) in sim_map:
                    local_slices[p] = sim_map[(raw_key, p)]
                else:
                    local_slices[p] = tile_cache.get_or_compute_sim(
                        raw_key, raw_tile, p, sim_params, params_key, local_neg
                    )

        sub_rgb = _composite_subtile_rgb(
            raw_tile,
            local_slices,
            sy0,
            sy1,
            sx0,
            sx1,
            selected_plates,
            sim_plate_set,
            inks,
            mode,
            mono,
            world_origin_px=(world_ox, world_oy),
        )

        dst_w = dx1 - dx0
        dst_h = dy1 - dy0
        if sub_rgb.shape[1] != dst_w or sub_rgb.shape[0] != dst_h:
            interp = cv2.INTER_AREA if dst_w < sub_rgb.shape[1] else cv2.INTER_LINEAR
            sub_rgb = cv2.resize(sub_rgb, (dst_w, dst_h), interpolation=interp)

        out_canvas[dy0:dy1, dx0:dx1] = sub_rgb

    return out_canvas, SIM_DPI, False


def prepare_viewport_sim(
    *,
    pdf_path: Path,
    page_idx: int,
    page_w_mm: float,
    page_h_mm: float,
    cx0: float,
    cy0: float,
    cx1: float,
    cy1: float,
    sim_params: SimParams,
    neg_boxes: list[tuple[float, float, float, float]],
    max_px: int,
    tile_cache: SimTileCache,
    inks: dict[str, InkInfo],
    mode: Literal["before", "after", "diff"] = "after",
    sim_plates: list[str] | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict:
    """指定表示領域の生分版キャッシュを準備し、mode!='before' なら sim_plates のみ並列シミュレートしてキャッシュする。"""
    def _report(pct: int, stage: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(max(0, min(100, int(pct))), stage)
            except Exception:  # noqa: BLE001
                pass

    _report(5, "prepare")
    view_w_mm = max(cx1 - cx0, 0.2)
    view_h_mm = max(cy1 - cy0, 0.2)
    all_ink_names = list(inks.keys()) if inks else list(PROCESS_INKS)
    sim_plate_set = set(all_ink_names) if sim_plates is None else set(sim_plates)

    known_spots = [name for name, info in inks.items() if info.kind == "spot"]
    use_gs = bool(known_spots and find_ghostscript())
    exact_tile_limit = _exact_tile_limit(use_gs)
    norm_neg, params_key = _normalize_neg_and_params(sim_params, neg_boxes)

    tx_start = max(0, int(math.floor(cx0 / WORLD_TILE_MM)))
    ty_start = max(0, int(math.floor(cy0 / WORLD_TILE_MM)))
    tx_end = int(math.floor(max(cx1 - 1e-6, cx0) / WORLD_TILE_MM))
    ty_end = int(math.floor(max(cy1 - 1e-6, cy0) / WORLD_TILE_MM))
    num_tiles = (tx_end - tx_start + 1) * (ty_end - ty_start + 1)

    active: set[str] = set()
    if num_tiles > exact_tile_limit:
        is_overview = True
        used_dpi = _calc_overview_dpi(view_w_mm, view_h_mm, max_px, use_gs)
        raw_ov_key = (
            "raw_ov",
            page_idx,
            round(cx0, 1),
            round(cy0, 1),
            round(cx1, 1),
            round(cy1, 1),
            int(round(used_dpi)),
        )
        if tile_cache.get_raw(raw_ov_key) is None:
            _report(15, "separate")
        raw_ov = tile_cache.get_or_compute_raw(
            raw_ov_key,
            lambda: _extract_raw_rect_tile(
                pdf_path, page_idx, page_w_mm, page_h_mm, cx0, cy0, cx1, cy1, used_dpi, known_spots
            ),
        )
        _report(50 if mode != "before" else 80, "simulate" if mode != "before" else "render")
        for pname, bc in raw_ov.before_crops.items():
            if bc is not None:
                active.add(pname)
        if mode in ("after", "diff"):
            need_sim = [p for p in all_ink_names if p in active and p in sim_plate_set]
            if need_sim:
                _warm_sim_slices_parallel(
                    tile_cache,
                    [(raw_ov_key, raw_ov, p, sim_params, params_key, norm_neg) for p in need_sim],
                    progress_cb=progress_cb,
                )
    else:
        is_overview = False
        used_dpi = SIM_DPI
        tile_jobs: list[tuple[int, int, float, float, float, float, tuple, tuple]] = []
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
                local_neg = tuple(
                    b
                    for b in norm_neg
                    if b[2] > tile_x0 - 2.0 and b[0] < tile_x1 + 2.0 and b[3] > tile_y0 - 2.0 and b[1] < tile_y1 + 2.0
                )
                raw_key = ("raw_tile", page_idx, tx, ty)
                tile_jobs.append((tx, ty, tile_x0, tile_y0, tile_x1, tile_y1, local_neg, raw_key))

        if any(tile_cache.get_raw(j[7]) is None for j in tile_jobs):
            _report(15, "separate")
        raw_tiles_map = _ensure_exact_raw_tiles(
            pdf_path=pdf_path,
            page_idx=page_idx,
            page_w_mm=page_w_mm,
            page_h_mm=page_h_mm,
            tile_jobs=tile_jobs,
            known_spots=known_spots,
            use_gs=use_gs,
            tile_cache=tile_cache,
        )
        _report(50 if mode != "before" else 80, "simulate" if mode != "before" else "render")

        sim_tasks = []
        for _, _, _, _, _, _, local_neg, raw_key in tile_jobs:
            rt = raw_tiles_map.get(raw_key)
            if rt is None:
                continue
            for pname, bc in rt.before_crops.items():
                if bc is not None:
                    active.add(pname)
                    if mode in ("after", "diff") and pname in sim_plate_set:
                        sim_tasks.append((raw_key, rt, pname, sim_params, params_key, local_neg))
        if sim_tasks:
            _warm_sim_slices_parallel(tile_cache, sim_tasks, progress_cb=progress_cb)

    _report(80, "render")
    ordered_active = [n for n in all_ink_names if n in active]
    ordered_sim = [n for n in ordered_active if n in sim_plate_set]
    return {
        "active_plates": ordered_active,
        "simulated_plates": ordered_sim,
        "dpi": int(round(used_dpi)),
        "overview": is_overview,
    }


def _normalize_before_dpi(before_dpi: float | None) -> float:
    if before_dpi is not None and float(before_dpi) <= 750.0:
        return BEFORE_TILE_MED_DPI
    return BEFORE_TILE_DPI


def _extract_before_tiles_mupdf(
    *,
    pdf_path: Path,
    page_idx: int,
    page_w_mm: float,
    page_h_mm: float,
    tile_jobs: list[tuple[int, int, float, float, float, float, tuple, tuple]],
    known_spots: list[str],
    use_gs: bool,
    tile_cache: SimTileCache,
    base_plate_covs: dict[str, np.ndarray] | None,
    target_dpi: float,
) -> dict[tuple, RawMultiPlateTile]:
    """元データ／見当ズレ表示専用に、600dpi (4x4スーパータイル) または 1200dpi (2x2スーパータイル) で MuPDF 一括抽出する。"""
    raw_tiles_map: dict[tuple, RawMultiPlateTile] = {}
    missing_before: list[tuple[int, int, float, float, float, float, tuple, tuple]] = []
    use_med = target_dpi <= 750.0
    cache_tag = "before_tile_600" if use_med else "before_tile"

    for j in tile_jobs:
        tx, ty, _, _, _, _, _, raw_key = j
        rt = tile_cache.get_raw(raw_key)
        if rt is None:
            rt = tile_cache.get_raw(("before_tile", page_idx, tx, ty))
        if rt is None and use_med:
            rt = tile_cache.get_raw(("before_tile_600", page_idx, tx, ty))
        if rt is not None:
            raw_tiles_map[raw_key] = rt
        else:
            missing_before.append(j)

    if not missing_before:
        return raw_tiles_map

    # 600dpi 時は 4x4 (96mm=2268px)、1200dpi 時は 2x2 (48mm=2268px) スーパータイルで一括描画
    group_side = 4 if use_med else 2
    disable_aa = not use_med
    groups: dict[tuple[int, int], list[tuple]] = {}
    for j in missing_before:
        groups.setdefault((j[0] // group_side, j[1] // group_side), []).append(j)

    for grp in groups.values():
        ux0 = min(j[2] for j in grp)
        uy0 = min(j[3] for j in grp)
        ux1 = max(j[4] for j in grp)
        uy1 = max(j[5] for j in grp)

        grp_hint: set[str] | None = None
        tile_hints: dict[tuple[int, int], set[str]] | None = None
        if base_plate_covs:
            grp_hint, _ = _compute_tile_hint_from_base_covs(
                base_plate_covs, page_w_mm, page_h_mm, ux0, uy0, ux1, uy1, safety_mm=0.5
            )
            if not grp_hint:
                scale = target_dpi / 25.4
                for tx, ty, tx0_mm, ty0_mm, tx1_mm, ty1_mm, _, raw_key in grp:
                    tw = max(1, int(round((tx1_mm - tx0_mm) * scale)))
                    th = max(1, int(round((ty1_mm - ty0_mm) * scale)))
                    empty_rt = RawMultiPlateTile(
                        height=th,
                        width=tw,
                        dpi=target_dpi,
                        pad_box=(tx0_mm, ty0_mm, tx1_mm, ty1_mm),
                        crop_box=(0, 0, tw, th),
                        padded_plates={},
                        before_crops={},
                    )
                    tile_cache.put_raw((cache_tag, page_idx, tx, ty), empty_rt)
                    raw_tiles_map[raw_key] = empty_rt
                continue
            tile_hints = {}
            for tx, ty, tx0_mm, ty0_mm, tx1_mm, ty1_mm, _, _ in grp:
                thint, _ = _compute_tile_hint_from_base_covs(
                    base_plate_covs, page_w_mm, page_h_mm, tx0_mm, ty0_mm, tx1_mm, ty1_mm, safety_mm=0.5
                )
                tile_hints[(tx, ty)] = thint

        if grp_hint is not None:
            try:
                tile_clips_mm = {(j[0], j[1]): (j[2], j[3], j[4], j[5]) for j in grp}
                crops_by_coord, sizes_by_coord = render_super_tile_crops_mupdf(
                    pdf_path,
                    page_idx,
                    target_dpi,
                    super_clip_mm=(ux0, uy0, ux1, uy1),
                    tile_clips_mm=tile_clips_mm,
                    super_active_plates_hint=grp_hint,
                    tile_plate_hints=tile_hints,
                    disable_aa=disable_aa,
                )
                for tx, ty, tx0_mm, ty0_mm, tx1_mm, ty1_mm, _, raw_key in grp:
                    tw, th = sizes_by_coord[(tx, ty)]
                    t_plates = crops_by_coord.get((tx, ty), {})
                    crops: dict[str, np.ndarray | None] = {}
                    for pname, sub in t_plates.items():
                        if int(cv2.minMaxLoc(sub)[1]) > 0:
                            crops[pname] = sub
                    rt = RawMultiPlateTile(
                        height=th,
                        width=tw,
                        dpi=target_dpi,
                        pad_box=(tx0_mm, ty0_mm, tx1_mm, ty1_mm),
                        crop_box=(0, 0, tw, th),
                        padded_plates={},
                        before_crops=crops,
                    )
                    tile_cache.put_raw((cache_tag, page_idx, tx, ty), rt)
                    raw_tiles_map[raw_key] = rt
                continue
            except Exception:  # noqa: BLE001
                pass

        try:
            batch_plates, (bw_px, bh_px) = render_rect_plates_mupdf(
                pdf_path,
                page_idx,
                target_dpi,
                clip_mm=(ux0, uy0, ux1, uy1),
                active_plates_hint=grp_hint,
                disable_aa=disable_aa,
            )
        except Exception:  # noqa: BLE001
            batch_plates = None
            bw_px = bh_px = 0

        if batch_plates is None:
            fallback_map = _ensure_exact_raw_tiles(
                pdf_path=pdf_path,
                page_idx=page_idx,
                page_w_mm=page_w_mm,
                page_h_mm=page_h_mm,
                tile_jobs=grp,
                known_spots=known_spots,
                use_gs=use_gs,
                tile_cache=tile_cache,
                base_plate_covs=base_plate_covs,
            )
            raw_tiles_map.update(fallback_map)
            continue

        b_span_x = max(ux1 - ux0, 1e-6)
        b_span_y = max(uy1 - uy0, 1e-6)
        for tx, ty, tx0_mm, ty0_mm, tx1_mm, ty1_mm, _, raw_key in grp:
            bx0 = max(0, min(bw_px - 1, int(round(((tx0_mm - ux0) / b_span_x) * bw_px))))
            by0 = max(0, min(bh_px - 1, int(round(((ty0_mm - uy0) / b_span_y) * bh_px))))
            bx1 = max(bx0 + 1, min(bw_px, int(round(((tx1_mm - ux0) / b_span_x) * bw_px))))
            by1 = max(by0 + 1, min(bh_px, int(round(((ty1_mm - uy0) / b_span_y) * bh_px))))
            crops = {}
            for pname, full_cov in batch_plates.items():
                sub = full_cov[by0:by1, bx0:bx1]
                if int(cv2.minMaxLoc(sub)[1]) > 0:
                    crops[pname] = np.ascontiguousarray(sub) if len(grp) > 1 else sub
            rt = RawMultiPlateTile(
                height=by1 - by0,
                width=bx1 - bx0,
                dpi=target_dpi,
                pad_box=(tx0_mm, ty0_mm, tx1_mm, ty1_mm),
                crop_box=(0, 0, bx1 - bx0, by1 - by0),
                padded_plates={},
                before_crops=crops,
            )
            tile_cache.put_raw((cache_tag, page_idx, tx, ty), rt)
            raw_tiles_map[raw_key] = rt

    return raw_tiles_map


def prepare_world_tiles(
    *,
    pdf_path: Path,
    page_idx: int,
    page_w_mm: float,
    page_h_mm: float,
    tile_coords: list[tuple[int, int]],
    sim_params: SimParams,
    neg_boxes: list[tuple[float, float, float, float]],
    tile_cache: SimTileCache,
    inks: dict[str, InkInfo],
    mode: Literal["before", "after", "diff", "diff_marks"] = "after",
    sim_plates: list[str] | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
    base_plate_covs: dict[str, np.ndarray] | None = None,
    before_dpi: float = BEFORE_TILE_DPI,
    force: bool = False,
) -> dict:
    """指定された固定 24mm ワールドタイル座標群だけを一括分版＆シミュレーションし、各タイルの非空版情報を返す。"""
    def _report(pct: int, stage: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(max(0, min(100, int(pct))), stage)
            except Exception:  # noqa: BLE001
                pass

    _report(5, "prepare")
    all_ink_names = list(inks.keys()) if inks else list(PROCESS_INKS)
    sim_plate_set = set(all_ink_names) if sim_plates is None else set(sim_plates)
    known_spots = [name for name, info in inks.items() if info.kind == "spot"]
    use_gs = bool(known_spots and find_ghostscript())
    norm_neg, params_key = _normalize_neg_and_params(sim_params, neg_boxes)
    eff_before_dpi = _normalize_before_dpi(before_dpi)

    seen_coords: set[tuple[int, int]] = set()
    tile_jobs: list[tuple[int, int, float, float, float, float, tuple, tuple]] = []
    for tx, ty in tile_coords:
        if tx < 0 or ty < 0 or (tx, ty) in seen_coords:
            continue
        tile_x0 = tx * WORLD_TILE_MM
        tile_y0 = ty * WORLD_TILE_MM
        tile_x1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
        tile_y1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)
        if tile_x1 <= tile_x0 or tile_y1 <= tile_y0:
            continue
        seen_coords.add((tx, ty))
        local_neg = tuple(
            b
            for b in norm_neg
            if b[2] > tile_x0 - 2.0 and b[0] < tile_x1 + 2.0 and b[3] > tile_y0 - 2.0 and b[1] < tile_y1 + 2.0
        )
        raw_key = ("raw_tile", page_idx, tx, ty)
        tile_jobs.append((tx, ty, tile_x0, tile_y0, tile_x1, tile_y1, local_neg, raw_key))

    if not tile_jobs:
        _report(100, "done")
        return {"tiles": {}, "dpi": int(round(SIM_DPI))}

    if force:
        tile_cache.invalidate_tiles(page_idx, [(j[0], j[1]) for j in tile_jobs])

    use_med_before = eff_before_dpi <= 750.0
    if any(
        tile_cache.get_raw(j[7]) is None
        and (
            mode != "before"
            or (
                tile_cache.get_raw(("before_tile", page_idx, j[0], j[1])) is None
                and (not use_med_before or tile_cache.get_raw(("before_tile_600", page_idx, j[0], j[1])) is None)
            )
        )
        for j in tile_jobs
    ):
        _report(15, "separate")

    if mode == "before" and is_mupdf_spot_available():
        raw_tiles_map = _extract_before_tiles_mupdf(
            pdf_path=pdf_path,
            page_idx=page_idx,
            page_w_mm=page_w_mm,
            page_h_mm=page_h_mm,
            tile_jobs=tile_jobs,
            known_spots=known_spots,
            use_gs=use_gs,
            tile_cache=tile_cache,
            base_plate_covs=base_plate_covs,
            target_dpi=eff_before_dpi,
        )
    else:
        raw_tiles_map = _ensure_exact_raw_tiles(
            pdf_path=pdf_path,
            page_idx=page_idx,
            page_w_mm=page_w_mm,
            page_h_mm=page_h_mm,
            tile_jobs=tile_jobs,
            known_spots=known_spots,
            use_gs=use_gs,
            tile_cache=tile_cache,
            base_plate_covs=base_plate_covs,
        )
    _report(50 if mode != "before" else 80, "simulate" if mode != "before" else "render")

    sim_tasks = []
    tiles_meta: dict[str, dict] = {}
    used_dpi = eff_before_dpi if (mode == "before" and is_mupdf_spot_available()) else SIM_DPI
    for tx, ty, tx0_mm, ty0_mm, tx1_mm, ty1_mm, local_neg, raw_key in tile_jobs:
        rt = raw_tiles_map.get(raw_key)
        active_here: list[str] = []
        tile_dpi = int(round(rt.dpi)) if rt is not None else int(round(used_dpi))
        if rt is not None:
            for pname in all_ink_names:
                if rt.before_crops.get(pname) is not None:
                    active_here.append(pname)
                    if mode in ("after", "diff", "diff_marks") and pname in sim_plate_set:
                        sim_tasks.append((raw_key, rt, pname, sim_params, params_key, local_neg))
        tiles_meta[f"{tx}_{ty}"] = {
            "tx": tx,
            "ty": ty,
            "x0": round(tx0_mm, 3),
            "y0": round(ty0_mm, 3),
            "x1": round(tx1_mm, 3),
            "y1": round(ty1_mm, 3),
            "dpi": tile_dpi,
            "active_plates": active_here,
        }

    if sim_tasks:
        _warm_sim_slices_parallel(tile_cache, sim_tasks, progress_cb=progress_cb, compute_haze=True)
    elif mode == "before":
        pre_max_px = 1536
        png_tasks: list[tuple[tuple, np.ndarray, int, int, tuple[int, int, int], bool]] = []
        needs_resize = False
        for tx, ty, _, _, _, _, _, raw_key in tile_jobs:
            rt = raw_tiles_map.get(raw_key)
            if rt is None:
                continue
            dst_h, dst_w = _scale_dims_to_max_px(rt.height, rt.width, pre_max_px)
            eff_max_key = 0 if (dst_h == rt.height and dst_w == rt.width) else pre_max_px
            mode_tag = "before_600" if rt.dpi <= 750.0 else "before"
            if eff_max_key != 0:
                needs_resize = True
            for pname in all_ink_names:
                cov = rt.before_crops.get(pname)
                if cov is None:
                    continue
                disp_rgb = _plate_display_rgb(inks, pname)
                is_mono = is_white_ink_name(pname) or disp_rgb == (255, 255, 255)
                lkey = (page_idx, tx, ty, mode_tag, pname, is_mono, eff_max_key)
                if tile_cache.get_layer_png(lkey) is None:
                    png_tasks.append((lkey, cov, dst_w, dst_h, disp_rgb, is_mono))

        if png_tasks:
            def _enc_tile_png(item: tuple[tuple, np.ndarray, int, int, tuple[int, int, int], bool]) -> tuple[tuple, bytes]:
                lk, arr, dw, dh, rgb, is_mono = item
                h0, w0 = arr.shape
                min_v, max_v = cv2.minMaxLoc(arr)[:2]
                if min_v == max_v:
                    return lk, encode_uniform_plate_png(dh, dw, int(min_v), rgb, mono=is_mono)
                if dw != w0 or dh != h0:
                    interp = cv2.INTER_LINEAR if max(h0, w0) < max(dh, dw) * 2 else cv2.INTER_AREA
                    arr = cv2.resize(arr, (dw, dh), interpolation=interp)
                return lk, encode_single_plate_png(arr, rgb, mono=is_mono)

            if len(png_tasks) > 1:
                workers = min(4 if not needs_resize else 8, os.cpu_count() or 4, len(png_tasks))
                if needs_resize:
                    with cv2_single_thread_pool_guard(1):
                        with ThreadPoolExecutor(max_workers=workers) as pool:
                            for lk, png_bytes in pool.map(_enc_tile_png, png_tasks):
                                tile_cache.put_layer_png(lk, png_bytes)
                else:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        for lk, png_bytes in pool.map(_enc_tile_png, png_tasks):
                            tile_cache.put_layer_png(lk, png_bytes)
            else:
                lk, png_bytes = _enc_tile_png(png_tasks[0])
                tile_cache.put_layer_png(lk, png_bytes)

    _report(85, "render")
    return {"tiles": tiles_meta, "dpi": int(round(used_dpi))}


def build_world_tiles_bundle(
    *,
    pdf_path: Path,
    page_idx: int,
    page_w_mm: float,
    page_h_mm: float,
    tile_coords: list[tuple[int, int]],
    sim_params: SimParams,
    neg_boxes: list[tuple[float, float, float, float]],
    tile_cache: SimTileCache,
    inks: dict[str, InkInfo],
    layers: set[str],
    sim_plates: list[str] | None = None,
    before_dpi: float = BEFORE_TILE_DPI,
    max_px: int = 1536,
    force: bool = False,
    progress_cb: Callable[[int, str], None] | None = None,
    base_plate_covs: dict[str, np.ndarray] | None = None,
) -> bytes:
    """複数 24mm ワールドタイルの全必要 PNG を 1 回のバイナリフレームに一括パックして返す。

    ワイヤフォーマット:
      [4B uint32be header_len][UTF-8 JSON header][concatenated raw PNG bytes]
    """
    def _report(pct: int, stage: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(max(0, min(100, int(pct))), stage)
            except Exception:  # noqa: BLE001
                pass

    _report(5, "prepare")
    all_ink_names = list(inks.keys()) if inks else list(PROCESS_INKS)
    sim_plate_set = set(all_ink_names) if sim_plates is None else set(sim_plates)
    known_spots = [name for name, info in inks.items() if info.kind == "spot"]
    use_gs = bool(known_spots and find_ghostscript())
    norm_neg, params_key = _normalize_neg_and_params(sim_params, neg_boxes)

    need_before = "before" in layers
    need_after = "after" in layers
    need_diff = "diff_marks" in layers
    only_before = need_before and not need_after and not need_diff
    eff_before_dpi = _normalize_before_dpi(before_dpi)

    seen_coords: set[tuple[int, int]] = set()
    tile_jobs: list[tuple[int, int, float, float, float, float, tuple, tuple]] = []
    for tx, ty in tile_coords:
        if tx < 0 or ty < 0 or (tx, ty) in seen_coords:
            continue
        tile_x0 = tx * WORLD_TILE_MM
        tile_y0 = ty * WORLD_TILE_MM
        tile_x1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
        tile_y1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)
        if tile_x1 <= tile_x0 or tile_y1 <= tile_y0:
            continue
        seen_coords.add((tx, ty))
        local_neg = tuple(
            b
            for b in norm_neg
            if b[2] > tile_x0 - 2.0 and b[0] < tile_x1 + 2.0 and b[3] > tile_y0 - 2.0 and b[1] < tile_y1 + 2.0
        )
        raw_key = ("raw_tile", page_idx, tx, ty)
        tile_jobs.append((tx, ty, tile_x0, tile_y0, tile_x1, tile_y1, local_neg, raw_key))

    if not tile_jobs:
        header_bytes = json.dumps({"dpi": int(round(eff_before_dpi)), "tiles": {}}, separators=(",", ":")).encode("utf-8")
        _report(100, "done")
        return struct.pack(">I", len(header_bytes)) + header_bytes

    if force:
        tile_cache.invalidate_tiles(page_idx, [(j[0], j[1]) for j in tile_jobs])

    _report(15, "separate")
    if only_before and is_mupdf_spot_available():
        raw_tiles_map = _extract_before_tiles_mupdf(
            pdf_path=pdf_path,
            page_idx=page_idx,
            page_w_mm=page_w_mm,
            page_h_mm=page_h_mm,
            tile_jobs=tile_jobs,
            known_spots=known_spots,
            use_gs=use_gs,
            tile_cache=tile_cache,
            base_plate_covs=base_plate_covs,
            target_dpi=eff_before_dpi,
        )
    else:
        raw_tiles_map = _ensure_exact_raw_tiles(
            pdf_path=pdf_path,
            page_idx=page_idx,
            page_w_mm=page_w_mm,
            page_h_mm=page_h_mm,
            tile_jobs=tile_jobs,
            known_spots=known_spots,
            use_gs=use_gs,
            tile_cache=tile_cache,
            base_plate_covs=base_plate_covs,
        )

    _report(48 if (need_after or need_diff) else 72, "simulate" if (need_after or need_diff) else "render")

    sim_tasks = []
    for tx, ty, _, _, _, _, local_neg, raw_key in tile_jobs:
        rt = raw_tiles_map.get(raw_key)
        if rt is None:
            continue
        if need_after or need_diff:
            for pname in all_ink_names:
                if rt.before_crops.get(pname) is not None and pname in sim_plate_set:
                    sim_tasks.append((raw_key, rt, pname, sim_params, params_key, local_neg))

    sim_map: dict[tuple[tuple, str], PlateTileSlice | None] = {}
    if sim_tasks:
        sim_map = _warm_sim_slices_parallel(tile_cache, sim_tasks, progress_cb=progress_cb, compute_haze=True)

    _report(82, "render")

    # 結果コンテナ: (tile_key, kind, pname) -> png_bytes
    encoded_pngs: dict[tuple[str, str, str], bytes] = {}
    encode_jobs: list[tuple] = []
    needs_cv2_guard = False
    tiles_header: dict[str, dict] = {}
    px_per_mm_sim = SIM_DPI / 25.4
    used_dpi = eff_before_dpi if (only_before and is_mupdf_spot_available()) else SIM_DPI

    for tx, ty, tx0_mm, ty0_mm, tx1_mm, ty1_mm, local_neg, raw_key in tile_jobs:
        tkey = f"{tx}_{ty}"
        rt = raw_tiles_map.get(raw_key)
        active_here: list[str] = []
        tile_dpi = int(round(rt.dpi)) if rt is not None else int(round(used_dpi))
        if rt is not None:
            dst_h, dst_w = _scale_dims_to_max_px(rt.height, rt.width, max_px)
            eff_max_key = 0 if (dst_h == rt.height and dst_w == rt.width) else int(max_px)
            mode_tag = "before_600" if rt.dpi <= 750.0 else "before"
            if eff_max_key != 0:
                needs_cv2_guard = True

            for pname in all_ink_names:
                cov = rt.before_crops.get(pname)
                if cov is None:
                    continue
                active_here.append(pname)
                disp_rgb = _plate_display_rgb(inks, pname)
                is_mono = is_white_ink_name(pname) or disp_rgb == (255, 255, 255)
                is_sim = pname in sim_plate_set

                if need_before or (need_after and not is_sim):
                    lkey = (page_idx, tx, ty, mode_tag, pname, is_mono, eff_max_key)
                    cached = tile_cache.get_layer_png(lkey)
                    if cached is not None:
                        encoded_pngs[(tkey, "before", pname)] = cached
                    else:
                        encode_jobs.append(("before", tkey, pname, lkey, cov, dst_w, dst_h, disp_rgb, is_mono))

                if need_after and is_sim:
                    ps = sim_map.get((raw_key, pname))
                    if ps is None:
                        ps = tile_cache.get_or_compute_sim(
                            raw_key, rt, pname, sim_params, params_key, local_neg, compute_haze=True
                        )
                    if ps is not None:
                        needs_cv2_guard = True
                        world_origin = (int(round(tx0_mm * px_per_mm_sim)), int(round(ty0_mm * px_per_mm_sim)))
                        encode_jobs.append(("after", tkey, pname, ps, rt, local_neg, dst_w, dst_h, disp_rgb, is_mono, world_origin))

                if need_diff and is_sim:
                    ps = sim_map.get((raw_key, pname))
                    if ps is None:
                        ps = tile_cache.get_or_compute_sim(
                            raw_key, rt, pname, sim_params, params_key, local_neg, compute_haze=True
                        )
                    if ps is not None:
                        needs_cv2_guard = True
                        encode_jobs.append(("diff_marks", tkey, pname, ps, rt, local_neg, dst_w, dst_h))

        tiles_header[tkey] = {
            "tx": tx,
            "ty": ty,
            "x0": round(tx0_mm, 3),
            "y0": round(ty0_mm, 3),
            "x1": round(tx1_mm, 3),
            "y1": round(ty1_mm, 3),
            "dpi": tile_dpi,
            "active_plates": active_here,
            "before": {},
            "after": {},
            "diff_marks": {},
        }

    def _run_encode_job(job_item: tuple) -> tuple[str, str, str, tuple | None, bytes]:
        kind = job_item[0]
        if kind == "before":
            _, tkey, pname, lkey, arr, dw, dh, rgb, is_mono = job_item
            h0, w0 = arr.shape
            min_v, max_v = cv2.minMaxLoc(arr)[:2]
            if min_v == max_v:
                png = encode_uniform_plate_png(dh, dw, int(min_v), rgb, mono=is_mono)
            else:
                if dw != w0 or dh != h0:
                    interp = cv2.INTER_LINEAR if max(h0, w0) < max(dh, dw) * 2 else cv2.INTER_AREA
                    arr = cv2.resize(arr, (dw, dh), interpolation=interp)
                png = encode_single_plate_png(arr, rgb, mono=is_mono)
            return tkey, "before", pname, lkey, png

        if kind == "after":
            _, tkey, pname, ps, rt, local_neg, dw, dh, rgb, is_mono, world_origin = job_item
            haze_arr = ps.haze if ps.haze is not None else _ensure_slice_haze(rt, pname, ps, sim_params, local_neg)
            cov_u8 = _apply_haze_to_coverage_u8(ps.after, haze_arr, ps.neg_haze, world_origin)
            h0, w0 = cov_u8.shape
            min_v, max_v = cv2.minMaxLoc(cov_u8)[:2]
            if min_v == max_v:
                png = encode_uniform_plate_png(dh, dw, int(min_v), rgb, mono=is_mono)
            else:
                if dw != w0 or dh != h0:
                    interp = cv2.INTER_LINEAR if max(h0, w0) < max(dh, dw) * 2 else cv2.INTER_AREA
                    cov_u8 = cv2.resize(cov_u8, (dw, dh), interpolation=interp)
                png = encode_single_plate_png(cov_u8, rgb, mono=is_mono)
            return tkey, "after", pname, None, png

        _, tkey, pname, ps, rt, local_neg, dw, dh = job_item
        haze_arr = ps.haze if ps.haze is not None else _ensure_slice_haze(rt, pname, ps, sim_params, local_neg)
        haze_u8 = cv2.threshold(haze_arr, 29, 255, cv2.THRESH_BINARY)[1]
        drop_u8 = cv2.threshold(cv2.subtract(ps.before, ps.after), 29, 255, cv2.THRESH_BINARY)[1]
        fill_u8 = cv2.threshold(cv2.subtract(ps.after, ps.before), 29, 255, cv2.THRESH_BINARY)[1]
        png = build_diff_marks_png(haze_u8, drop_u8, fill_u8, dw, dh)
        return tkey, "diff_marks", pname, None, png

    if encode_jobs:
        if len(encode_jobs) > 1:
            workers = min(8 if needs_cv2_guard else 4, os.cpu_count() or 4, len(encode_jobs))
            if needs_cv2_guard:
                with cv2_single_thread_pool_guard(1):
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        results = list(pool.map(_run_encode_job, encode_jobs))
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    results = list(pool.map(_run_encode_job, encode_jobs))
        else:
            results = [_run_encode_job(encode_jobs[0])]

        for tkey, kind, pname, lkey, png_bytes in results:
            encoded_pngs[(tkey, kind, pname)] = png_bytes
            if lkey is not None:
                tile_cache.put_layer_png(lkey, png_bytes)

    png_chunks: list[bytes] = []
    offset = 0
    for tkey, entry in tiles_header.items():
        for kind in ("before", "after", "diff_marks"):
            bucket = entry[kind]
            for pname in entry["active_plates"]:
                png_bytes = encoded_pngs.get((tkey, kind, pname))
                if png_bytes is not None:
                    length = len(png_bytes)
                    bucket[pname] = [offset, length]
                    png_chunks.append(png_bytes)
                    offset += length

    header_bytes = json.dumps(
        {"dpi": int(round(used_dpi)), "tiles": tiles_header},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    _report(100, "done")
    return struct.pack(">I", len(header_bytes)) + header_bytes + b"".join(png_chunks)


def render_world_tile_layer(
    *,
    pdf_path: Path,
    page_idx: int,
    page_w_mm: float,
    page_h_mm: float,
    tx: int,
    ty: int,
    mode: Literal["before", "after", "diff"],
    sim_params: SimParams,
    neg_boxes: list[tuple[float, float, float, float]],
    tile_cache: SimTileCache,
    inks: dict[str, InkInfo],
    enabled_plates: list[str] | None = None,
    sim_plates: list[str] | None = None,
    mono: bool = False,
    max_px: int = 1536,
    base_plate_covs: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """固定 24mm ワールドタイル (tx, ty) の 1 版（または差分合成）をキャッシュから高速描画して RGB で返す。"""
    tile_x0 = tx * WORLD_TILE_MM
    tile_y0 = ty * WORLD_TILE_MM
    tile_x1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
    tile_y1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)
    if tile_x1 <= tile_x0 or tile_y1 <= tile_y0:
        return np.full((16, 16, 3), 255, dtype=np.uint8)

    all_ink_names = list(inks.keys()) if inks else list(PROCESS_INKS)
    selected_plates = (
        all_ink_names if enabled_plates is None else [p for p in enabled_plates if p in all_ink_names]
    )
    sim_plate_set = set(all_ink_names) if sim_plates is None else set(sim_plates)
    known_spots = [name for name, info in inks.items() if info.kind == "spot"]
    norm_neg, params_key = _normalize_neg_and_params(sim_params, neg_boxes)
    local_neg = tuple(
        b
        for b in norm_neg
        if b[2] > tile_x0 - 2.0 and b[0] < tile_x1 + 2.0 and b[3] > tile_y0 - 2.0 and b[1] < tile_y1 + 2.0
    )

    raw_key = ("raw_tile", page_idx, tx, ty)
    raw_tile = tile_cache.get_or_compute_raw(
        raw_key,
        lambda: _extract_raw_rect_tile(
            pdf_path, page_idx, page_w_mm, page_h_mm, tile_x0, tile_y0, tile_x1, tile_y1, SIM_DPI, known_spots,
            base_plate_covs=base_plate_covs,
        ),
    )

    local_slices: dict[str, PlateTileSlice | None] = {}
    if mode in ("after", "diff"):
        for p in selected_plates:
            if p not in sim_plate_set:
                continue
            local_slices[p] = tile_cache.get_or_compute_sim(
                raw_key, raw_tile, p, sim_params, params_key, local_neg, compute_haze=True
            )

    px_per_mm = SIM_DPI / 25.4
    world_ox = int(round(tile_x0 * px_per_mm))
    world_oy = int(round(tile_y0 * px_per_mm))
    rgb = _composite_subtile_rgb(
        raw_tile,
        local_slices,
        0,
        raw_tile.height,
        0,
        raw_tile.width,
        selected_plates,
        sim_plate_set,
        inks,
        mode,
        mono,
        world_origin_px=(world_ox, world_oy),
    )

    dst_h, dst_w = _scale_dims_to_max_px(rgb.shape[0], rgb.shape[1], max_px)
    if dst_w != rgb.shape[1] or dst_h != rgb.shape[0]:
        rgb = cv2.resize(rgb, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
    return rgb


def try_get_cached_world_tile_layer_png(
    tile_cache: SimTileCache,
    page_idx: int,
    tx: int,
    ty: int,
    mode: str,
    inks: dict[str, InkInfo],
    enabled_plates: list[str] | None,
    mono: bool,
    max_px: int,
) -> bytes | None:
    """`mode == "before"` 単版 PNG がキャッシュ済みならスレッドプール不要で即返す。"""
    if mode != "before":
        return None
    all_ink_names = list(inks.keys()) if inks else list(PROCESS_INKS)
    selected_plates = (
        all_ink_names if enabled_plates is None else [p for p in enabled_plates if p in all_ink_names]
    )
    if len(selected_plates) != 1:
        return None
    pname = selected_plates[0]
    cached_png = tile_cache.get_layer_png((page_idx, tx, ty, "before", pname, bool(mono), 0))
    if cached_png is None:
        cached_png = tile_cache.get_layer_png((page_idx, tx, ty, "before", pname, bool(mono), int(max_px)))
    return cached_png


def render_world_tile_layer_png(
    *,
    pdf_path: Path,
    page_idx: int,
    page_w_mm: float,
    page_h_mm: float,
    tx: int,
    ty: int,
    mode: Literal["before", "after", "diff", "diff_marks"],
    sim_params: SimParams,
    neg_boxes: list[tuple[float, float, float, float]],
    tile_cache: SimTileCache,
    inks: dict[str, InkInfo],
    enabled_plates: list[str] | None = None,
    sim_plates: list[str] | None = None,
    mono: bool = False,
    max_px: int = 1536,
    base_plate_covs: dict[str, np.ndarray] | None = None,
) -> bytes:
    """固定 24mm ワールドタイル (tx, ty) を高速 PNG エンコードして返す。

    - 単版 before/after: 1ch uint8 縮小 -> グレースケール/インデックスカラー PNG
    - 単版/複数版 diff_marks: 背景なしの透過 4 色インデックス PNG（クライアント側 0ms 版切替用）
    - diff: 淡色背景 + 青(欠落)/水色(カスレ)/赤(潰れ) の RGB PNG（後方互換）
    """
    all_ink_names = list(inks.keys()) if inks else list(PROCESS_INKS)
    selected_plates = (
        all_ink_names if enabled_plates is None else [p for p in enabled_plates if p in all_ink_names]
    )

    tile_x0 = tx * WORLD_TILE_MM
    tile_y0 = ty * WORLD_TILE_MM
    tile_x1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
    tile_y1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)

    if mode == "diff_marks":
        if tile_x1 <= tile_x0 or tile_y1 <= tile_y0 or not selected_plates:
            return encode_empty_diff_marks_png(16, 16)
        sim_plate_set = set(all_ink_names) if sim_plates is None else set(sim_plates)
        known_spots = [name for name, info in inks.items() if info.kind == "spot"]
        norm_neg, params_key = _normalize_neg_and_params(sim_params, neg_boxes)
        local_neg = tuple(
            b
            for b in norm_neg
            if b[2] > tile_x0 - 2.0 and b[0] < tile_x1 + 2.0 and b[3] > tile_y0 - 2.0 and b[1] < tile_y1 + 2.0
        )
        raw_key = ("raw_tile", page_idx, tx, ty)
        raw_tile = tile_cache.get_or_compute_raw(
            raw_key,
            lambda: _extract_raw_rect_tile(
                pdf_path, page_idx, page_w_mm, page_h_mm, tile_x0, tile_y0, tile_x1, tile_y1, SIM_DPI, known_spots,
                base_plate_covs=base_plate_covs,
            ),
        )
        h, w = raw_tile.height, raw_tile.width
        dst_h, dst_w = _scale_dims_to_max_px(h, w, max_px)

        any_haze_u8 = np.zeros((h, w), dtype=np.uint8)
        any_drop_u8 = np.zeros((h, w), dtype=np.uint8)
        any_fill_u8 = np.zeros((h, w), dtype=np.uint8)
        for p in selected_plates:
            if p not in sim_plate_set:
                continue
            ps = tile_cache.get_or_compute_sim(
                raw_key, raw_tile, p, sim_params, params_key, local_neg, compute_haze=True
            )
            if ps is None:
                continue
            haze_arr = ps.haze if ps.haze is not None else _ensure_slice_haze(raw_tile, p, ps, sim_params, local_neg)
            cv2.bitwise_or(any_haze_u8, cv2.threshold(haze_arr, 29, 255, cv2.THRESH_BINARY)[1], dst=any_haze_u8)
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
        return build_diff_marks_png(any_haze_u8, any_drop_u8, any_fill_u8, dst_w, dst_h)

    if mode in ("before", "after") and len(selected_plates) == 1:
        if tile_x1 <= tile_x0 or tile_y1 <= tile_y0:
            return encode_single_plate_png(np.zeros((16, 16), dtype=np.uint8), (255, 255, 255), mono=mono)

        pname = selected_plates[0]
        if mode == "before":
            # リサイズなし (eff_max_key=0) キャッシュを優先チェック（1200dpi=1134px <= 1536px で 100% ヒット）
            cached_png = tile_cache.get_layer_png((page_idx, tx, ty, "before", pname, bool(mono), 0))
            if cached_png is None:
                cached_png = tile_cache.get_layer_png((page_idx, tx, ty, "before", pname, bool(mono), int(max_px)))
            if cached_png is not None:
                return cached_png

        disp_rgb = _plate_display_rgb(inks, pname)
        if not mono and disp_rgb == (255, 255, 255):
            scale_px = (BEFORE_TILE_DPI if (mode == "before" and is_mupdf_spot_available()) else SIM_DPI) / 25.4
            h_est, w_est = _scale_dims_to_max_px(
                max(1, int(round((tile_y1 - tile_y0) * scale_px))),
                max(1, int(round((tile_x1 - tile_x0) * scale_px))),
                max_px,
            )
            return encode_white_plate_png(h_est, w_est)

        sim_plate_set = set(all_ink_names) if sim_plates is None else set(sim_plates)
        known_spots = [name for name, info in inks.items() if info.kind == "spot"]
        norm_neg, params_key = _normalize_neg_and_params(sim_params, neg_boxes)
        local_neg = tuple(
            b
            for b in norm_neg
            if b[2] > tile_x0 - 2.0 and b[0] < tile_x1 + 2.0 and b[3] > tile_y0 - 2.0 and b[1] < tile_y1 + 2.0
        )
        raw_key = ("raw_tile", page_idx, tx, ty)
        if mode == "before" and is_mupdf_spot_available():
            raw_tile = tile_cache.get_raw(raw_key)
            if raw_tile is None:
                raw_tile = tile_cache.get_raw(("before_tile", page_idx, tx, ty))
            if raw_tile is None:
                b_plates, (bw_px, bh_px) = render_rect_plates_mupdf(
                    pdf_path,
                    page_idx,
                    BEFORE_TILE_DPI,
                    clip_mm=(tile_x0, tile_y0, tile_x1, tile_y1),
                    disable_aa=True,
                )
                crops = {
                    pn: arr for pn, arr in b_plates.items() if int(cv2.minMaxLoc(arr)[1]) > 0
                }
                raw_tile = RawMultiPlateTile(
                    height=bh_px,
                    width=bw_px,
                    dpi=BEFORE_TILE_DPI,
                    pad_box=(tile_x0, tile_y0, tile_x1, tile_y1),
                    crop_box=(0, 0, bw_px, bh_px),
                    padded_plates={},
                    before_crops=crops,
                )
                tile_cache.put_raw(("before_tile", page_idx, tx, ty), raw_tile)
        else:
            raw_tile = tile_cache.get_or_compute_raw(
                raw_key,
                lambda: _extract_raw_rect_tile(
                    pdf_path, page_idx, page_w_mm, page_h_mm, tile_x0, tile_y0, tile_x1, tile_y1, SIM_DPI, known_spots,
                    base_plate_covs=base_plate_covs,
                ),
            )

        cov_u8: np.ndarray | None
        if mode == "after" and pname in sim_plate_set:
            ps = tile_cache.get_or_compute_sim(
                raw_key, raw_tile, pname, sim_params, params_key, local_neg, compute_haze=True
            )
            if ps is None:
                cov_u8 = None
            else:
                px_per_mm = SIM_DPI / 25.4
                haze_arr = ps.haze if ps.haze is not None else _ensure_slice_haze(raw_tile, pname, ps, sim_params, local_neg)
                cov_u8 = _apply_haze_to_coverage_u8(
                    ps.after,
                    haze_arr,
                    ps.neg_haze,
                    world_origin_px=(int(round(tile_x0 * px_per_mm)), int(round(tile_y0 * px_per_mm))),
                )
        else:
            cov_u8 = raw_tile.before_crops.get(pname)

        h, w = raw_tile.height, raw_tile.width
        dst_h, dst_w = _scale_dims_to_max_px(h, w, max_px)

        if cov_u8 is None:
            out_png = encode_uniform_plate_png(dst_h, dst_w, 0, disp_rgb, mono=mono)
        else:
            min_v, max_v, _, _ = cv2.minMaxLoc(cov_u8)
            if min_v == max_v:
                out_png = encode_uniform_plate_png(dst_h, dst_w, int(min_v), disp_rgb, mono=mono)
            else:
                if dst_w != w or dst_h != h:
                    interp = cv2.INTER_LINEAR if max(h, w) < max(dst_w, dst_h) * 2 else cv2.INTER_AREA
                    cov_u8 = cv2.resize(cov_u8, (dst_w, dst_h), interpolation=interp)
                out_png = encode_single_plate_png(cov_u8, disp_rgb, mono=mono)

        if mode == "before":
            eff_max_key = 0 if (dst_h == h and dst_w == w) else int(max_px)
            tile_cache.put_layer_png((page_idx, tx, ty, "before", pname, bool(mono), eff_max_key), out_png)
        return out_png

    if mode == "diff" and selected_plates:
        if tile_x1 <= tile_x0 or tile_y1 <= tile_y0:
            return encode_fast_png(np.full((16, 16, 3), 255, dtype=np.uint8), color_type=2)

        sim_plate_set = set(all_ink_names) if sim_plates is None else set(sim_plates)
        known_spots = [name for name, info in inks.items() if info.kind == "spot"]
        norm_neg, params_key = _normalize_neg_and_params(sim_params, neg_boxes)
        local_neg = tuple(
            b
            for b in norm_neg
            if b[2] > tile_x0 - 2.0 and b[0] < tile_x1 + 2.0 and b[3] > tile_y0 - 2.0 and b[1] < tile_y1 + 2.0
        )
        raw_key = ("raw_tile", page_idx, tx, ty)
        raw_tile = tile_cache.get_or_compute_raw(
            raw_key,
            lambda: _extract_raw_rect_tile(
                pdf_path, page_idx, page_w_mm, page_h_mm, tile_x0, tile_y0, tile_x1, tile_y1, SIM_DPI, known_spots,
                base_plate_covs=base_plate_covs,
            ),
        )

        h, w = raw_tile.height, raw_tile.width
        dst_h, dst_w = _scale_dims_to_max_px(h, w, max_px)

        any_haze_u8 = np.zeros((h, w), dtype=np.uint8)
        any_drop_u8 = np.zeros((h, w), dtype=np.uint8)
        any_fill_u8 = np.zeros((h, w), dtype=np.uint8)
        for p in selected_plates:
            if p not in sim_plate_set:
                continue
            ps = tile_cache.get_or_compute_sim(
                raw_key, raw_tile, p, sim_params, params_key, local_neg, compute_haze=True
            )
            if ps is None:
                continue
            haze_arr = ps.haze if ps.haze is not None else _ensure_slice_haze(raw_tile, p, ps, sim_params, local_neg)
            cv2.bitwise_or(any_haze_u8, cv2.threshold(haze_arr, 29, 255, cv2.THRESH_BINARY)[1], dst=any_haze_u8)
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

        def _resized_cov(pname: str) -> np.ndarray | int | None:
            bc = raw_tile.before_crops.get(pname)
            if bc is None:
                return None
            min_v, max_v, _, _ = cv2.minMaxLoc(bc)
            if min_v == max_v:
                return int(min_v)
            if dst_w != w or dst_h != h:
                return cv2.resize(bc, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
            return bc

        out = _composite_diff_bg_rgb(_resized_cov, selected_plates, inks, dst_h, dst_w, mono)
        out[_downsample_mask_preserve_any(any_haze_u8, dst_w, dst_h)] = (96, 165, 250)
        out[_downsample_mask_preserve_any(any_drop_u8, dst_w, dst_h)] = (37, 99, 235)
        out[_downsample_mask_preserve_any(any_fill_u8, dst_w, dst_h)] = (239, 68, 68)
        return encode_fast_png(out, color_type=2)

    rgb = render_world_tile_layer(
        pdf_path=pdf_path,
        page_idx=page_idx,
        page_w_mm=page_w_mm,
        page_h_mm=page_h_mm,
        tx=tx,
        ty=ty,
        mode="diff" if mode == "diff_marks" else mode,
        sim_params=sim_params,
        neg_boxes=neg_boxes,
        tile_cache=tile_cache,
        inks=inks,
        enabled_plates=enabled_plates,
        sim_plates=sim_plates,
        mono=mono,
        max_px=max_px,
        base_plate_covs=base_plate_covs,
    )
    return encode_fast_png(rgb, color_type=2)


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
