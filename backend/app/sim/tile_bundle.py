"""24mm ワールドタイル一括準備 (`prepare_world_tiles`) およびバイナリバンドル生成 (`build_world_tiles_bundle`)。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import struct
import sys
from typing import Callable, Literal

import cv2
import numpy as np

from ..model import PROCESS_INKS, InkInfo
from ..render import (
    encode_single_plate_png,
    encode_uniform_plate_png,
    find_ghostscript,
    is_mupdf_spot_available,
    is_white_ink_name,
    render_rect_plates_mupdf,
    render_super_tile_crops_mupdf,
)
from .engine import SIM_DPI, cv2_single_thread_pool_guard
from .presets import SimParams
from .tile_base_sim import _scale_dims_to_max_px
from .tile_cache import (
    BEFORE_TILE_DPI,
    BEFORE_TILE_MED_DPI,
    WORLD_TILE_MM,
    PlateTileSlice,
    RawMultiPlateTile,
    SimTileCache,
    _apply_haze_to_coverage_u8,
    _ensure_slice_haze,
    _is_desktop_mode,
    _normalize_neg_and_params,
    _plate_display_rgb,
)
from .tile_composite import build_diff_marks_png_from_sim
from .tile_extract import (
    _compute_tile_hint_from_base_covs,
    _ensure_exact_raw_tiles,
    _warm_sim_slices_parallel,
)


def _normalize_before_dpi(before_dpi: float | None) -> float:
    if before_dpi is not None and float(before_dpi) <= 750.0:
        return BEFORE_TILE_MED_DPI
    return BEFORE_TILE_DPI


def _encode_cov_plate_png(
    arr: np.ndarray,
    dw: int,
    dh: int,
    rgb: tuple[int, int, int],
    is_mono: bool,
) -> bytes:
    """1版網%配列を均一色ファストパスまたはリサイズ付き単版 PNG へエンコードする。"""
    h0, w0 = arr.shape
    min_v, max_v = cv2.minMaxLoc(arr)[:2]
    if min_v == max_v:
        return encode_uniform_plate_png(dh, dw, int(min_v), rgb, mono=is_mono)
    # 純2値（0 / 255 のみ）の版は INTER_NEAREST + known_binary 1-bit PNG で ~5x 高速＆シャープ
    is_bin = (not is_mono) and cv2.countNonZero(cv2.inRange(arr, 1, 254)) == 0
    if dw != w0 or dh != h0:
        if is_bin:
            arr = cv2.resize(arr, (dw, dh), interpolation=cv2.INTER_NEAREST)
        else:
            interp = cv2.INTER_LINEAR if max(h0, w0) < max(dh, dw) * 2 else cv2.INTER_AREA
            arr = cv2.resize(arr, (dw, dh), interpolation=interp)
    return encode_single_plate_png(arr, rgb, mono=is_mono, known_binary=is_bin)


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
            def _enc_tile_png(
                item: tuple[tuple, np.ndarray, int, int, tuple[int, int, int], bool],
            ) -> tuple[tuple, bytes]:
                lk, arr, dw, dh, rgb, is_mono = item
                return lk, _encode_cov_plate_png(arr, dw, dh, rgb, is_mono)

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
    job_id: str | None = None,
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

    # デスクトップモード時は永続ワーカープールで MuPDF + Sim + PNG を完全並列実行
    if (
        job_id is not None
        and _is_desktop_mode()
        and is_mupdf_spot_available()
        and len(tile_jobs) >= 2
    ):
        from . import tile_cache as _tc_mod, tile_extract as _te_mod
        from .worker_pool import get_worker_pool, is_worker_pool_enabled

        tr_mod = sys.modules.get("app.sim.tile_renderer")
        not_monkeypatched = tr_mod is None or (
            getattr(tr_mod, "_extract_raw_rect_tile", None) is _te_mod._extract_raw_rect_tile
            and getattr(tr_mod, "_compute_single_plate_sim_slice", None) is _tc_mod._compute_single_plate_sim_slice
        )
        if not_monkeypatched and is_worker_pool_enabled():
            pool = get_worker_pool()
            if pool is not None:
                try:
                    _report(15, "separate")
                    ink_rgb_map = {n: _plate_display_rgb(inks, n) for n in all_ink_names}
                    w_meta, w_pngs = pool.run_bundle(
                        job_id=job_id,
                        pdf_path=pdf_path,
                        page_idx=page_idx,
                        page_w_mm=page_w_mm,
                        page_h_mm=page_h_mm,
                        coords=[(j[0], j[1]) for j in tile_jobs],
                        sim_params=sim_params,
                        norm_neg=norm_neg,
                        layers=layers,
                        all_ink_names=all_ink_names,
                        sim_plates=sim_plate_set,
                        ink_rgb=ink_rgb_map,
                        known_spots=known_spots,
                        before_dpi=eff_before_dpi,
                        max_px=max_px,
                        force=force,
                        only_before=only_before,
                        base_plate_covs=base_plate_covs,
                    )
                    used_dpi = eff_before_dpi if only_before else SIM_DPI
                    tiles_header_w: dict[str, dict] = {}
                    png_chunks_w: list[bytes] = []
                    offset_w = 0
                    for j in tile_jobs:
                        tkey = f"{j[0]}_{j[1]}"
                        meta = w_meta.get(tkey)
                        if meta is None:
                            continue
                        entry_w = {
                            **meta,
                            "before": {},
                            "after": {},
                            "diff_marks": {},
                        }
                        for kind in ("before", "after", "diff_marks"):
                            bucket = entry_w[kind]
                            for pname in meta["active_plates"]:
                                pb = w_pngs.get((tkey, kind, pname))
                                if pb is not None:
                                    ln = len(pb)
                                    bucket[pname] = [offset_w, ln]
                                    png_chunks_w.append(pb)
                                    offset_w += ln
                        tiles_header_w[tkey] = entry_w
                    header_bytes_w = json.dumps(
                        {"dpi": int(round(used_dpi)), "tiles": tiles_header_w},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ).encode("utf-8")
                    _report(100, "done")
                    return struct.pack(">I", len(header_bytes_w)) + header_bytes_w + b"".join(png_chunks_w)
                except Exception:  # noqa: BLE001
                    pass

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
            return tkey, "before", pname, lkey, _encode_cov_plate_png(arr, dw, dh, rgb, is_mono)

        if kind == "after":
            _, tkey, pname, ps, rt, local_neg, dw, dh, rgb, is_mono, world_origin = job_item
            haze_arr = ps.haze if ps.haze is not None else _ensure_slice_haze(rt, pname, ps, sim_params, local_neg)
            cov_u8 = _apply_haze_to_coverage_u8(ps.after, haze_arr, ps.neg_haze, world_origin)
            return tkey, "after", pname, None, _encode_cov_plate_png(cov_u8, dw, dh, rgb, is_mono)

        _, tkey, pname, ps, rt, local_neg, dw, dh = job_item
        haze_arr = ps.haze if ps.haze is not None else _ensure_slice_haze(rt, pname, ps, sim_params, local_neg)
        png = build_diff_marks_png_from_sim(ps.before, ps.after, haze_arr, dw, dh)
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
