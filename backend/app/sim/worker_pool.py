"""永続シャーディング型マルチプロセス前処理・物理シミュレーションワーカープール（最大 12 コア）。

- 各ワーカープロセスは独立した PyMuPDF `fz_context`・Python インタプリタ（GIL なし）・
  OpenCV シングルスレッド (`cv2.setNumThreads(1)`) を保持し、専用 `multiprocessing.Pipe` で直接通信する。
- 生分版タイル・文字構造メタデータ (`hole_meta` / `breakup_meta`)・見当ズレ接触シームはすべてワーカー側 RAM に常駐させ、
  ベース版 (`base_covs`) は親側で `< 0.5 ms` で軽量ヒント (`active_plates`, `tight_mm`, `collar_box`) に変換して送る
  （`base_covs` のワーカー複製・圧縮転送ゼロ！）。
- `TC_DISABLE_WORKER_POOL=1` や spawn 失敗、テストでのモンキーパッチ検出時は自動的にインプロセス処理へフォールバックする。
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass, field
import math
import multiprocessing
from multiprocessing.connection import Connection
import os
from pathlib import Path
import sys
import threading
import zlib
from typing import Any

import cv2
import numpy as np

from ..render import (
    clear_mupdf_sep_cache,
    encode_single_plate_png,
    encode_uniform_plate_png,
    is_mupdf_spot_available,
    is_white_ink_name,
    render_rect_plates_mupdf,
    render_strip_plates_mupdf,
    render_super_tile_crops_mupdf,
    warm_cached_page,
)
from .presets import SimParams
from .registration import (
    _detect_tile_seam_anchored,
    _extract_reg_tiles_batched,
    encode_reg_gap_overlay_png,
    get_reg_tile_overlay_png,
)
from .registration_cache import RegistrationAnalysisCacheEntry, RegistrationCache
from .tile_base_sim import _scale_dims_to_max_px
from .tile_cache import (
    RAW_TILE_PAD_MM,
    WORLD_TILE_MM,
    RawMultiPlateTile,
    SimTileCache,
    _apply_haze_to_coverage_u8,
    _ensure_slice_haze,
    _normalize_neg_and_params,
)
from .tile_composite import build_diff_marks_png_from_sim
from .tile_extract import _build_raw_tile_from_padded, _compute_tile_hint_from_base_covs

MM_TO_PT: float = 72.0 / 25.4


# ---------------------------------------------------------------------------
# 親プロセス側: base_covs から軽量タイルヒント (< 0.5 ms) & 片側カラー矩形を計算
# ---------------------------------------------------------------------------

def _parent_tile_hints(
    base_covs: dict[str, np.ndarray] | None,
    page_w_mm: float,
    page_h_mm: float,
    coords: list[tuple[int, int]],
    *,
    pad_mm: float,
    safety_mm: float,
    target_plates: set[str] | None = None,
) -> dict[tuple[int, int], tuple[set[str], tuple[float, float, float, float] | None]]:
    if not base_covs:
        return {}
    out: dict[tuple[int, int], tuple[set[str], tuple[float, float, float, float] | None]] = {}
    for tx, ty in coords:
        px0 = max(0.0, tx * WORLD_TILE_MM - pad_mm)
        py0 = max(0.0, ty * WORLD_TILE_MM - pad_mm)
        px1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM + pad_mm)
        py1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM + pad_mm)
        hint, tight = _compute_tile_hint_from_base_covs(
            base_covs, page_w_mm, page_h_mm, px0, py0, px1, py1,
            safety_mm=safety_mm, target_plates=target_plates,
        )
        out[(tx, ty)] = (hint, tight)
    return out


def _compute_edge_collar_box(
    tx: int,
    ty: int,
    page_w_mm: float,
    page_h_mm: float,
    coord_set: set[tuple[int, int]],
    base_covs: dict[str, np.ndarray] | None,
    plates_here: list[str],
    collar_mm: float = 2.5,
    edge_check_mm: float = 0.5,
) -> tuple[float, float, float, float]:
    """隣接タイルが存在し、かつ境界 0.5mm 以内にインキが触れている辺だけに 2.5mm カラーを付与する。"""
    tx0 = tx * WORLD_TILE_MM
    ty0 = ty * WORLD_TILE_MM
    tx1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
    ty1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)

    need_l = any((tx - 1, ty + dy) in coord_set for dy in (-1, 0, 1))
    need_r = any((tx + 1, ty + dy) in coord_set for dy in (-1, 0, 1))
    need_t = any((tx + dx, ty - 1) in coord_set for dx in (-1, 0, 1))
    need_b = any((tx + dx, ty + 1) in coord_set for dx in (-1, 0, 1))

    if base_covs and (need_l or need_r or need_t or need_b):
        has_l = has_r = has_t = has_b = False
        for pname in plates_here:
            cov = base_covs.get(pname)
            if cov is None or cov.size == 0:
                continue
            bh, bw = cov.shape
            sx = bw / max(page_w_mm, 1e-6)
            sy = bh / max(page_h_mm, 1e-6)
            ix0 = max(0, min(bw - 1, int(math.floor(tx0 * sx))))
            ix1 = max(ix0 + 1, min(bw, int(math.ceil(tx1 * sx))))
            iy0 = max(0, min(bh - 1, int(math.floor(ty0 * sy))))
            iy1 = max(iy0 + 1, min(bh, int(math.ceil(ty1 * sy))))
            if need_l and not has_l:
                ex1 = max(ix0 + 1, min(bw, int(math.ceil((tx0 + edge_check_mm) * sx))))
                if cv2.minMaxLoc(cov[iy0:iy1, ix0:ex1])[1] > 0:
                    has_l = True
            if need_r and not has_r:
                ex0 = max(0, min(ix1 - 1, int(math.floor((tx1 - edge_check_mm) * sx))))
                if cv2.minMaxLoc(cov[iy0:iy1, ex0:ix1])[1] > 0:
                    has_r = True
            if need_t and not has_t:
                ey1 = max(iy0 + 1, min(bh, int(math.ceil((ty0 + edge_check_mm) * sy))))
                if cv2.minMaxLoc(cov[iy0:ey1, ix0:ix1])[1] > 0:
                    has_t = True
            if need_b and not has_b:
                ey0 = max(0, min(iy1 - 1, int(math.floor((ty1 - edge_check_mm) * sy))))
                if cv2.minMaxLoc(cov[ey0:iy1, ix0:ix1])[1] > 0:
                    has_b = True
        need_l, need_r, need_t, need_b = need_l and has_l, need_r and has_r, need_t and has_t, need_b and has_b

    return (
        max(0.0, tx0 - collar_mm) if need_l else tx0,
        max(0.0, ty0 - collar_mm) if need_t else ty0,
        min(page_w_mm, tx1 + collar_mm) if need_r else tx1,
        min(page_h_mm, ty1 + collar_mm) if need_b else ty1,
    )


# ---------------------------------------------------------------------------
# ワーカープロセス本体
# ---------------------------------------------------------------------------

@dataclass
class _WorkerJobState:
    pdf_path: Path | None = None
    sim_tile_cache: SimTileCache = field(default_factory=SimTileCache)
    reg_cache: RegistrationCache = field(default_factory=RegistrationCache)


def _extract_raw_with_hint(
    pdf_path: Path,
    page_idx: int,
    page_w_mm: float,
    page_h_mm: float,
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
    dpi: float,
    active_hint: set[str] | None,
    tight_mm: tuple[float, float, float, float] | None,
    target_plates: set[str] | None = None,
) -> RawMultiPlateTile:
    px0 = max(0.0, rx0 - RAW_TILE_PAD_MM)
    py0 = max(0.0, ry0 - RAW_TILE_PAD_MM)
    px1 = min(page_w_mm, rx1 + RAW_TILE_PAD_MM)
    py1 = min(page_h_mm, ry1 + RAW_TILE_PAD_MM)
    ext_set = frozenset(target_plates) if target_plates is not None else None

    if active_hint is not None and len(active_hint) == 0:
        scale = float(dpi) / 25.4
        tw = max(1, int(round((rx1 - rx0) * scale)))
        th = max(1, int(round((ry1 - ry0) * scale)))
        return RawMultiPlateTile(
            height=th, width=tw, dpi=dpi,
            pad_box=(px0, py0, px1, py1), crop_box=(0, 0, tw, th),
            padded_plates={}, before_crops={}, extracted_plates=ext_set,
        )

    eff_hint = active_hint
    if target_plates is not None:
        eff_hint = (active_hint & target_plates) if active_hint is not None else set(target_plates)

    tile_area = max((px1 - px0) * (py1 - py0), 1e-6)
    use_tight = (
        tight_mm is not None
        and ((tight_mm[2] - tight_mm[0]) * (tight_mm[3] - tight_mm[1])) < 0.72 * tile_area
    )
    if use_tight and tight_mm is not None:
        sub_plates, (sw, sh) = render_rect_plates_mupdf(
            pdf_path, page_idx, dpi, clip_mm=tight_mm, active_plates_hint=eff_hint
        )
        scale = float(dpi) / 72.0
        full_w = max(1, int(round(page_w_mm * MM_TO_PT * scale)))
        full_h = max(1, int(round(page_h_mm * MM_TO_PT * scale)))
        pbx0 = max(0, min(full_w - 1, int(math.floor(px0 * MM_TO_PT * scale))))
        pby0 = max(0, min(full_h - 1, int(math.floor(py0 * MM_TO_PT * scale))))
        pbx1 = max(pbx0 + 1, min(full_w, int(math.ceil(px1 * MM_TO_PT * scale))))
        pby1 = max(pby0 + 1, min(full_h, int(math.ceil(py1 * MM_TO_PT * scale))))
        sbx0 = max(0, min(full_w - 1, int(math.floor(tight_mm[0] * MM_TO_PT * scale))))
        sby0 = max(0, min(full_h - 1, int(math.floor(tight_mm[1] * MM_TO_PT * scale))))
        pad_w = pbx1 - pbx0
        pad_h = pby1 - pby0
        ox = max(0, sbx0 - pbx0)
        oy = max(0, sby0 - pby0)
        cw = min(sw, max(0, pad_w - ox))
        ch = min(sh, max(0, pad_h - oy))
        raw_plates: dict[str, np.ndarray] = {}
        for pname, sarr in sub_plates.items():
            if cv2.minMaxLoc(sarr)[1] == 0:
                continue
            canvas = np.zeros((pad_h, pad_w), dtype=np.uint8)
            if cw > 0 and ch > 0:
                canvas[oy : oy + ch, ox : ox + cw] = sarr[:ch, :cw]
            raw_plates[pname] = canvas
        if not raw_plates:
            raw_plates["Black"] = np.zeros((pad_h, pad_w), dtype=np.uint8)
    else:
        raw_plates, (pw, ph) = render_rect_plates_mupdf(
            pdf_path, page_idx, dpi, clip_mm=(px0, py0, px1, py1), active_plates_hint=eff_hint
        )
        if not raw_plates:
            raw_plates["Black"] = np.zeros((ph, pw), dtype=np.uint8)

    return _build_raw_tile_from_padded(
        raw_plates, px0, py0, px1, py1, rx0, ry0, rx1, ry1, dpi,
        copy_slices=False, extracted_plates=ext_set,
    )


def _worker_handle_bundle_shard(job: _WorkerJobState, req: dict[str, Any]) -> dict[str, Any]:
    pdf_path = Path(req["pdf_path"])
    job.pdf_path = pdf_path
    page_idx = int(req["page_idx"])
    page_w_mm = float(req["page_w_mm"])
    page_h_mm = float(req["page_h_mm"])
    coords: list[tuple[int, int]] = req["coords"]
    tile_hints_in: dict[tuple[int, int], tuple[set[str], tuple[float, float, float, float] | None]] = req["tile_hints"]
    sim_params = SimParams.from_dict(req["sim_params"])
    norm_neg: tuple = req["norm_neg"]
    _, params_key = _normalize_neg_and_params(sim_params, list(norm_neg))
    layers: set[str] = set(req["layers"])
    all_ink_names: list[str] = req["all_ink_names"]
    sim_plate_set: set[str] = set(req["sim_plates"])
    ink_rgb: dict[str, tuple[int, int, int]] = req["ink_rgb"]
    eff_before_dpi = float(req["before_dpi"])
    max_px = int(req["max_px"])
    force = bool(req["force"])
    only_before = bool(req["only_before"])

    need_before = "before" in layers
    need_after = "after" in layers
    need_diff = "diff_marks" in layers
    tile_cache = job.sim_tile_cache

    tile_jobs: list[tuple[int, int, float, float, float, float, tuple, tuple]] = []
    for tx, ty in coords:
        tx0 = tx * WORLD_TILE_MM
        ty0 = ty * WORLD_TILE_MM
        tx1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
        ty1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)
        if tx1 <= tx0 or ty1 <= ty0:
            continue
        local_neg = tuple(
            b for b in norm_neg
            if b[2] > tx0 - 2.0 and b[0] < tx1 + 2.0 and b[3] > ty0 - 2.0 and b[1] < ty1 + 2.0
        )
        tile_jobs.append((tx, ty, tx0, ty0, tx1, ty1, local_neg, ("raw_tile", page_idx, tx, ty)))

    if force and tile_jobs:
        tile_cache.invalidate_tiles(page_idx, [(j[0], j[1]) for j in tile_jobs])

    raw_tiles_map: dict[tuple, RawMultiPlateTile] = {}
    if only_before and is_mupdf_spot_available():
        use_med = eff_before_dpi <= 750.0
        cache_tag = "before_tile_600" if use_med else "before_tile"
        missing_before = []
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

        if missing_before:
            disable_aa = not use_med
            if len(missing_before) == 1:
                tx, ty, tx0_m, ty0_m, tx1_m, ty1_m, _, raw_key = missing_before[0]
                ht = tile_hints_in.get((tx, ty))
                grp_hint = ht[0] if ht is not None else set(all_ink_names)
                if not grp_hint:
                    sc = eff_before_dpi / 25.4
                    tw = max(1, int(round((tx1_m - tx0_m) * sc)))
                    th = max(1, int(round((ty1_m - ty0_m) * sc)))
                    rt = RawMultiPlateTile(
                        height=th, width=tw, dpi=eff_before_dpi,
                        pad_box=(tx0_m, ty0_m, tx1_m, ty1_m), crop_box=(0, 0, tw, th),
                        padded_plates={}, before_crops={},
                    )
                else:
                    t_plates, (tw, th) = render_rect_plates_mupdf(
                        pdf_path, page_idx, eff_before_dpi,
                        clip_mm=(tx0_m, ty0_m, tx1_m, ty1_m),
                        active_plates_hint=grp_hint,
                        disable_aa=disable_aa,
                    )
                    crops = {pn: sub for pn, sub in t_plates.items() if cv2.minMaxLoc(sub)[1] > 0}
                    rt = RawMultiPlateTile(
                        height=th, width=tw, dpi=eff_before_dpi,
                        pad_box=(tx0_m, ty0_m, tx1_m, ty1_m), crop_box=(0, 0, tw, th),
                        padded_plates={}, before_crops=crops,
                    )
                tile_cache.put_raw((cache_tag, page_idx, tx, ty), rt)
                raw_tiles_map[raw_key] = rt
            else:
                # スーパータイル単位で一括抽出（対角コーナーなど疎な bounding box は個別描画して 5×2 爆膨を防止）
                ux0 = min(j[2] for j in missing_before)
                uy0 = min(j[3] for j in missing_before)
                ux1 = max(j[4] for j in missing_before)
                uy1 = max(j[5] for j in missing_before)
                min_tx = min(j[0] for j in missing_before)
                max_tx = max(j[0] for j in missing_before)
                min_ty = min(j[1] for j in missing_before)
                max_ty = max(j[1] for j in missing_before)
                bbox_tiles = (max_tx - min_tx + 1) * (max_ty - min_ty + 1)
                if bbox_tiles > 2 * len(missing_before):
                    for tx, ty, tx0_m, ty0_m, tx1_m, ty1_m, _, raw_key in missing_before:
                        ht = tile_hints_in.get((tx, ty))
                        grp_hint = ht[0] if ht is not None else set(all_ink_names)
                        if not grp_hint:
                            sc = eff_before_dpi / 25.4
                            tw = max(1, int(round((tx1_m - tx0_m) * sc)))
                            th = max(1, int(round((ty1_m - ty0_m) * sc)))
                            rt = RawMultiPlateTile(
                                height=th, width=tw, dpi=eff_before_dpi,
                                pad_box=(tx0_m, ty0_m, tx1_m, ty1_m), crop_box=(0, 0, tw, th),
                                padded_plates={}, before_crops={},
                            )
                        else:
                            t_plates, (tw, th) = render_rect_plates_mupdf(
                                pdf_path, page_idx, eff_before_dpi,
                                clip_mm=(tx0_m, ty0_m, tx1_m, ty1_m),
                                active_plates_hint=grp_hint,
                                disable_aa=disable_aa,
                            )
                            crops = {pn: sub for pn, sub in t_plates.items() if cv2.minMaxLoc(sub)[1] > 0}
                            rt = RawMultiPlateTile(
                                height=th, width=tw, dpi=eff_before_dpi,
                                pad_box=(tx0_m, ty0_m, tx1_m, ty1_m), crop_box=(0, 0, tw, th),
                                padded_plates={}, before_crops=crops,
                            )
                        tile_cache.put_raw((cache_tag, page_idx, tx, ty), rt)
                        raw_tiles_map[raw_key] = rt
                else:
                    tile_plate_hints: dict[tuple[int, int], set[str]] | None = None
                    if tile_hints_in:
                        union_hint: set[str] = set()
                        tile_plate_hints = {}
                        for tx, ty, *_ in missing_before:
                            thint = tile_hints_in.get((tx, ty), (set(all_ink_names), None))[0]
                            tile_plate_hints[(tx, ty)] = thint
                            union_hint.update(thint)
                    else:
                        union_hint = set(all_ink_names)

                    if not union_hint:
                        sc = eff_before_dpi / 25.4
                        for tx, ty, tx0_m, ty0_m, tx1_m, ty1_m, _, raw_key in missing_before:
                            tw = max(1, int(round((tx1_m - tx0_m) * sc)))
                            th = max(1, int(round((ty1_m - ty0_m) * sc)))
                            empty_rt = RawMultiPlateTile(
                                height=th, width=tw, dpi=eff_before_dpi,
                                pad_box=(tx0_m, ty0_m, tx1_m, ty1_m), crop_box=(0, 0, tw, th),
                                padded_plates={}, before_crops={},
                            )
                            tile_cache.put_raw((cache_tag, page_idx, tx, ty), empty_rt)
                            raw_tiles_map[raw_key] = empty_rt
                    else:
                        tile_clips_mm = {(j[0], j[1]): (j[2], j[3], j[4], j[5]) for j in missing_before}
                        crops_by_coord, sizes_by_coord = render_super_tile_crops_mupdf(
                            pdf_path, page_idx, eff_before_dpi,
                            super_clip_mm=(ux0, uy0, ux1, uy1),
                            tile_clips_mm=tile_clips_mm,
                            super_active_plates_hint=union_hint,
                            tile_plate_hints=tile_plate_hints,
                            disable_aa=disable_aa,
                        )
                        for tx, ty, tx0_m, ty0_m, tx1_m, ty1_m, _, raw_key in missing_before:
                            tw, th = sizes_by_coord[(tx, ty)]
                            t_plates = crops_by_coord.get((tx, ty), {})
                            crops = {pn: sub for pn, sub in t_plates.items() if cv2.minMaxLoc(sub)[1] > 0}
                            rt = RawMultiPlateTile(
                                height=th, width=tw, dpi=eff_before_dpi,
                                pad_box=(tx0_m, ty0_m, tx1_m, ty1_m), crop_box=(0, 0, tw, th),
                                padded_plates={}, before_crops=crops,
                            )
                            tile_cache.put_raw((cache_tag, page_idx, tx, ty), rt)
                            raw_tiles_map[raw_key] = rt
    else:
        non_sim_dpi = min(2400.0, (float(max_px) / WORLD_TILE_MM) * 25.4)
        for tx, ty, x0, y0, x1, y1, _, raw_key in tile_jobs:
            ht = tile_hints_in.get((tx, ty))
            active_h = ht[0] if ht is not None else None
            tight_m = ht[1] if ht is not None else None
            needs_sim_here = (active_h is None) or bool(active_h & sim_plate_set)
            cached = tile_cache.get_raw(raw_key)
            if cached is not None and cached.extracted_plates is None:
                if (not needs_sim_here) or abs(cached.dpi - 2400.0) < 1.0:
                    raw_tiles_map[raw_key] = cached
                    continue
            if not needs_sim_here:
                # シミュ対象版を含まないタイルは max_px 相当 DPI + パディングゼロで直接抽出（2.4× 省帯域）
                if not active_h:
                    sc = non_sim_dpi / 25.4
                    tw = max(1, int(round((x1 - x0) * sc)))
                    th = max(1, int(round((y1 - y0) * sc)))
                    rt = RawMultiPlateTile(
                        height=th, width=tw, dpi=non_sim_dpi,
                        pad_box=(x0, y0, x1, y1), crop_box=(0, 0, tw, th),
                        padded_plates={}, before_crops={},
                    )
                else:
                    t_plates, (tw, th) = render_rect_plates_mupdf(
                        pdf_path, page_idx, non_sim_dpi,
                        clip_mm=(x0, y0, x1, y1),
                        active_plates_hint=active_h,
                        disable_aa=True,
                    )
                    crops = {pn: sub for pn, sub in t_plates.items() if cv2.minMaxLoc(sub)[1] > 0}
                    rt = RawMultiPlateTile(
                        height=th, width=tw, dpi=non_sim_dpi,
                        pad_box=(x0, y0, x1, y1), crop_box=(0, 0, tw, th),
                        padded_plates={}, before_crops=crops,
                    )
                tile_cache.put_raw(raw_key, rt)
                raw_tiles_map[raw_key] = rt
            else:
                rt = _extract_raw_with_hint(
                    pdf_path, page_idx, page_w_mm, page_h_mm,
                    x0, y0, x1, y1, 2400.0, active_h, tight_m, target_plates=None,
                )
                tile_cache.put_raw(raw_key, rt)
                raw_tiles_map[raw_key] = rt

    tiles_meta: dict[str, dict] = {}
    pngs: dict[tuple[str, str, str], bytes] = {}
    px_per_mm_sim = 2400.0 / 25.4

    for tx, ty, tx0_m, ty0_m, tx1_m, ty1_m, local_neg, raw_key in tile_jobs:
        tkey = f"{tx}_{ty}"
        rt = raw_tiles_map.get(raw_key)
        active_here: list[str] = []
        tile_dpi = int(round(rt.dpi)) if rt is not None else int(round(eff_before_dpi))
        if rt is not None:
            dst_h, dst_w = _scale_dims_to_max_px(rt.height, rt.width, max_px)
            eff_max_key = 0 if (dst_h == rt.height and dst_w == rt.width) else max_px
            mode_tag = "before_600" if rt.dpi <= 750.0 else "before"

            for pname in all_ink_names:
                cov = rt.before_crops.get(pname)
                if cov is None:
                    continue
                active_here.append(pname)
                disp_rgb = ink_rgb.get(pname, (160, 160, 160))
                is_mono = is_white_ink_name(pname) or disp_rgb == (255, 255, 255)
                is_sim = pname in sim_plate_set

                if need_before or (need_after and not is_sim):
                    lkey = (page_idx, tx, ty, mode_tag, pname, is_mono, eff_max_key)
                    cached = tile_cache.get_layer_png(lkey)
                    if cached is None:
                        h0, w0 = cov.shape
                        mn, mx = cv2.minMaxLoc(cov)[:2]
                        if mn == mx:
                            cached = encode_uniform_plate_png(dst_h, dst_w, int(mn), disp_rgb, mono=is_mono)
                        else:
                            arr = cov
                            is_bin = (not is_mono) and cv2.countNonZero(cv2.inRange(arr, 1, 254)) == 0
                            if dst_w != w0 or dst_h != h0:
                                if is_bin:
                                    arr = cv2.resize(arr, (dst_w, dst_h), interpolation=cv2.INTER_NEAREST)
                                else:
                                    interp = cv2.INTER_LINEAR if max(h0, w0) < max(dst_h, dst_w) * 2 else cv2.INTER_AREA
                                    arr = cv2.resize(arr, (dst_w, dst_h), interpolation=interp)
                            cached = encode_single_plate_png(arr, disp_rgb, mono=is_mono, known_binary=is_bin)
                        tile_cache.put_layer_png(lkey, cached)
                    pngs[(tkey, "before", pname)] = cached

                if (need_after or need_diff) and is_sim:
                    ps = tile_cache.get_or_compute_sim(
                        raw_key, rt, pname, sim_params, params_key, local_neg, compute_haze=True
                    )
                    if ps is not None:
                        haze_arr = ps.haze if ps.haze is not None else _ensure_slice_haze(rt, pname, ps, sim_params, local_neg)
                        if need_after:
                            world_origin = (int(round(tx0_m * px_per_mm_sim)), int(round(ty0_m * px_per_mm_sim)))
                            cov_u8 = _apply_haze_to_coverage_u8(ps.after, haze_arr, ps.neg_haze, world_origin)
                            h0, w0 = cov_u8.shape
                            mn, mx = cv2.minMaxLoc(cov_u8)[:2]
                            if mn == mx:
                                a_png = encode_uniform_plate_png(dst_h, dst_w, int(mn), disp_rgb, mono=is_mono)
                            else:
                                is_bin_a = (not is_mono) and cv2.countNonZero(cv2.inRange(cov_u8, 1, 254)) == 0
                                if dst_w != w0 or dst_h != h0:
                                    if is_bin_a:
                                        cov_u8 = cv2.resize(cov_u8, (dst_w, dst_h), interpolation=cv2.INTER_NEAREST)
                                    else:
                                        interp = cv2.INTER_LINEAR if max(h0, w0) < max(dst_h, dst_w) * 2 else cv2.INTER_AREA
                                        cov_u8 = cv2.resize(cov_u8, (dst_w, dst_h), interpolation=interp)
                                a_png = encode_single_plate_png(cov_u8, disp_rgb, mono=is_mono, known_binary=is_bin_a)
                            pngs[(tkey, "after", pname)] = a_png
                        if need_diff:
                            pngs[(tkey, "diff_marks", pname)] = build_diff_marks_png_from_sim(
                                ps.before, ps.after, haze_arr, dst_w, dst_h
                            )

        tiles_meta[tkey] = {
            "tx": tx, "ty": ty,
            "x0": round(tx0_m, 3), "y0": round(ty0_m, 3),
            "x1": round(tx1_m, 3), "y1": round(ty1_m, 3),
            "dpi": tile_dpi,
            "active_plates": active_here,
        }

    return {"tiles_meta": tiles_meta, "pngs": pngs}


def _worker_handle_check_shard(job: _WorkerJobState, req: dict[str, Any]) -> list[dict[str, Any]]:
    from ..checks.print_sim_metrics import (
        _build_before_breakup_meta,
        _build_before_hole_meta,
        _check_breakup_or_disappearance,
        _check_hole_collapse,
        _check_stroke_bridging,
        _point_in_negative_regions,
        _segment_glyph_boxes_from_raster,
    )
    from .engine import SIM_DPI

    pdf_path = Path(req["pdf_path"])
    job.pdf_path = pdf_path
    page_idx = int(req["page_idx"])
    page_w_mm = float(req["page_w_mm"])
    page_h_mm = float(req["page_h_mm"])
    assigned: list[tuple[int, int, list[str], tuple[float, float, float, float], set[str] | None, tuple | None]] = req["assigned"]
    params = SimParams.from_dict(req["params"])
    neg_boxes: list[tuple[float, float, float, float]] = req["neg_boxes"]
    negative_regions: list[dict[str, Any]] = req["negative_regions"]
    target_set: set[str] = set(req["target_plates"])

    _, params_key = _normalize_neg_and_params(params, neg_boxes)
    tile_cache = job.sim_tile_cache
    px_per_mm = SIM_DPI / 25.4
    pad_px = max(20, int(round(max(params.gain_v_mm, params.gain_h_mm, 0.08) * 1.8 * px_per_mm)))
    reach_rx = max(2, int(np.ceil((params.gain_h_mm + 0.06) * px_per_mm)))
    reach_ry = max(2, int(np.ceil((params.gain_v_mm + 0.06) * px_per_mm)))
    reach_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (reach_rx * 2 + 1, reach_ry * 2 + 1))

    results: list[dict[str, Any]] = []
    for tx, ty, plates_here, collar_box, active_hint, tight_mm in assigned:
        tile_x0 = tx * WORLD_TILE_MM
        tile_y0 = ty * WORLD_TILE_MM
        tile_x1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
        tile_y1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)
        if tile_x1 <= tile_x0 or tile_y1 <= tile_y0:
            continue
        cx0, cy0, cx1, cy1 = collar_box
        local_neg = tuple(
            b for b in neg_boxes
            if b[2] > tile_x0 - 2.0 and b[0] < tile_x1 + 2.0 and b[3] > tile_y0 - 2.0 and b[1] < tile_y1 + 2.0
        )

        rkey = ("check_tile_collar", page_idx, tx, ty)
        rt = tile_cache.get_raw(rkey)
        if rt is None or (rt.extracted_plates is not None and not target_set.issubset(rt.extracted_plates)):
            rt = _extract_raw_with_hint(
                pdf_path, page_idx, page_w_mm, page_h_mm,
                cx0, cy0, cx1, cy1, SIM_DPI, active_hint, tight_mm, target_plates=target_set,
            )
            tile_cache.put_raw(rkey, rt)

        span_x = max(rt.pad_box[2] - rt.pad_box[0], 1e-6)
        span_y = max(rt.pad_box[3] - rt.pad_box[1], 1e-6)
        tx0_c, ty0_c, _, _ = rt.crop_box

        for pname in plates_here:
            cov_crop = rt.before_crops.get(pname)
            if cov_crop is None or cv2.minMaxLoc(cov_crop)[1] < 50:
                continue
            ps = tile_cache.get_or_compute_sim(
                rkey, rt, pname, params, params_key, local_neg, compute_haze=False
            )
            if ps is None or cv2.minMaxLoc(ps.before)[1] < 50:
                continue

            padded_arr = rt.padded_plates.get(pname)
            if padded_arr is not None:
                pw_full = padded_arr.shape[1]
                ph_full = padded_arr.shape[0]
                ex0 = rt.pad_box[0] + (tx0_c / max(pw_full, 1)) * span_x
                ey0 = rt.pad_box[1] + (ty0_c / max(ph_full, 1)) * span_y
            else:
                ex0, ey0 = cx0, cy0

            stitched_b = ps.before
            stitched_a = ps.after
            th, tw = stitched_b.shape
            gb_key = ("check_gb", page_idx, tx, ty, pname)
            cached_gb = tile_cache.get_glyph_boxes(gb_key)
            has_local_neg = bool(local_neg)
            if cached_gb is not None and not cached_gb and not has_local_neg:
                continue

            if cached_gb is not None and not has_local_neg:
                before_bin = None
                after_bin = None
                glyph_px_boxes = cached_gb
            else:
                if cached_gb is not None:
                    glyph_px_boxes = cached_gb
                else:
                    # 0/255 配列を直接渡して *255 コピーを完全排除
                    glyph_px_boxes = _segment_glyph_boxes_from_raster(stitched_b, ex0, ey0, px_per_mm)
                    tile_cache.put_glyph_boxes(gb_key, glyph_px_boxes)
                _, before_bin = cv2.threshold(stitched_b, 127, 1, cv2.THRESH_BINARY)
                _, after_bin = cv2.threshold(stitched_a, 127, 1, cv2.THRESH_BINARY)

            for gx0, gy0, gx1, gy1 in glyph_px_boxes:
                mm_x0 = ex0 + gx0 / px_per_mm
                mm_y0 = ey0 + gy0 / px_per_mm
                mm_x1 = ex0 + gx1 / px_per_mm
                mm_y1 = ey0 + gy1 / px_per_mm
                cx = (mm_x0 + mm_x1) * 0.5
                cy = (mm_y0 + mm_y1) * 0.5
                in_x = tile_x0 <= cx < tile_x1 or (tile_x1 >= page_w_mm - 1e-3 and cx <= tile_x1 + 1e-3)
                in_y = tile_y0 <= cy < tile_y1 or (tile_y1 >= page_h_mm - 1e-3 and cy <= tile_y1 + 1e-3)
                if not (in_x and in_y):
                    continue
                if _point_in_negative_regions(page_idx, cx, cy, negative_regions):
                    continue

                cx0_p = max(0, gx0 - pad_px)
                cy0_p = max(0, gy0 - pad_px)
                cx1_p = min(tw, gx1 + pad_px)
                cy1_p = min(th, gy1 + pad_px)
                gmeta_key = (gb_key, gx0, gy0, gx1, gy1)
                gmeta = tile_cache.get_glyph_meta(gmeta_key)
                if gmeta is None:
                    gmeta = {}

                # pad_px が同一なら b_sub / b_tight / has_nb / w_before / reach_mask も完全再利用
                b_cache_sig = (cx0_p, cy0_p, cx1_p, cy1_p)
                reach_sig = (reach_rx, reach_ry)
                if gmeta.get("b_sig") == b_cache_sig:
                    b_sub = gmeta["b_sub"]
                    b_tight = gmeta["b_tight"]
                    has_nb = gmeta["has_nb"]
                    _, a_crop_bin = cv2.threshold(stitched_a[cy0_p:cy1_p, cx0_p:cx1_p], 127, 1, cv2.THRESH_BINARY)
                    if has_nb:
                        if gmeta.get("reach_sig") == reach_sig:
                            reach_mask = gmeta["reach_mask"]
                        else:
                            reach_mask = cv2.dilate(b_sub, reach_kernel)
                            gmeta["reach_sig"] = reach_sig
                            gmeta["reach_mask"] = reach_mask
                            tile_cache.put_glyph_meta(gmeta_key, gmeta)
                        a_sub = cv2.bitwise_and(a_crop_bin, reach_mask)
                    else:
                        a_sub = a_crop_bin
                else:
                    b_sub = np.zeros((cy1_p - cy0_p, cx1_p - cx0_p), dtype=np.uint8)
                    if before_bin is None or after_bin is None:
                        _, b_full_crop = cv2.threshold(stitched_b[cy0_p:cy1_p, cx0_p:cx1_p], 127, 1, cv2.THRESH_BINARY)
                        _, a_crop_bin = cv2.threshold(stitched_a[cy0_p:cy1_p, cx0_p:cx1_p], 127, 1, cv2.THRESH_BINARY)
                        b_tight = b_full_crop[gy0 - cy0_p : gy1 - cy0_p, gx0 - cx0_p : gx1 - cx0_p]
                        b_sub[gy0 - cy0_p : gy1 - cy0_p, gx0 - cx0_p : gx1 - cx0_p] = b_tight
                        has_nb = cv2.countNonZero(b_full_crop) != cv2.countNonZero(b_tight)
                    else:
                        b_tight = before_bin[gy0:gy1, gx0:gx1]
                        b_sub[gy0 - cy0_p : gy1 - cy0_p, gx0 - cx0_p : gx1 - cx0_p] = b_tight
                        has_nb = cv2.countNonZero(before_bin[cy0_p:cy1_p, cx0_p:cx1_p]) != cv2.countNonZero(b_tight)
                        a_crop_bin = after_bin[cy0_p:cy1_p, cx0_p:cx1_p]
                    if has_nb:
                        reach_mask = cv2.dilate(b_sub, reach_kernel)
                        gmeta["reach_sig"] = reach_sig
                        gmeta["reach_mask"] = reach_mask
                        a_sub = cv2.bitwise_and(a_crop_bin, reach_mask)
                    else:
                        a_sub = a_crop_bin
                    gmeta["b_sig"] = b_cache_sig
                    gmeta["b_sub"] = b_sub
                    gmeta["b_tight"] = b_tight
                    gmeta["has_nb"] = has_nb
                    gmeta["w_before"] = int(b_tight.size - cv2.countNonZero(b_tight))
                    tile_cache.put_glyph_meta(gmeta_key, gmeta)

                has_loss = cv2.countNonZero(cv2.subtract(b_sub, a_sub)) > 0
                has_gain = cv2.countNonZero(cv2.subtract(a_sub, b_sub)) > 0
                if not has_loss and not has_gain:
                    continue

                orig_mm = (ex0 + cx0_p / px_per_mm, ey0 + cy0_p / px_per_mm)
                br_meta = gmeta.get("breakup")
                if has_loss:
                    # b_sub 形状そのままで構築 → W6/W7 間で 100% キャッシュヒット！
                    if br_meta is None or br_meta.get("shape") != b_sub.shape:
                        br_meta = _build_before_breakup_meta(b_sub, px_per_mm)
                        gmeta["breakup"] = br_meta
                        tile_cache.put_glyph_meta(gmeta_key, gmeta)
                    reasons_a, lost_pct, focus_a = _check_breakup_or_disappearance(
                        b_sub, a_sub, px_per_mm, orig_mm, negative=False, breakup_meta=br_meta
                    )
                else:
                    reasons_a, lost_pct, focus_a = [], 0.0, None

                if has_gain:
                    h_meta = gmeta.get("hole")
                    if h_meta is None:
                        h_meta = _build_before_hole_meta(b_sub, px_per_mm)
                        gmeta["hole"] = h_meta
                        tile_cache.put_glyph_meta(gmeta_key, gmeta)
                    reasons_b, collapsed_holes, max_shrink_pct, total_shrink_pct, focus_b = _check_hole_collapse(
                        b_sub, a_sub, px_per_mm, orig_mm, hole_meta=h_meta
                    )
                else:
                    reasons_b, collapsed_holes, max_shrink_pct, total_shrink_pct, focus_b = [], 0, 0.0, 0.0, None

                bridged_cnt = 0
                focus_br = None
                if has_gain and not reasons_b and max(mm_x1 - mm_x0, mm_y1 - mm_y0) >= 0.85:
                    a_tight = a_sub[gy0 - cy0_p : gy1 - cy0_p, gx0 - cx0_p : gx1 - cx0_p]
                    w_before = gmeta.get("w_before", int(b_tight.size - cv2.countNonZero(b_tight)))
                    w_after = int(a_tight.size - cv2.countNonZero(a_tight))
                    white_shrink_pct = (1.0 - (w_after / w_before)) * 100.0 if w_before > 0 else 0.0
                    if white_shrink_pct >= 28.0:
                        bridged_cnt, focus_br = _check_stroke_bridging(
                            b_sub, a_sub, px_per_mm, orig_mm, breakup_meta=br_meta
                        )
                        if bridged_cnt > 0:
                            reasons_b.append(
                                f"画線同士の癒着・潰れ（{bridged_cnt}箇所・白抜き余白 -{white_shrink_pct:.0f}%）"
                            )
                        else:
                            focus_br = None

                if not (reasons_a or reasons_b):
                    continue

                results.append({
                    "page": page_idx,
                    "tile_bbox": (tile_x0, tile_y0, tile_x1, tile_y1),
                    "bbox": (round(mm_x0, 3), round(mm_y0, 3), round(mm_x1, 3), round(mm_y1, 3)),
                    "plate_name": pname,
                    "negative": False,
                    "reasons_a": reasons_a,
                    "reasons_b": reasons_b,
                    "focus_point": focus_a or focus_b or focus_br,
                    "max_hole_shrink_pct": max_shrink_pct,
                    "total_hole_shrink_pct": total_shrink_pct,
                    "collapsed_holes": collapsed_holes,
                    "lost_area_pct": lost_pct,
                    "bridged_strokes": bridged_cnt,
                })
    return results


def _worker_handle_reg_shard(job: _WorkerJobState, req: dict[str, Any]) -> dict[str, Any]:
    pdf_path = Path(req["pdf_path"])
    job.pdf_path = pdf_path
    page_idx = int(req["page_idx"])
    page_w_mm = float(req["page_w_mm"])
    page_h_mm = float(req["page_h_mm"])
    coords: list[tuple[int, int]] = req["coords"]
    pad_mm = float(req["pad_mm"])
    check_dpi = float(req["check_dpi"])
    target_plates: list[str] = req["target_plates"]
    target_set = set(target_plates)
    tile_present_map: dict[tuple[int, int], set[str]] = req["tile_present_map"]
    known_spots: list[str] = req["known_spots"]
    shifts_mm: dict[str, tuple[float, float]] = req["shifts_mm"]
    min_gap_mm = float(req["min_gap_mm"])
    ov_h = int(req["ov_h"])
    ov_w = int(req["ov_w"])
    ov_key: str = req["ov_key"]

    px_per_mm = check_dpi / 25.4
    shift_px = {
        p: (int(round(shifts_mm.get(p, (0.0, 0.0))[0] * px_per_mm)), int(round(shifts_mm.get(p, (0.0, 0.0))[1] * px_per_mm)))
        for p in target_plates
    }

    raw_by_coord = _extract_reg_tiles_batched(
        pdf_path, page_idx, page_w_mm, page_h_mm, coords,
        pad_mm, check_dpi, target_plates, tile_present_map, known_spots, job.reg_cache,
    )

    ov_full = np.zeros((ov_h, ov_w), dtype=np.uint8)
    raw_findings: list[dict[str, Any]] = []
    tile_dims: dict[tuple[int, int], tuple[int, int]] = {}
    tile_crops: dict[tuple[int, int], list[tuple[int, int, np.ndarray, int]]] = {}
    total_gap_px = 0

    for coord in coords:
        tx, ty = coord
        tile_data = raw_by_coord[coord]
        crops, t_gap_px = _detect_tile_seam_anchored(
            tile_data, target_set, shifts_mm, shift_px, tx, ty,
            page_w_mm, page_h_mm, check_dpi, min_gap_mm, page_idx, ov_full, raw_findings,
        )
        if t_gap_px > 0 and crops:
            tile_dims[coord] = (tile_data.height, tile_data.width)
            tile_crops[coord] = crops
            total_gap_px += t_gap_px

    # 先頭 6 タイルの 2-bit オーバーレイ PNG を並列事前エンコード → 親側 GET /tile-overlay が 0.05ms 即応
    pre_pngs: dict[tuple[int, int], bytes] = {}
    for coord in sorted(tile_crops.keys())[:6]:
        crops_c = tile_crops[coord]
        th_c, tw_c = tile_dims[coord]
        mask = np.zeros((th_c, tw_c), dtype=np.uint8)
        for ox0, oy0, crop_255, val in crops_c:
            ch_c, cw_c = crop_255.shape
            dst = mask[oy0 : oy0 + ch_c, ox0 : ox0 + cw_c]
            if val == 2:
                dst[crop_255 > 0] = 2
            else:
                dst[(crop_255 > 0) & (dst == 0)] = 1
        pre_pngs[coord] = encode_reg_gap_overlay_png(mask)

    job.reg_cache.put_overlay(
        ov_key,
        RegistrationAnalysisCacheEntry(
            page_idx=page_idx,
            overview_png=b"",
            tile_dims=tile_dims,
            tile_crops=tile_crops,
            tile_pngs=dict(pre_pngs),
        ),
    )

    # タイト bbox のみ圧縮送信（フル 1MB × 12 の IPC を回避）
    bx, by, bw, bh = cv2.boundingRect(ov_full)
    if bw > 0 and bh > 0:
        sub_ov = np.ascontiguousarray(ov_full[by : by + bh, bx : bx + bw])
        ov_pack: tuple[int, int, int, int, bytes] | None = (bx, by, bw, bh, zlib.compress(memoryview(sub_ov), 1))
    else:
        ov_pack = None

    return {
        "raw_findings": raw_findings,
        "gap_tiles": list(tile_crops.keys()),
        "total_gap_px": total_gap_px,
        "ov_pack": ov_pack,
        "pre_pngs": pre_pngs,
    }


def _is_child_worker_process() -> bool:
    """自身がワーカー子プロセス（または multiprocessing fork 子プロセス）かを厳密判定する。"""
    if os.environ.get("TC_IS_WORKER_PROCESS") == "1":
        return True
    if "--multiprocessing-fork" in sys.argv:
        return True
    try:
        if multiprocessing.current_process().name != "MainProcess":
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _total_ram_gb() -> float | None:
    """OS 搭載物理メモリ総量（GB）を取得する（取得失敗時は None）。"""
    if sys.platform == "win32":
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullTotalPhys / (1024.0 ** 3)
        except Exception:  # noqa: BLE001
            pass
    else:
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if page_size > 0 and phys_pages > 0:
                return (page_size * phys_pages) / (1024.0 ** 3)
        except Exception:  # noqa: BLE001
            pass
    try:
        import psutil  # type: ignore[import-untyped]

        return psutil.virtual_memory().total / (1024.0 ** 3)
    except Exception:  # noqa: BLE001
        return None


def _default_num_workers() -> int:
    """CPU コア数と（frozen 実行ファイル時は）搭載 RAM に応じた安全なワーカー数を決定する。"""
    env_max = os.environ.get("TC_MAX_WORKERS", "").strip()
    if env_max:
        try:
            return max(1, min(12, int(env_max)))
        except ValueError:
            pass
    cpu = os.cpu_count() or 4
    if getattr(sys, "frozen", False):
        ram_gb = _total_ram_gb()
        if ram_gb is not None:
            if ram_gb <= 10.0:
                return min(6, max(2, cpu // 2))
            if ram_gb <= 20.0:
                return min(8, max(2, cpu))
        return min(8, max(2, cpu))
    return min(12, max(2, cpu))


def _worker_main(conn: Connection) -> None:
    # 子ワーカーから再帰的にプールが生成されることを OS 環境変数レベルでも完全遮断
    os.environ["TC_IS_WORKER_PROCESS"] = "1"
    os.environ["TC_DISABLE_WORKER_POOL"] = "1"
    # PyInstaller --windowed 子プロセスでは stdout/stderr が None になるため devnull へ退避
    if sys.stdout is None or sys.stderr is None:
        try:
            _devnull = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
            if sys.stdout is None:
                sys.stdout = _devnull
            if sys.stderr is None:
                sys.stderr = _devnull
        except Exception:  # noqa: BLE001
            pass
    cv2.setNumThreads(1)
    jobs: dict[str, _WorkerJobState] = {}
    try:
        while True:
            try:
                msg = conn.recv()
            except EOFError:
                break
            op = msg[0]
            if op == "shutdown":
                break
            try:
                if op == "ping":
                    conn.send(("ok", os.getpid()))
                elif op == "warm_pdf":
                    pdf_path_str, page_idx = msg[1], msg[2]
                    pdf_b = msg[3] if len(msg) > 3 else None
                    warm_cached_page(Path(pdf_path_str), int(page_idx), pdf_bytes=pdf_b)
                    conn.send(("ok", True))
                elif op == "render_strip":
                    pdf_path_str, page_idx, dpi, strip_idx, num_strips, return_meta = msg[1:7]
                    pdf_b = msg[7] if len(msg) > 7 else None
                    cap_px = msg[8] if len(msg) > 8 else None
                    res = render_strip_plates_mupdf(
                        Path(pdf_path_str), int(page_idx), None if dpi is None else float(dpi),
                        int(strip_idx), int(num_strips), return_meta=bool(return_meta),
                        pdf_bytes=pdf_b, base_cap_px=cap_px,
                    )
                    conn.send(("ok", res))
                elif op == "invalidate_tiles":
                    _, job_id, page_idx, coords = msg
                    st = jobs.get(job_id)
                    if st is not None:
                        st.sim_tile_cache.invalidate_tiles(int(page_idx), coords)
                    conn.send(("ok", True))
                elif op == "evict_job":
                    _, job_id = msg
                    st = jobs.pop(job_id, None)
                    if st is not None:
                        if st.pdf_path is not None:
                            clear_mupdf_sep_cache(st.pdf_path)
                        st.sim_tile_cache.clear()
                        st.reg_cache.clear()
                    conn.send(("ok", True))
                elif op == "bundle_shard":
                    _, job_id, req = msg
                    st = jobs.setdefault(job_id, _WorkerJobState())
                    conn.send(("ok", _worker_handle_bundle_shard(st, req)))
                elif op == "check_shard":
                    _, job_id, req = msg
                    st = jobs.setdefault(job_id, _WorkerJobState())
                    conn.send(("ok", _worker_handle_check_shard(st, req)))
                elif op == "reg_shard":
                    _, job_id, req = msg
                    st = jobs.setdefault(job_id, _WorkerJobState())
                    conn.send(("ok", _worker_handle_reg_shard(st, req)))
                elif op == "reg_tile_overlay":
                    _, job_id, ov_key, tx, ty = msg
                    st = jobs.get(job_id)
                    png = get_reg_tile_overlay_png(st.reg_cache, ov_key, int(tx), int(ty)) if st is not None else None
                    conn.send(("ok", png))
                else:
                    conn.send(("err", f"unknown op: {op}"))
            except Exception as exc:  # noqa: BLE001
                conn.send(("err", f"{type(exc).__name__}: {exc}"))
    finally:
        try:
            clear_mupdf_sep_cache()
        except Exception:  # noqa: BLE001
            pass
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# 親プロセス側プールマネージャ（最大 12 ワーカー・ダイレクトシャーディング）
# ---------------------------------------------------------------------------

class PrepressWorkerPool:
    def __init__(self, num_workers: int | None = None) -> None:
        if _is_child_worker_process():
            raise RuntimeError("Worker child process must not spawn a nested PrepressWorkerPool")
        n = num_workers if num_workers is not None else _default_num_workers()
        self.num_workers = max(1, int(n))
        ctx = multiprocessing.get_context("spawn")
        self._conns: list[Connection] = []
        self._procs: list[multiprocessing.Process] = []
        self._locks: list[threading.Lock] = []
        self._reg_owner: dict[tuple[str, str], dict[tuple[int, int], int]] = {}
        self._reg_lock = threading.Lock()
        self._closed = False

        # 子プロセス起動時のみ環境変数ガードを付与して OS 起動直後から再帰 spawn を物理的に遮断
        prev_is_worker = os.environ.get("TC_IS_WORKER_PROCESS")
        prev_disable = os.environ.get("TC_DISABLE_WORKER_POOL")
        os.environ["TC_IS_WORKER_PROCESS"] = "1"
        os.environ["TC_DISABLE_WORKER_POOL"] = "1"
        try:
            for i in range(self.num_workers):
                parent_c, child_c = ctx.Pipe(duplex=True)
                proc = ctx.Process(target=_worker_main, args=(child_c,), name=f"tc-worker-{i}", daemon=True)
                proc.start()
                child_c.close()
                self._conns.append(parent_c)
                self._procs.append(proc)
                self._locks.append(threading.Lock())
        except Exception:
            self.shutdown()
            raise
        finally:
            if prev_is_worker is None:
                os.environ.pop("TC_IS_WORKER_PROCESS", None)
            else:
                os.environ["TC_IS_WORKER_PROCESS"] = prev_is_worker
            if prev_disable is None:
                os.environ.pop("TC_DISABLE_WORKER_POOL", None)
            else:
                os.environ["TC_DISABLE_WORKER_POOL"] = prev_disable

        try:
            self._scatter_gather([("ping",) for _ in range(self.num_workers)], list(range(self.num_workers)))
        except Exception:
            self.shutdown()
            raise

    def _call(self, idx: int, msg: tuple) -> Any:
        with self._locks[idx]:
            self._conns[idx].send(msg)
            status, payload = self._conns[idx].recv()
        if status != "ok":
            raise RuntimeError(f"Worker {idx} error: {payload}")
        return payload

    def _scatter_gather(self, msgs: list[tuple], worker_indices: list[int]) -> list[Any]:
        if not msgs:
            return []
        if len(msgs) == 1:
            return [self._call(worker_indices[0], msgs[0])]
        locked_indices: list[int] = []
        for idx in worker_indices:
            self._locks[idx].acquire()
            locked_indices.append(idx)
        try:
            for idx, msg in zip(worker_indices, msgs):
                self._conns[idx].send(msg)
            out: list[Any] = []
            for idx in worker_indices:
                status, payload = self._conns[idx].recv()
                if status != "ok":
                    raise RuntimeError(f"Worker {idx} error: {payload}")
                out.append(payload)
            return out
        finally:
            for idx in locked_indices:
                self._locks[idx].release()

    def warm_pdf_async(
        self,
        pdf_path: Path,
        page_idx: int = 0,
        worker_indices: list[int] | None = None,
        *,
        pdf_bytes: bytes | None = None,
    ) -> None:
        """空きワーカー全員へ一括並列送信して DisplayList を事前ウォームアップ（直列待ちゼロ！）。"""
        if self._closed:
            return
        targets = worker_indices if worker_indices is not None else list(range(self.num_workers))
        p_str = str(pdf_path)

        def _bg() -> None:
            acquired: list[int] = []
            try:
                for idx in targets:
                    if self._closed:
                        break
                    if self._locks[idx].acquire(blocking=False):
                        acquired.append(idx)
                if not acquired:
                    return
                msg = ("warm_pdf", p_str, page_idx, pdf_bytes)
                for idx in acquired:
                    try:
                        self._conns[idx].send(msg)
                    except Exception:  # noqa: BLE001
                        pass
                for idx in acquired:
                    try:
                        self._conns[idx].recv()
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                for idx in acquired:
                    self._locks[idx].release()

        threading.Thread(target=_bg, daemon=True).start()

    def render_base_plates_parallel(
        self,
        pdf_path: Path,
        page_idx: int,
        dpi: float | None = None,
        *,
        num_strips: int = 4,
        base_cap_px: int | None = None,
        pdf_bytes: bytes | None = None,
    ) -> tuple[dict[str, np.ndarray], tuple[int, int], dict[str, Any] | None]:
        """N ワーカー水平ストリップ分割でページ全体のベース分版＋メタデータをシームレス並列抽出する。"""
        n_s = max(1, min(num_strips, self.num_workers))
        w_indices = list(range(n_s))
        p_str = str(pdf_path)
        msgs = [
            ("render_strip", p_str, page_idx, dpi, i, n_s, i == 0, pdf_bytes, base_cap_px)
            for i in range(n_s)
        ]
        parts = self._scatter_gather(msgs, w_indices)
        parts.sort(key=lambda p: p["by0"])
        full_w = int(parts[0]["full_w"])
        full_h = int(parts[0]["full_h"])
        meta = parts[0]["meta"]
        all_names: list[str] = []
        seen: set[str] = set()
        for pt in parts:
            for pn in pt["plates"]:
                if pn not in seen:
                    seen.add(pn)
                    all_names.append(pn)
        covs: dict[str, np.ndarray] = {}
        for pn in all_names:
            strips = [
                pt["plates"][pn] if pn in pt["plates"] else np.zeros((pt["by1"] - pt["by0"], full_w), dtype=np.uint8)
                for pt in parts
                if pt["by1"] > pt["by0"]
            ]
            covs[pn] = np.ascontiguousarray(np.vstack(strips)) if len(strips) > 1 else strips[0]
        return covs, (full_w, full_h), meta

    def invalidate_tiles(self, job_id: str, page_idx: int, coords: list[tuple[int, int]]) -> None:
        if self._closed or not coords:
            return
        idxs = list(range(self.num_workers))
        self._scatter_gather([("invalidate_tiles", job_id, page_idx, coords) for _ in idxs], idxs)

    def evict_job(self, job_id: str) -> None:
        if self._closed:
            return
        with self._reg_lock:
            drop_r = [k for k in self._reg_owner if k[0] == job_id]
            for k in drop_r:
                self._reg_owner.pop(k, None)
        idxs = list(range(self.num_workers))
        try:
            self._scatter_gather([("evict_job", job_id) for _ in idxs], idxs)
        except Exception:  # noqa: BLE001
            pass

    def run_bundle(
        self,
        *,
        job_id: str,
        pdf_path: Path,
        page_idx: int,
        page_w_mm: float,
        page_h_mm: float,
        coords: list[tuple[int, int]],
        sim_params: SimParams,
        norm_neg: tuple,
        layers: set[str],
        all_ink_names: list[str],
        sim_plates: set[str],
        ink_rgb: dict[str, tuple[int, int, int]],
        known_spots: list[str],
        before_dpi: float,
        max_px: int,
        force: bool,
        only_before: bool,
        base_plate_covs: dict[str, np.ndarray] | None,
    ) -> tuple[dict[str, dict], dict[tuple[str, str, str], bytes]]:
        pad_hint = 0.0 if only_before else RAW_TILE_PAD_MM
        safety_hint = 0.5 if only_before else 1.0
        all_hints = _parent_tile_hints(
            base_plate_covs, page_w_mm, page_h_mm, coords,
            pad_mm=pad_hint, safety_mm=safety_hint, target_plates=None,
        )
        by_w: dict[int, list[tuple[int, int]]] = {}
        if only_before and len(coords) > self.num_workers:
            # W2 (25 タイル @ 600dpi): スネーク順で隣接ペアを同ワーカーへ配置（対角 5×2 スーパータイル防止！）
            sorted_coords = sorted(coords, key=lambda c: (c[1], c[0] if (c[1] % 2 == 0) else -c[0]))
            q, r = divmod(len(sorted_coords), self.num_workers)
            pos = 0
            for wi in range(self.num_workers):
                cnt = q + (1 if wi < r else 0)
                if cnt > 0:
                    by_w[wi] = sorted_coords[pos : pos + cnt]
                    pos += cnt
        else:
            # W3 (9 タイル) & W4/W5: シミュ対象版ありの重いタイルを先頭 P コア (0..5) へ配置
            if not only_before and all_hints:
                sorted_coords = sorted(
                    coords,
                    key=lambda c: (
                        0 if bool(all_hints.get(c, (set(), None))[0] & sim_plates) else 1,
                        c[1],
                        c[0],
                    ),
                )
            else:
                sorted_coords = sorted(coords, key=lambda c: (c[1], c[0]))
            for ci, c in enumerate(sorted_coords):
                by_w.setdefault(ci % self.num_workers, []).append(c)

        w_indices = sorted(by_w.keys())

        sp_dict = {
            "min_line_v_mm": sim_params.min_line_v_mm,
            "min_line_h_mm": sim_params.min_line_h_mm,
            "min_knockout_v_mm": sim_params.min_knockout_v_mm,
            "min_knockout_h_mm": sim_params.min_knockout_h_mm,
            "gain_v_mm": sim_params.gain_v_mm,
            "gain_h_mm": sim_params.gain_h_mm,
            "bleed_strength": sim_params.bleed_strength,
        }
        msgs = [
            (
                "bundle_shard",
                job_id,
                {
                    "pdf_path": str(pdf_path),
                    "page_idx": page_idx,
                    "page_w_mm": page_w_mm,
                    "page_h_mm": page_h_mm,
                    "coords": by_w[wi],
                    "tile_hints": {c: all_hints[c] for c in by_w[wi] if c in all_hints},
                    "sim_params": sp_dict,
                    "norm_neg": norm_neg,
                    "layers": list(layers),
                    "all_ink_names": all_ink_names,
                    "sim_plates": list(sim_plates),
                    "ink_rgb": ink_rgb,
                    "before_dpi": before_dpi,
                    "max_px": max_px,
                    "force": force,
                    "only_before": only_before,
                },
            )
            for wi in w_indices
        ]
        res_list = self._scatter_gather(msgs, w_indices)
        merged_meta: dict[str, dict] = {}
        merged_pngs: dict[tuple[str, str, str], bytes] = {}
        for r in res_list:
            merged_meta.update(r["tiles_meta"])
            merged_pngs.update(r["pngs"])
        return merged_meta, merged_pngs

    def run_check(
        self,
        *,
        job_id: str,
        pdf_path: Path,
        page_idx: int,
        page_w_mm: float,
        page_h_mm: float,
        coord_to_plates: dict[tuple[int, int], list[str]],
        params: SimParams,
        neg_boxes: list[tuple[float, float, float, float]],
        negative_regions: list[dict[str, Any]],
        target_plates: list[str],
        known_spots: list[str],
        base_plate_covs: dict[str, np.ndarray] | None,
    ) -> list[dict[str, Any]]:
        target_set = set(target_plates)
        coord_set = set(coord_to_plates.keys())
        by_w: dict[int, list[tuple]] = {}
        # (tx, ty, pname) のインキ密度（エッジ遷移数）を base_covs から 0.2ms で推定し、
        # 最も重い漢字密集タイルを先頭 P コアワーカー (0..3) へ固定割り当て（W6/W7 間で順序完全不変！）
        tasks_tp: list[tuple[int, int, int, str, tuple[float, float, float, float], set[str] | None, tuple | None]] = []
        for (tx, ty), plist in sorted(coord_to_plates.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            collar_box = _compute_edge_collar_box(
                tx, ty, page_w_mm, page_h_mm, coord_set, base_plate_covs, plist, collar_mm=2.5
            )
            if base_plate_covs:
                px0 = max(0.0, collar_box[0] - RAW_TILE_PAD_MM)
                py0 = max(0.0, collar_box[1] - RAW_TILE_PAD_MM)
                px1 = min(page_w_mm, collar_box[2] + RAW_TILE_PAD_MM)
                py1 = min(page_h_mm, collar_box[3] + RAW_TILE_PAD_MM)
                active_h, tight_m = _compute_tile_hint_from_base_covs(
                    base_plate_covs, page_w_mm, page_h_mm, px0, py0, px1, py1,
                    safety_mm=1.0, target_plates=target_set,
                )
            else:
                active_h, tight_m = None, None
            for pname in plist:
                score = 0
                if base_plate_covs:
                    cov_p = base_plate_covs.get(pname)
                    if cov_p is not None and cov_p.size > 0:
                        bh_p, bw_p = cov_p.shape
                        sx_p = bw_p / max(page_w_mm, 1e-6)
                        sy_p = bh_p / max(page_h_mm, 1e-6)
                        ix0 = max(0, min(bw_p - 1, int(math.floor(tx * WORLD_TILE_MM * sx_p))))
                        ix1 = max(ix0 + 1, min(bw_p, int(math.ceil(min(page_w_mm, (tx + 1) * WORLD_TILE_MM) * sx_p))))
                        iy0 = max(0, min(bh_p - 1, int(math.floor(ty * WORLD_TILE_MM * sy_p))))
                        iy1 = max(iy0 + 1, min(bh_p, int(math.ceil(min(page_h_mm, (ty + 1) * WORLD_TILE_MM) * sy_p))))
                        sub_p = cov_p[iy0:iy1, ix0:ix1]
                        if sub_p.shape[1] > 1:
                            score = int(cv2.countNonZero(cv2.absdiff(sub_p[:, 1:], sub_p[:, :-1])))
                        else:
                            score = int(cv2.countNonZero(sub_p))
                tasks_tp.append((score, tx, ty, pname, collar_box, active_h, tight_m))
        tasks_tp.sort(key=lambda t: (-t[0], t[2], t[1], t[3]))
        for ci, (_, tx, ty, pname, collar_box, active_h, tight_m) in enumerate(tasks_tp):
            by_w.setdefault(ci % self.num_workers, []).append((tx, ty, [pname], collar_box, active_h, tight_m))

        w_indices = sorted(by_w.keys())
        sp_dict = {
            "min_line_v_mm": params.min_line_v_mm,
            "min_line_h_mm": params.min_line_h_mm,
            "min_knockout_v_mm": params.min_knockout_v_mm,
            "min_knockout_h_mm": params.min_knockout_h_mm,
            "gain_v_mm": params.gain_v_mm,
            "gain_h_mm": params.gain_h_mm,
            "bleed_strength": params.bleed_strength,
        }
        msgs = [
            (
                "check_shard",
                job_id,
                {
                    "pdf_path": str(pdf_path),
                    "page_idx": page_idx,
                    "page_w_mm": page_w_mm,
                    "page_h_mm": page_h_mm,
                    "assigned": by_w[wi],
                    "params": sp_dict,
                    "neg_boxes": neg_boxes,
                    "negative_regions": negative_regions,
                    "target_plates": target_plates,
                },
            )
            for wi in w_indices
        ]
        res_list = self._scatter_gather(msgs, w_indices)
        out: list[dict[str, Any]] = []
        for items in res_list:
            out.extend(items)
        return out

    def run_registration(
        self,
        *,
        job_id: str,
        pdf_path: Path,
        page_idx: int,
        page_w_mm: float,
        page_h_mm: float,
        coords: list[tuple[int, int]],
        tile_present_map: dict[tuple[int, int], set[str]],
        pad_mm: float,
        check_dpi: float,
        target_plates: list[str],
        known_spots: list[str],
        shifts_mm: dict[str, tuple[float, float]],
        min_gap_mm: float,
        ov_h: int,
        ov_w: int,
        ov_key: str,
    ) -> tuple[list[dict[str, Any]], list[tuple[int, int]], int, np.ndarray, dict[tuple[int, int], bytes]]:
        sorted_c = sorted(coords, key=lambda c: (c[1] // 4, c[0], c[1]))
        n_w = min(self.num_workers, len(sorted_c))
        by_w: dict[int, list[tuple[int, int]]] = {}
        q, r = divmod(len(sorted_c), n_w)
        pos = 0
        for wi in range(n_w):
            cnt = q + (1 if wi < r else 0)
            by_w[wi] = sorted_c[pos : pos + cnt]
            pos += cnt
        w_indices = sorted(by_w.keys())
        msgs = [
            (
                "reg_shard",
                job_id,
                {
                    "pdf_path": str(pdf_path),
                    "page_idx": page_idx,
                    "page_w_mm": page_w_mm,
                    "page_h_mm": page_h_mm,
                    "coords": by_w[wi],
                    "tile_present_map": {c: tile_present_map[c] for c in by_w[wi] if c in tile_present_map},
                    "pad_mm": pad_mm,
                    "check_dpi": check_dpi,
                    "target_plates": target_plates,
                    "known_spots": known_spots,
                    "shifts_mm": shifts_mm,
                    "min_gap_mm": min_gap_mm,
                    "ov_h": ov_h,
                    "ov_w": ov_w,
                    "ov_key": ov_key,
                },
            )
            for wi in w_indices
        ]
        res_list = self._scatter_gather(msgs, w_indices)

        all_raw_findings: list[dict[str, Any]] = []
        gap_tiles: list[tuple[int, int]] = []
        owner_map: dict[tuple[int, int], int] = {}
        pre_pngs: dict[tuple[int, int], bytes] = {}
        total_gap_px = 0
        ov_full = np.zeros((ov_h, ov_w), dtype=np.uint8)

        for wi, r_item in zip(w_indices, res_list):
            all_raw_findings.extend(r_item["raw_findings"])
            for coord in r_item["gap_tiles"]:
                gap_tiles.append(coord)
                owner_map[coord] = wi
            pre_pngs.update(r_item.get("pre_pngs") or {})
            total_gap_px += int(r_item["total_gap_px"])
            ov_pack = r_item.get("ov_pack")
            if ov_pack is not None:
                bx, by, bw, bh, ov_z = ov_pack
                part = np.frombuffer(zlib.decompress(ov_z), dtype=np.uint8).reshape(bh, bw)
                dst = ov_full[by : by + bh, bx : bx + bw]
                cv2.max(dst, part, dst=dst)

        with self._reg_lock:
            self._reg_owner[(job_id, ov_key)] = owner_map
            if len(self._reg_owner) > 64:
                self._reg_owner.pop(next(iter(self._reg_owner)), None)
        return all_raw_findings, sorted(gap_tiles), total_gap_px, ov_full, pre_pngs

    def get_reg_tile_overlay(self, job_id: str, ov_key: str, tx: int, ty: int) -> bytes | None:
        with self._reg_lock:
            owner_map = self._reg_owner.get((job_id, ov_key))
            if not owner_map:
                return None
            wi = owner_map.get((tx, ty))
        if wi is None:
            return None
        return self._call(wi, ("reg_tile_overlay", job_id, ov_key, tx, ty))

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        for conn in self._conns:
            try:
                conn.send(("shutdown",))
            except Exception:  # noqa: BLE001
                pass
        for proc in self._procs:
            try:
                proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.terminate()
            except Exception:  # noqa: BLE001
                pass
        for conn in self._conns:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        self._conns.clear()
        self._procs.clear()


_POOL_LOCK = threading.Lock()
_POOL: PrepressWorkerPool | None = None
_POOL_FAILED = False


def is_worker_pool_enabled() -> bool:
    return (
        os.environ.get("TC_DISABLE_WORKER_POOL") != "1"
        and not _POOL_FAILED
        and not _is_child_worker_process()
    )


def get_worker_pool() -> PrepressWorkerPool | None:
    """シングルトン PrepressWorkerPool を取得（未起動なら起動＆ウォーム）。"""
    global _POOL, _POOL_FAILED
    if not is_worker_pool_enabled():
        return None
    if _POOL is not None:
        return _POOL
    with _POOL_LOCK:
        if _POOL is not None:
            return _POOL
        if _POOL_FAILED or os.environ.get("TC_DISABLE_WORKER_POOL") == "1":
            return None
        try:
            _POOL = PrepressWorkerPool()
            return _POOL
        except Exception:  # noqa: BLE001
            _POOL_FAILED = True
            return None


def shutdown_worker_pool() -> None:
    global _POOL
    with _POOL_LOCK:
        pool = _POOL
        _POOL = None
    if pool is not None:
        pool.shutdown()


atexit.register(shutdown_worker_pool)
