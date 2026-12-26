"""見当ズレ（版ズレ）シミュレーションおよび白フチ（トラッピング不足による隙間）自動検出エンジン。

シームアンカー型・純 C++ OpenCV 物理検出設計:
1. `reduceat` タイルグリッド事前フィルタ＋フル解像度 `base_covs` で版ペア別隣接タイルグラフを 1 回だけ構築
   （`any > 20` と `low <= 120` の近接のみを抽出し、細文字白抜き穴を 1px も落とさず無駄なヘアライン膨張も排除）。
2. 各タイル抽出時に、ズレ前 1px 接触シーム `pair_seams[(pa, pb)]` を事前計算してキャッシュ。
   - 元から離れていた紙白隙間（例: 0.30mm 離れた 2 オブジェクト）は `pair_seams` が空のため原理的に 0 FP。
   - T 字路の紙白漏れも `near_s = dilate(pair_seam, r_iso)` により完全に遮断。
3. ズレ後に `g_cand = u_before - u_after_any` と `near_s`、`dilate(A - B)`、`dilate(B - A)` の積を
   純 C++ OpenCV（単一スレッド `cv2_single_thread_pool_guard(1)`・スレッド競合ゼロ）で一括抽出。
4. 1/4 解像度クラスタリングで高速集約しつつ、タイルオーバーレイは遅延 crop 合成でメモリ・時間を最小化。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import uuid

import cv2
import numpy as np

from ..model import Finding, InkInfo
from ..render import (
    encode_fast_png,
    find_ghostscript,
    is_mupdf_spot_available,
    is_white_ink_name,
    render_super_tile_crops_mupdf,
)
from .engine import cv2_single_thread_pool_guard
from .registration_cache import (
    PairwiseTileGraph,
    RegistrationAnalysisCacheEntry,
    RegistrationCache,
    RegistrationTileData,
)
from .tile_cache import WORLD_TILE_MM
from .tile_extract import _extract_rect_plates_ghostscript, _extract_rect_plates_pymupdf_cmyk

REG_CHECK_DPI: float = 600.0
REG_CHECK_DPI_FINE: float = 600.0
REG_CHECK_DPI_LARGE: float = 254.0  # ちょうど 10.0 px/mm
REG_LARGE_TILE_THRESHOLD: int = 16
REG_INK_THRESH: int = 45
REG_PAPER_THRESH: int = 20
REG_LOW_THRESH: int = 120
_MAX_OVERVIEW_SIDE: int = 1200

_RING_KERNEL_3 = np.ones((3, 3), dtype=np.uint8)
_OV_DILATE_KERNEL = np.ones((3, 3), dtype=np.uint8)
_RECT_KERNEL_CACHE: dict[tuple[int, int], np.ndarray] = {}

# 透過 3 色インデックス PNG パレット: 0=透過, 1=注意(オレンジ), 2=重大白フチ(ネオンマゼンタ)
_REG_GAP_PLTE = bytes([
    0, 0, 0,        # 0: transparent
    255, 107, 0,    # 1: WARN white gap (vivid orange)
    255, 0, 204,    # 2: NG white gap (neon magenta)
])
_REG_GAP_TRNS = bytes([0, 235, 250])

__all__ = [
    "REG_CHECK_DPI",
    "RegistrationCache",
    "RegistrationAnalysisCacheEntry",
    "analyze_registration_white_gaps",
    "encode_reg_gap_overlay_png",
    "get_reg_tile_overlay_png",
]


def _get_rect_kernel(kw: int, kh: int) -> np.ndarray:
    key = (int(kw), int(kh))
    k = _RECT_KERNEL_CACHE.get(key)
    if k is None:
        k = np.ones((key[1], key[0]), dtype=np.uint8)
        _RECT_KERNEL_CACHE[key] = k
    return k


def encode_reg_gap_overlay_png(mask_u8: np.ndarray) -> bytes:
    """白フチハイライト配列 (0=透過, 1=注意オレンジ, 2=重大ネオンマゼンタ) を透過インデックス PNG で返す。"""
    return encode_fast_png(
        mask_u8,
        color_type=3,
        plte_rgb=_REG_GAP_PLTE,
        trns=_REG_GAP_TRNS,
    )


def _quantize_pad_mm(max_shift_mm: float) -> float:
    """キャッシュヒット率を最大化するため余白幅を段階バケット (1.0 / 2.0 / 4.0 / 6.0 mm) に量子化する。"""
    need = max_shift_mm + 0.35
    if need <= 1.0:
        return 1.0
    if need <= 2.0:
        return 2.0
    if need <= 4.0:
        return 4.0
    return 6.0


def _get_or_build_pair_graph(
    page_idx: int,
    base_covs: dict[str, np.ndarray],
    page_w_mm: float,
    page_h_mm: float,
    pad_q: float,
    reg_cache: RegistrationCache,
) -> PairwiseTileGraph | None:
    """AVX2 サブタイル事前フィルタ + フル解像度パッチ検査で版ペア隣接グラフを高速構築する。"""
    any_cov = next((a for a in base_covs.values() if a is not None and a.size > 0), None)
    if any_cov is None:
        return None
    base_shape = any_cov.shape
    graph_key = (page_idx, base_shape, pad_q)
    cached_graph = reg_cache.get_pair_graph(graph_key)
    if cached_graph is not None:
        return cached_graph

    bh, bw = base_shape
    nx = max(1, int(math.ceil(page_w_mm / WORLD_TILE_MM)))
    ny = max(1, int(math.ceil(page_h_mm / WORLD_TILE_MM)))
    base_px_per_mm = max(bw / max(page_w_mm, 1e-6), bh / max(page_h_mm, 1e-6))
    r_px = max(2, min(32, int(math.ceil((pad_q + 0.35) * base_px_per_mm)) + 1))
    k_dil = _get_rect_kernel(2 * r_px + 1, 2 * r_px + 1)
    r_pad = max(1, min(32, int(math.ceil(pad_q * base_px_per_mm)) + 1))
    margin = r_px + 1

    # 正確な mm -> px タイル境界
    x_edges = [
        max(0, min(bw, int(round((min(page_w_mm, i * WORLD_TILE_MM) / max(page_w_mm, 1e-6)) * bw))))
        for i in range(nx + 1)
    ]
    y_edges = [
        max(0, min(bh, int(round((min(page_h_mm, i * WORLD_TILE_MM) / max(page_h_mm, 1e-6)) * bh))))
        for i in range(ny + 1)
    ]

    # 整数ボックス縮小 (f=8 -> 64px/cell < 255: 1px 細線も絶対に 0 切捨されない) + 4隅 mm 厳密投影
    f = 8 if min(bw, bh) >= 256 else (4 if min(bw, bh) >= 128 else 1)
    gw, gh = max(1, bw // f), max(1, bh // f)
    bw_c, bh_c = gw * f, gh * f
    sx_g = page_w_mm / (WORLD_TILE_MM * float(gw))
    sy_g = page_h_mm / (WORLD_TILE_MM * float(gh))

    def _box_down_or(src_255: np.ndarray) -> np.ndarray:
        if f == 1:
            return src_255
        out = cv2.threshold(
            cv2.resize(src_255[:bh_c, :bw_c], (gw, gh), interpolation=cv2.INTER_AREA),
            0,
            255,
            cv2.THRESH_BINARY,
        )[1]
        if bw > bw_c:
            tail_r = cv2.threshold(
                cv2.resize(src_255[:bh_c, bw_c:], (1, gh), interpolation=cv2.INTER_AREA),
                0,
                255,
                cv2.THRESH_BINARY,
            )[1]
            cv2.bitwise_or(out[:, -1:], tail_r, dst=out[:, -1:])
        if bh > bh_c:
            tail_b = cv2.threshold(
                cv2.resize(src_255[bh_c:, :bw_c], (gw, 1), interpolation=cv2.INTER_AREA),
                0,
                255,
                cv2.THRESH_BINARY,
            )[1]
            cv2.bitwise_or(out[-1:, :], tail_b, dst=out[-1:, :])
            if bw > bw_c and cv2.minMaxLoc(src_255[bh_c:, bw_c:])[1] > 0:
                out[-1, -1] = 255
        return out

    covs: dict[str, np.ndarray] = {}
    a255: dict[str, np.ndarray] = {}
    l255: dict[str, np.ndarray] = {}
    ha8: dict[str, np.ndarray] = {}
    hl8: dict[str, np.ndarray] = {}
    nonwhite_names: list[str] = []

    with cv2_single_thread_pool_guard(1):
        for pname in sorted(base_covs.keys()):
            if is_white_ink_name(pname):
                continue
            cov = base_covs.get(pname)
            if cov is None or cov.size == 0 or int(cv2.minMaxLoc(cov)[1]) < REG_INK_THRESH:
                continue
            c_use = cov if cov.shape == (bh, bw) else cv2.resize(cov, (bw, bh), interpolation=cv2.INTER_AREA)
            am = cv2.threshold(c_use, REG_PAPER_THRESH, 255, cv2.THRESH_BINARY)[1]
            lm = cv2.threshold(c_use, REG_LOW_THRESH, 255, cv2.THRESH_BINARY_INV)[1]
            covs[pname] = c_use
            a255[pname] = am
            l255[pname] = lm
            ha8[pname] = _box_down_or(am)
            hl8[pname] = _box_down_or(lm)
            nonwhite_names.append(pname)

        pair_tiles: dict[tuple[str, str], list[tuple[int, int]]] = {}
        all_hit_coords: set[tuple[int, int]] = set()
        n_p = len(nonwhite_names)

        for ia in range(n_p):
            pa = nonwhite_names[ia]
            am_a, lm_a = a255[pa], l255[pa]
            ha_a, hl_a = ha8[pa], hl8[pa]
            for ib in range(ia + 1, n_p):
                pb = nonwhite_names[ib]
                oa8 = cv2.bitwise_and(ha_a, hl8[pb])
                if cv2.minMaxLoc(oa8)[1] == 0:
                    continue
                ob8 = cv2.bitwise_and(ha8[pb], hl_a)
                if cv2.minMaxLoc(ob8)[1] == 0:
                    continue
                hit8 = cv2.bitwise_and(cv2.dilate(oa8, _OV_DILATE_KERNEL), ob8)
                pts = cv2.findNonZero(hit8)
                if pts is None:
                    continue
                pts2 = pts.reshape(-1, 2)
                xs_f = pts2[:, 0].astype(np.float32)
                ys_f = pts2[:, 1].astype(np.float32)
                tx0s = np.clip(((xs_f - 0.15) * sx_g).astype(np.int32), 0, nx - 1)
                tx1s = np.clip(((xs_f + 1.15) * sx_g).astype(np.int32), 0, nx - 1)
                ty0s = np.clip(((ys_f - 0.15) * sy_g).astype(np.int32), 0, ny - 1)
                ty1s = np.clip(((ys_f + 1.15) * sy_g).astype(np.int32), 0, ny - 1)
                uniq = np.unique(
                    np.concatenate([ty0s * nx + tx0s, ty0s * nx + tx1s, ty1s * nx + tx0s, ty1s * nx + tx1s])
                )
                am_b, lm_b = a255[pb], l255[pb]
                hits: list[tuple[int, int]] = []
                for u in uniq.tolist():
                    tx_i = u % nx
                    ty_i = u // nx
                    tx0, tx1 = x_edges[tx_i], x_edges[tx_i + 1]
                    ty0, ty1 = y_edges[ty_i], y_edges[ty_i + 1]
                    if tx1 <= tx0 or ty1 <= ty0:
                        continue
                    px0 = max(0, tx0 - margin)
                    py0 = max(0, ty0 - margin)
                    px1 = min(bw, tx1 + margin)
                    py1 = min(bh, ty1 + margin)

                    oa = cv2.bitwise_and(am_a[py0:py1, px0:px1], lm_b[py0:py1, px0:px1])
                    if cv2.minMaxLoc(oa)[1] == 0:
                        continue
                    ob = cv2.bitwise_and(am_b[py0:py1, px0:px1], lm_a[py0:py1, px0:px1])
                    if cv2.minMaxLoc(ob)[1] == 0:
                        continue
                    hit = cv2.bitwise_and(cv2.dilate(oa, k_dil), ob)
                    cy0 = max(0, (ty0 - 1) - py0)
                    cy1 = min(hit.shape[0], (ty1 + 1) - py0)
                    cx0 = max(0, (tx0 - 1) - px0)
                    cx1 = min(hit.shape[1], (tx1 + 1) - px0)
                    if cy1 > cy0 and cx1 > cx0 and cv2.minMaxLoc(hit[cy0:cy1, cx0:cx1])[1] > 0:
                        coord = (tx_i, ty_i)
                        hits.append(coord)
                        all_hit_coords.add(coord)
                if hits:
                    pair_tiles[(pa, pb)] = hits

        tile_present: dict[tuple[int, int], frozenset[str]] = {}
        for tx_i, ty_i in all_hit_coords:
            px0 = max(0, x_edges[tx_i] - r_pad)
            py0 = max(0, y_edges[ty_i] - r_pad)
            px1 = min(bw, x_edges[tx_i + 1] + r_pad)
            py1 = min(bh, y_edges[ty_i + 1] + r_pad)
            if px1 <= px0 or py1 <= py0:
                continue
            present = frozenset(
                pname
                for pname in nonwhite_names
                if int(cv2.minMaxLoc(covs[pname][py0:py1, px0:px1])[1]) > REG_PAPER_THRESH
            )
            if len(present) >= 2:
                tile_present[(tx_i, ty_i)] = present

    graph = PairwiseTileGraph(pair_tiles=pair_tiles, tile_present=tile_present)
    reg_cache.put_pair_graph(graph_key, graph)
    return graph


def _find_multiplate_boundary_tiles(
    page_idx: int,
    base_covs: dict[str, np.ndarray],
    plate_names: list[str],
    shifts_mm: dict[str, tuple[float, float]],
    page_w_mm: float,
    page_h_mm: float,
    pad_q: float,
    reg_cache: RegistrationCache,
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], set[str]]]:
    """キャッシュ済みペア隣接グラフから、相対ズレ非ゼロ境界タイルを ~0.2ms で抽出する。"""
    if len(plate_names) < 2:
        return [], {}
    ref_dx, ref_dy = shifts_mm.get(plate_names[0], (0.0, 0.0))
    if all(
        abs(shifts_mm.get(p, (0.0, 0.0))[0] - ref_dx) < 1e-4
        and abs(shifts_mm.get(p, (0.0, 0.0))[1] - ref_dy) < 1e-4
        for p in plate_names[1:]
    ):
        return [], {}

    graph = _get_or_build_pair_graph(page_idx, base_covs, page_w_mm, page_h_mm, pad_q, reg_cache)
    if graph is None:
        return [], {}

    active_sorted = sorted(set(plate_names))
    target_set = set(active_sorted)
    hit_coords: set[tuple[int, int]] = set()
    n_p = len(active_sorted)
    for ia in range(n_p):
        pa = active_sorted[ia]
        dxa, dya = shifts_mm.get(pa, (0.0, 0.0))
        for ib in range(ia + 1, n_p):
            pb = active_sorted[ib]
            dxb, dyb = shifts_mm.get(pb, (0.0, 0.0))
            if math.hypot(dxa - dxb, dya - dyb) < 0.015:
                continue
            tiles_for_pair = graph.pair_tiles.get((pa, pb))
            if tiles_for_pair:
                hit_coords.update(tiles_for_pair)

    if not hit_coords:
        return [], {}

    coords: list[tuple[int, int]] = []
    tile_present_plates: dict[tuple[int, int], set[str]] = {}
    for coord in sorted(hit_coords):
        full_present = graph.tile_present.get(coord)
        if not full_present:
            continue
        present = set(full_present & target_set)
        if len(present) >= 2:
            coords.append(coord)
            tile_present_plates[coord] = present

    return coords, tile_present_plates


def _build_tile_data(
    sub_plates: dict[str, np.ndarray],
    crop_box: tuple[int, int, int, int],
    plate_names: list[str],
    extracted_hint: frozenset[str],
) -> RegistrationTileData:
    cx0, cy0, cx1, cy1 = crop_box
    th = max(1, cy1 - cy0)
    tw = max(1, cx1 - cx0)
    pad_ink: dict[str, np.ndarray] = {}
    pad_any: dict[str, np.ndarray] = {}
    u_before = np.zeros((th, tw), dtype=np.uint8)
    ph, pw = th, tw

    for pname in plate_names:
        arr = sub_plates.get(pname)
        if arr is None or arr.size == 0 or int(cv2.minMaxLoc(arr)[1]) < REG_INK_THRESH:
            continue
        ph, pw = arr.shape
        _, ink_bin = cv2.threshold(arr, REG_INK_THRESH - 1, 255, cv2.THRESH_BINARY)
        _, any_bin = cv2.threshold(arr, REG_PAPER_THRESH, 255, cv2.THRESH_BINARY)
        pad_ink[pname] = ink_bin
        if cv2.minMaxLoc(cv2.subtract(any_bin, ink_bin))[1] == 0:
            pad_any[pname] = ink_bin
        else:
            pad_any[pname] = any_bin
        cv2.bitwise_or(u_before, ink_bin[cy0:cy1, cx0:cx1], dst=u_before)

    bx, by, bw, bh = cv2.boundingRect(u_before)
    active_bbox: tuple[int, int, int, int] | None = (
        (by, by + bh, bx, bx + bw) if bw > 0 and bh > 0 else None
    )

    # ズレ前 1px 接触シーム pair_seams を 1 回だけ事前計算（元からの紙白隙間・T字路漏れを完全遮断）
    pair_seams: dict[tuple[str, str], tuple[np.ndarray, tuple[int, int, int, int]]] = {}
    present_sorted = sorted(pad_ink.keys())
    if active_bbox is not None and len(present_sorted) >= 2:
        sy0_e = max(0, cy0 - 1)
        sy1_e = min(ph, cy1 + 1)
        sx0_e = max(0, cx0 - 1)
        sx1_e = min(pw, cx1 + 1)
        dy_off = cy0 - sy0_e
        dx_off = cx0 - sx0_e

        crop_any: dict[str, np.ndarray] = {p: pad_any[p][cy0:cy1, cx0:cx1] for p in present_sorted}
        dil_p: dict[str, np.ndarray] = {}

        def _get_dil(p_name: str) -> np.ndarray:
            d = dil_p.get(p_name)
            if d is None:
                d_full = cv2.dilate(pad_any[p_name][sy0_e:sy1_e, sx0_e:sx1_e], _RING_KERNEL_3)
                d = d_full[dy_off : dy_off + th, dx_off : dx_off + tw]
                dil_p[p_name] = d
            return d

        n_p = len(present_sorted)
        for ia in range(n_p):
            pa = present_sorted[ia]
            ca = crop_any[pa]
            da: np.ndarray | None = None
            for ib in range(ia + 1, n_p):
                pb = present_sorted[ib]
                if da is None:
                    da = _get_dil(pa)
                sm_ab = cv2.bitwise_and(da, crop_any[pb])
                sx, sy, sw, sh = cv2.boundingRect(sm_ab)
                if sw == 0 or sh == 0:
                    sm_ab = cv2.bitwise_and(_get_dil(pb), ca)
                    sx, sy, sw, sh = cv2.boundingRect(sm_ab)
                if sw > 0 and sh > 0:
                    pair_seams[(pa, pb)] = (
                        np.ascontiguousarray(sm_ab[sy : sy + sh, sx : sx + sw]),
                        (sx, sy, sx + sw, sy + sh),
                    )

    return RegistrationTileData(
        crop_box=crop_box,
        height=th,
        width=tw,
        u_before=u_before,
        active_bbox=active_bbox,
        pad_ink=pad_ink,
        pad_any=pad_any,
        pair_seams=pair_seams,
        extracted_hint=extracted_hint,
    )


def _pack_super_tiles(
    missing_coords: list[tuple[int, int]],
    *,
    max_side: int = 4,
    min_density: float = 0.45,
) -> list[list[tuple[int, int]]]:
    """2D 占有グリッド＋累積和を使い O(1) 密度判定で近接タイルを高速矩形パックする。"""
    if not missing_coords:
        return []
    if len(missing_coords) == 1:
        return [list(missing_coords)]

    max_x = max(tx for tx, _ in missing_coords) + 1
    max_y = max(ty for _, ty in missing_coords) + 1
    grid = np.zeros((max_y, max_x), dtype=np.int32)
    for tx, ty in missing_coords:
        grid[ty, tx] = 1

    remaining = set(missing_coords)
    batches: list[list[tuple[int, int]]] = []

    while remaining:
        psum = np.zeros((max_y + 1, max_x + 1), dtype=np.int32)
        psum[1:, 1:] = grid.cumsum(axis=0).cumsum(axis=1)

        def _rect_sum(ax0: int, ay0: int, ax1: int, ay1: int) -> int:
            return int(psum[ay1 + 1, ax1 + 1] - psum[ay0, ax1 + 1] - psum[ay1 + 1, ax0] + psum[ay0, ax0])

        x0, y0 = min(remaining, key=lambda c: (c[1], c[0]))
        x1, y1 = x0, y0
        cur_cnt = 1

        while True:
            best_rect: tuple[int, int, int, int] | None = None
            best_score: tuple[float, int] | None = None
            cur_w = x1 - x0 + 1
            cur_h = y1 - y0 + 1
            candidates: list[tuple[int, int, int, int]] = []
            if x1 + 1 < max_x and cur_w < max_side:
                candidates.append((x0, y0, x1 + 1, y1))
            if y1 + 1 < max_y and cur_h < max_side:
                candidates.append((x0, y0, x1, y1 + 1))
            if x0 > 0 and cur_w < max_side:
                candidates.append((x0 - 1, y0, x1, y1))
            if y0 > 0 and cur_h < max_side:
                candidates.append((x0, y0 - 1, x1, y1))
            if x1 + 1 < max_x and y1 + 1 < max_y and cur_w < max_side and cur_h < max_side:
                candidates.append((x0, y0, x1 + 1, y1 + 1))
            if x0 > 0 and y1 + 1 < max_y and cur_w < max_side and cur_h < max_side:
                candidates.append((x0 - 1, y0, x1, y1 + 1))

            for nx0, ny0, nx1, ny1 in candidates:
                cnt = _rect_sum(nx0, ny0, nx1, ny1)
                if cnt <= cur_cnt:
                    continue
                area = (nx1 - nx0 + 1) * (ny1 - ny0 + 1)
                density = cnt / float(area)
                if density < min_density:
                    continue
                score = (density, cnt)
                if best_score is None or score > best_score:
                    best_score = score
                    best_rect = (nx0, ny0, nx1, ny1)

            if best_rect is None:
                break
            x0, y0, x1, y1 = best_rect
            cur_cnt = _rect_sum(x0, y0, x1, y1)

        batch = sorted(c for c in remaining if x0 <= c[0] <= x1 and y0 <= c[1] <= y1)
        for tx, ty in batch:
            remaining.remove((tx, ty))
            grid[ty, tx] = 0
        batches.append(batch)

    return batches


def _extract_reg_tiles_batched(
    pdf_path: Path,
    page_idx: int,
    page_w_mm: float,
    page_h_mm: float,
    coords: list[tuple[int, int]],
    pad_mm: float,
    check_dpi: float,
    plate_names: list[str],
    tile_present_map: dict[tuple[int, int], set[str]],
    known_spots: list[str],
    cache: RegistrationCache,
) -> dict[tuple[int, int], RegistrationTileData]:
    """タイトなスーパータイル一括描画 + MuPDF 直接クロップで必要タイル・必要版のみを抽出する。"""
    pad_q = round(pad_mm, 2)
    dpi_i = int(round(check_dpi))
    resolved: dict[tuple[int, int], RegistrationTileData] = {}
    missing: list[tuple[int, int]] = []

    for coord in coords:
        tx, ty = coord
        active_hint = tile_present_map.get(coord) or set(plate_names)
        cached = cache.get_raw_tile((page_idx, tx, ty, pad_q, dpi_i))
        if cached is not None and active_hint.issubset(cached.extracted_hint):
            resolved[coord] = cached
        else:
            missing.append(coord)

    if not missing:
        return resolved

    target_set = set(plate_names)
    mupdf_ok = is_mupdf_spot_available()
    if mupdf_ok:
        if check_dpi <= 350.0:
            batches = _pack_super_tiles(missing, max_side=5, min_density=0.40)
        else:
            batches = _pack_super_tiles(missing, max_side=4, min_density=0.45)
    else:
        batches = [[c] for c in missing]

    with cv2_single_thread_pool_guard(1):
        for batch in batches:
            ux0 = min(tx for tx, _ in batch) * WORLD_TILE_MM
            uy0 = min(ty for _, ty in batch) * WORLD_TILE_MM
            ux1 = min(page_w_mm, (max(tx for tx, _ in batch) + 1) * WORLD_TILE_MM)
            uy1 = min(page_h_mm, (max(ty for _, ty in batch) + 1) * WORLD_TILE_MM)
            spx0 = max(0.0, ux0 - pad_q)
            spy0 = max(0.0, uy0 - pad_q)
            spx1 = min(page_w_mm, ux1 + pad_q)
            spy1 = min(page_h_mm, uy1 + pad_q)

            tile_clips_mm: dict[tuple[int, int], tuple[float, float, float, float]] = {}
            tile_hints: dict[tuple[int, int], set[str]] = {}
            union_hint: set[str] = set()
            for c in batch:
                tx, ty = c
                rx0 = tx * WORLD_TILE_MM
                ry0 = ty * WORLD_TILE_MM
                rx1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
                ry1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)
                tile_clips_mm[c] = (
                    max(spx0, rx0 - pad_q),
                    max(spy0, ry0 - pad_q),
                    min(spx1, rx1 + pad_q),
                    min(spy1, ry1 + pad_q),
                )
                h = tile_present_map.get(c) or target_set
                tile_hints[c] = h
                union_hint.update(h)

            if mupdf_ok:
                try:
                    crops_by_coord, sizes_by_coord = render_super_tile_crops_mupdf(
                        pdf_path,
                        page_idx,
                        check_dpi,
                        (spx0, spy0, spx1, spy1),
                        tile_clips_mm,
                        super_active_plates_hint=union_hint,
                        tile_plate_hints=tile_hints,
                        target_plates=target_set,
                        disable_aa=True,
                    )
                    for c in batch:
                        tx, ty = c
                        rx0 = tx * WORLD_TILE_MM
                        ry0 = ty * WORLD_TILE_MM
                        rx1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
                        ry1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)
                        tpx0, tpy0, tpx1, tpy1 = tile_clips_mm[c]
                        pw, ph = sizes_by_coord[c]
                        t_span_x = max(tpx1 - tpx0, 1e-6)
                        t_span_y = max(tpy1 - tpy0, 1e-6)
                        cx0 = max(0, min(pw - 1, int(round(((rx0 - tpx0) / t_span_x) * pw))))
                        cy0 = max(0, min(ph - 1, int(round(((ry0 - tpy0) / t_span_y) * ph))))
                        cx1 = max(cx0 + 1, min(pw, int(round(((rx1 - tpx0) / t_span_x) * pw))))
                        cy1 = max(cy0 + 1, min(ph, int(round(((ry1 - tpy0) / t_span_y) * ph))))
                        tile_data = _build_tile_data(
                            crops_by_coord[c],
                            (cx0, cy0, cx1, cy1),
                            plate_names,
                            frozenset(tile_hints[c]),
                        )
                        cache.put_raw_tile((page_idx, tx, ty, pad_q, dpi_i), tile_data)
                        resolved[c] = tile_data
                    continue
                except Exception:  # noqa: BLE001
                    pass

            # フォールバック: Ghostscript / PyMuPDF CMYK で個別タイル抽出
            gs = find_ghostscript() if known_spots else None
            for c in batch:
                tx, ty = c
                rx0 = tx * WORLD_TILE_MM
                ry0 = ty * WORLD_TILE_MM
                rx1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
                ry1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)
                px0, py0, px1, py1 = tile_clips_mm[c]
                if gs and known_spots:
                    plates = _extract_rect_plates_ghostscript(
                        gs, pdf_path, page_idx, px0, py0, px1, py1, check_dpi, known_spots
                    )
                else:
                    plates = _extract_rect_plates_pymupdf_cmyk(
                        pdf_path, page_idx, px0, py0, px1, py1, check_dpi
                    )
                ref_arr = next(iter(plates.values()), None)
                if ref_arr is None:
                    scale = check_dpi / 25.4
                    ph = max(1, int(round((py1 - py0) * scale)))
                    pw = max(1, int(round((px1 - px0) * scale)))
                else:
                    ph, pw = ref_arr.shape
                span_x = max(px1 - px0, 1e-6)
                span_y = max(py1 - py0, 1e-6)
                cx0 = max(0, min(pw - 1, int(round(((rx0 - px0) / span_x) * pw))))
                cy0 = max(0, min(ph - 1, int(round(((ry0 - py0) / span_y) * ph))))
                cx1 = max(cx0 + 1, min(pw, int(round(((rx1 - px0) / span_x) * pw))))
                cy1 = max(cy0 + 1, min(ph, int(round(((ry1 - py0) / span_y) * ph))))
                tile_data = _build_tile_data(
                    plates, (cx0, cy0, cx1, cy1), plate_names, frozenset(tile_hints[c])
                )
                cache.put_raw_tile((page_idx, tx, ty, pad_q, dpi_i), tile_data)
                resolved[c] = tile_data

    return resolved


def _slice_shifted(
    pad_arr: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    dx_i: int,
    dy_i: int,
) -> np.ndarray:
    """平行移動 (dx_i, dy_i) 後の矩形 [y0:y1, x0:x1] をゼロコピー view で返す（境界越え時のみゼロ埋め）。"""
    sy0 = y0 - dy_i
    sy1 = y1 - dy_i
    sx0 = x0 - dx_i
    sx1 = x1 - dx_i
    ph, pw = pad_arr.shape
    if sy0 >= 0 and sy1 <= ph and sx0 >= 0 and sx1 <= pw:
        return pad_arr[sy0:sy1, sx0:sx1]

    out = np.zeros((y1 - y0, x1 - x0), dtype=pad_arr.dtype)
    csy0 = max(0, sy0)
    csy1 = min(ph, sy1)
    csx0 = max(0, sx0)
    csx1 = min(pw, sx1)
    if csy1 > csy0 and csx1 > csx0:
        out[csy0 - sy0 : csy1 - sy0, csx0 - sx0 : csx1 - sx0] = pad_arr[csy0:csy1, csx0:csx1]
    return out


def _detect_tile_seam_anchored(
    tile_data: RegistrationTileData,
    target_set: set[str],
    shifts_mm: dict[str, tuple[float, float]],
    shift_px: dict[str, tuple[int, int]],
    tx: int,
    ty: int,
    page_w_mm: float,
    page_h_mm: float,
    dpi: float,
    min_gap_mm: float,
    page_idx: int,
    ov_full: np.ndarray,
    raw_findings: list[dict[str, Any]],
) -> tuple[list[tuple[int, int, np.ndarray, int]], int]:
    """シームアンカー型・純 C++ 形態学的白フチ検出（T 字路漏れ・事前紙白隙間ブリッジを完全排除）。"""
    if not tile_data.pair_seams or tile_data.active_bbox is None:
        return [], 0

    active_plates = [p for p in tile_data.pad_ink if p in target_set]
    if len(active_plates) < 2:
        return [], 0

    active_set = set(active_plates)
    tw, th = tile_data.width, tile_data.height
    cx0, cy0, _, _ = tile_data.crop_box

    active_pairs: list[tuple[str, str, np.ndarray, int, int, int, int, int, int]] = []
    ux0_s = tw
    uy0_s = th
    ux1_s = 0
    uy1_s = 0
    max_rx = 0
    max_ry = 0

    for (pa, pb), (sm_m, (sx0, sy0, sx1, sy1)) in tile_data.pair_seams.items():
        if pa not in active_set or pb not in active_set:
            continue
        dxa, dya = shifts_mm.get(pa, (0.0, 0.0))
        dxb, dyb = shifts_mm.get(pb, (0.0, 0.0))
        if math.hypot(dxa - dxb, dya - dyb) < 0.015:
            continue
        sxa, sya = shift_px[pa]
        sxb, syb = shift_px[pb]
        rx_k = abs(sxa - sxb) + 2
        ry_k = abs(sya - syb) + 2
        active_pairs.append((pa, pb, sm_m, sx0, sy0, sx1, sy1, rx_k, ry_k))
        if sx0 < ux0_s:
            ux0_s = sx0
        if sy0 < uy0_s:
            uy0_s = sy0
        if sx1 > ux1_s:
            ux1_s = sx1
        if sy1 > uy1_s:
            uy1_s = sy1
        if rx_k > max_rx:
            max_rx = rx_k
        if ry_k > max_ry:
            max_ry = ry_k

    if not active_pairs:
        return [], 0

    # u_after_any / g_cand は「有効シーム union bbox ± (max_rx, max_ry)」のみに限定計算
    ay0 = max(0, uy0_s - max_ry)
    ay1 = min(th, uy1_s + max_ry)
    ax0 = max(0, ux0_s - max_rx)
    ax1 = min(tw, ux1_s + max_rx)
    if ay1 <= ay0 or ax1 <= ax0:
        return [], 0

    py0_a = cy0 + ay0
    py1_a = cy0 + ay1
    px0_a = cx0 + ax0
    px1_a = cx0 + ax1

    if len(active_plates) == 2:
        p0, p1 = active_plates[0], active_plates[1]
        dx0, dy0 = shift_px[p0]
        dx1, dy1 = shift_px[p1]
        u_after_any = cv2.bitwise_or(
            _slice_shifted(tile_data.pad_any[p0], py0_a, py1_a, px0_a, px1_a, dx0, dy0),
            _slice_shifted(tile_data.pad_any[p1], py0_a, py1_a, px0_a, px1_a, dx1, dy1),
        )
    else:
        u_after_any = np.zeros((ay1 - ay0, ax1 - ax0), dtype=np.uint8)
        for p in active_plates:
            dx_i, dy_i = shift_px[p]
            cv2.bitwise_or(
                u_after_any,
                _slice_shifted(tile_data.pad_any[p], py0_a, py1_a, px0_a, px1_a, dx_i, dy_i),
                dst=u_after_any,
            )

    g_cand = cv2.subtract(tile_data.u_before[ay0:ay1, ax0:ax1], u_after_any)
    if cv2.minMaxLoc(g_cand)[1] == 0:
        return [], 0

    px_per_mm = dpi / 25.4
    min_area_px = max(3, int(round((min_gap_mm * px_per_mm) * (0.18 * px_per_mm))))
    min_gap_px = max(1.0, min_gap_mm * px_per_mm)
    r_cl = max(2, int(round(0.6 * px_per_mm / 4.0)))
    k_cl = _get_rect_kernel(2 * r_cl + 1, 2 * r_cl + 1)

    tile_x0_mm = tx * WORLD_TILE_MM
    tile_y0_mm = ty * WORLD_TILE_MM
    ov_h, ov_w = ov_full.shape
    ov_sx = float(ov_w) / max(page_w_mm, 1e-6)
    ov_sy = float(ov_h) / max(page_h_mm, 1e-6)

    crops_out: list[tuple[int, int, np.ndarray, int]] = []
    tile_gap_px = 0

    for pa, pb, sm_m, sx0, sy0, sx1, sy1, rx_k, ry_k in active_pairs:
        ly0 = max(ay0, sy0 - ry_k)
        ly1 = min(ay1, sy1 + ry_k)
        lx0 = max(ax0, sx0 - rx_k)
        lx1 = min(ax1, sx1 + rx_k)
        if ly1 <= ly0 or lx1 <= lx0:
            continue

        g_sub = g_cand[ly0 - ay0 : ly1 - ay0, lx0 - ax0 : lx1 - ax0]
        if cv2.minMaxLoc(g_sub)[1] == 0:
            continue

        dxa_i, dya_i = shift_px[pa]
        dxb_i, dyb_i = shift_px[pb]
        ma = _slice_shifted(tile_data.pad_ink[pa], cy0 + ly0, cy0 + ly1, cx0 + lx0, cx0 + lx1, dxa_i, dya_i)
        mb = _slice_shifted(tile_data.pad_ink[pb], cy0 + ly0, cy0 + ly1, cx0 + lx0, cx0 + lx1, dxb_i, dyb_i)
        diff_a = cv2.subtract(ma, mb)
        if cv2.minMaxLoc(diff_a)[1] == 0:
            continue
        diff_b = cv2.subtract(mb, ma)
        if cv2.minMaxLoc(diff_b)[1] == 0:
            continue

        # 方向別カーネルで diff_a/diff_b を先に評価し、sm_m の膨張は gap_ab のタイト bbox 内のみで遅延実行
        k_rel = _get_rect_kernel(2 * rx_k + 1, 2 * ry_k + 1)
        tmp = cv2.bitwise_and(g_sub, cv2.dilate(diff_a, k_rel))
        if cv2.minMaxLoc(tmp)[1] == 0:
            continue
        gap_ab = cv2.bitwise_and(tmp, cv2.dilate(diff_b, k_rel))
        abx, aby, abw, abh = cv2.boundingRect(gap_ab)
        if abw == 0 or abh == 0:
            continue

        lh = ly1 - ly0
        lw = lx1 - lx0
        nx0 = max(0, abx - rx_k)
        ny0 = max(0, aby - ry_k)
        nx1 = min(lw, abx + abw + rx_k)
        ny1 = min(lh, aby + abh + ry_k)

        # sm_m と [ny0:ny1, nx0:nx1] の交差部分だけを切り出して膨張
        sm_sub = np.zeros((ny1 - ny0, nx1 - nx0), dtype=np.uint8)
        ix0 = max(sx0 - lx0, nx0)
        iy0 = max(sy0 - ly0, ny0)
        ix1 = min(sx1 - lx0, nx1)
        iy1 = min(sy1 - ly0, ny1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        sm_sub[iy0 - ny0 : iy1 - ny0, ix0 - nx0 : ix1 - nx0] = sm_m[
            iy0 - (sy0 - ly0) : iy1 - (sy0 - ly0),
            ix0 - (sx0 - lx0) : ix1 - (sx0 - lx0),
        ]
        near_s = cv2.dilate(sm_sub, k_rel)
        gap_p_sub = cv2.bitwise_and(gap_ab[ny0:ny1, nx0:nx1], near_s)
        gx_r, gy_r, gw_p, gh_p = cv2.boundingRect(gap_p_sub)
        if gw_p == 0 or gh_p == 0:
            continue

        gx_p = nx0 + gx_r
        gy_p = ny0 + gy_r
        sub_gp = gap_p_sub[gy_r : gy_r + gh_p, gx_r : gx_r + gw_p]

        # 1/4 解像度クラスタリング（DPI 不変マージ半径 0.6mm）
        sw_p = max(1, (gw_p + 3) // 4)
        sh_p = max(1, (gh_p + 3) // 4)
        if sw_p == gw_p and sh_p == gh_p:
            sm = sub_gp
        else:
            sm = cv2.threshold(
                cv2.resize(sub_gp, (sw_p, sh_p), interpolation=cv2.INTER_AREA),
                0,
                255,
                cv2.THRESH_BINARY,
            )[1]

        n_cl, _, cl_stats, _ = cv2.connectedComponentsWithStats(
            cv2.dilate(sm, k_cl), connectivity=8, ltype=cv2.CV_16U
        )
        if n_cl <= 1:
            continue

        dm: np.ndarray | None = None
        valid_clusters: list[tuple[int, int, int, int, int, bool, np.ndarray]] = []
        has_warn = False
        has_ng = False
        base_ox = lx0 + gx_p
        base_oy = ly0 + gy_p

        for ci in range(1, n_cl):
            cx_s = int(cl_stats[ci, cv2.CC_STAT_LEFT])
            cy_s = int(cl_stats[ci, cv2.CC_STAT_TOP])
            cw_s = int(cl_stats[ci, cv2.CC_STAT_WIDTH])
            ch_s = int(cl_stats[ci, cv2.CC_STAT_HEIGHT])

            ex0 = max(0, cx_s * 4)
            ey0 = max(0, cy_s * 4)
            ex1 = min(gw_p, (cx_s + cw_s) * 4)
            ey1 = min(gh_p, (cy_s + ch_s) * 4)
            if ex1 <= ex0 or ey1 <= ey0:
                continue
            cl_roi = sub_gp[ey0:ey1, ex0:ex1]
            area = cv2.countNonZero(cl_roi)
            if area < min_area_px:
                continue
            bx_c, by_c, bw_c, bh_c = cv2.boundingRect(cl_roi)
            if bw_c == 0 or bh_c == 0:
                continue
            if min(bw_c, bh_c) <= 2:
                gap_width_px = float(min(bw_c, bh_c))
            else:
                if dm is None:
                    sub_pad = cv2.copyMakeBorder(sub_gp, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
                    dm = cv2.distanceTransform(sub_pad, cv2.DIST_L2, 3)[1:-1, 1:-1]
                dm_roi = dm[ey0 + by_c : ey0 + by_c + bh_c, ex0 + bx_c : ex0 + bx_c + bw_c]
                tight_m = cl_roi[by_c : by_c + bh_c, bx_c : bx_c + bw_c]
                gap_width_px = float(cv2.minMaxLoc(dm_roi, mask=tight_m)[1]) * 2.0

            if gap_width_px < min_gap_px:
                continue

            gap_w_mm = gap_width_px / px_per_mm
            gap_len_mm = max(bw_c, bh_c) / px_per_mm
            is_ng = gap_w_mm >= 0.10 or (gap_w_mm >= 0.06 and gap_len_mm >= 1.5)
            if is_ng:
                has_ng = True
            else:
                has_warn = True
            tile_gap_px += area

            ox0_c = base_ox + ex0 + bx_c
            oy0_c = base_oy + ey0 + by_c
            ox1_c = ox0_c + bw_c
            oy1_c = oy0_c + bh_c
            fx_mm = tile_x0_mm + (ox0_c + bw_c * 0.5) / px_per_mm
            fy_mm = tile_y0_mm + (oy0_c + bh_c * 0.5) / px_per_mm

            raw_findings.append(
                {
                    "page": page_idx,
                    "bbox": (
                        tile_x0_mm + ox0_c / px_per_mm,
                        tile_y0_mm + oy0_c / px_per_mm,
                        tile_x0_mm + ox1_c / px_per_mm,
                        tile_y0_mm + oy1_c / px_per_mm,
                    ),
                    "focus": (fx_mm, fy_mm),
                    "plates": [pa, pb],
                    "gap_width_mm": gap_w_mm,
                    "gap_length_mm": gap_len_mm,
                    "severity": "NG" if is_ng else "WARN",
                    "area_px": area,
                }
            )
            valid_clusters.append((cx_s, cy_s, cw_s, ch_s, ex0 + bx_c, is_ng, (ey0 + by_c, bw_c, bh_c)))  # type: ignore[arg-type]

        if not valid_clusters:
            continue

        # 遅延タイルオーバーレイ用クロップ登録
        if has_ng and not has_warn:
            crops_out.append((base_ox, base_oy, sub_gp, 2))
            _paint_sm_to_overview(
                ov_full, sm, tile_x0_mm + base_ox / px_per_mm, tile_y0_mm + base_oy / px_per_mm,
                gw_p / px_per_mm, gh_p / px_per_mm, ov_sx, ov_sy, ov_w, ov_h, 2,
            )
        elif has_warn and not has_ng:
            crops_out.append((base_ox, base_oy, sub_gp, 1))
            _paint_sm_to_overview(
                ov_full, sm, tile_x0_mm + base_ox / px_per_mm, tile_y0_mm + base_oy / px_per_mm,
                gw_p / px_per_mm, gh_p / px_per_mm, ov_sx, ov_sy, ov_w, ov_h, 1,
            )
        else:
            for cx_s, cy_s, cw_s, ch_s, rel_x0, is_ng, extra_b in valid_clusters:
                rel_y0, bw_c, bh_c = extra_b  # type: ignore[misc]
                sev_v = 2 if is_ng else 1
                crop_c = np.ascontiguousarray(sub_gp[rel_y0 : rel_y0 + bh_c, rel_x0 : rel_x0 + bw_c])
                crops_out.append((base_ox + rel_x0, base_oy + rel_y0, crop_c, sev_v))
                sm_sub = sm[cy_s : cy_s + ch_s, cx_s : cx_s + cw_s]
                gx0_mm = tile_x0_mm + (base_ox + cx_s * 4) / px_per_mm
                gy0_mm = tile_y0_mm + (base_oy + cy_s * 4) / px_per_mm
                gw_mm = min(gw_p - cx_s * 4, cw_s * 4) / px_per_mm
                gh_mm = min(gh_p - cy_s * 4, ch_s * 4) / px_per_mm
                if gw_mm > 0 and gh_mm > 0 and sm_sub.size > 0:
                    _paint_sm_to_overview(
                        ov_full, sm_sub, gx0_mm, gy0_mm, gw_mm, gh_mm, ov_sx, ov_sy, ov_w, ov_h, sev_v
                    )

    return crops_out, tile_gap_px


def _paint_sm_to_overview(
    ov_full: np.ndarray,
    sm_255: np.ndarray,
    x0_mm: float,
    y0_mm: float,
    w_mm: float,
    h_mm: float,
    ov_sx: float,
    ov_sy: float,
    ov_w: int,
    ov_h: int,
    sev_val: int,
) -> None:
    odx0 = max(0, min(ov_w - 1, int(round(x0_mm * ov_sx))))
    ody0 = max(0, min(ov_h - 1, int(round(y0_mm * ov_sy))))
    odx1 = max(odx0 + 1, min(ov_w, int(round((x0_mm + w_mm) * ov_sx))))
    ody1 = max(ody0 + 1, min(ov_h, int(round((y0_mm + h_mm) * ov_sy))))
    odw = odx1 - odx0
    odh = ody1 - ody0
    interp = cv2.INTER_NEAREST if (odw > sm_255.shape[1] or odh > sm_255.shape[0]) else cv2.INTER_AREA
    hit = cv2.resize(sm_255, (odw, odh), interpolation=interp) > 0
    sub_ov = ov_full[ody0:ody1, odx0:odx1]
    if sev_val == 2:
        sub_ov[hit] = 2
    else:
        sub_ov[hit & (sub_ov == 0)] = 1


def _merge_nearby_gap_findings(raw_items: list[dict[str, Any]], max_findings: int = 120) -> list[Finding]:
    """版ペア別 O(N log N) スイープライン集約（上位 max_findings 件のみ Pydantic Finding を生成）。"""
    if not raw_items:
        return []

    by_pair: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for it in raw_items:
        by_pair.setdefault(tuple(sorted(it["plates"])), []).append(it)

    merged_dicts: list[dict[str, Any]] = []
    for grp in by_pair.values():
        grp.sort(key=lambda it: it["bbox"][0])
        m = len(grp)
        parent = list(range(m))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(m):
            _, ay0, ax1, ay1 = grp[i]["bbox"]
            limit_x = ax1 + 1.2
            for j in range(i + 1, m):
                bx0, by0, _, by1 = grp[j]["bbox"]
                if bx0 > limit_x:
                    break
                gy = max(0.0, max(ay0 - by1, by0 - ay1))
                if gy <= 1.2:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri

        groups: dict[int, list[dict[str, Any]]] = {}
        for idx, it in enumerate(grp):
            groups.setdefault(find(idx), []).append(it)

        for cl in groups.values():
            x0 = min(c["bbox"][0] for c in cl)
            y0 = min(c["bbox"][1] for c in cl)
            x1 = max(c["bbox"][2] for c in cl)
            y1 = max(c["bbox"][3] for c in cl)
            worst = max(cl, key=lambda c: (c["gap_width_mm"], c["area_px"]))
            gap_w = float(worst["gap_width_mm"])
            gap_len = max(x1 - x0, y1 - y0, float(worst["gap_length_mm"]))
            is_ng = any(c["severity"] == "NG" for c in cl) or gap_w >= 0.10
            merged_dicts.append(
                {
                    "is_ng": is_ng,
                    "gap_w": gap_w,
                    "gap_len": gap_len,
                    "x0": x0,
                    "y0": y0,
                    "x1": x1,
                    "y1": y1,
                    "page": int(worst["page"]),
                    "p1": worst["plates"][0],
                    "p2": worst["plates"][1],
                    "fx": float(worst["focus"][0]),
                    "fy": float(worst["focus"][1]),
                    "count": len(cl),
                }
            )

    merged_dicts.sort(key=lambda d: (0 if d["is_ng"] else 1, -d["gap_w"], round(d["y0"], 1), round(d["x0"], 1)))
    findings: list[Finding] = []
    for d in merged_dicts[:max_findings]:
        is_ng = d["is_ng"]
        gap_w = d["gap_w"]
        gap_len = d["gap_len"]
        p1, p2 = d["p1"], d["p2"]
        findings.append(
            Finding(
                check_id="registration_sim",
                category="reg_white_gap",
                severity="NG" if is_ng else "WARN",
                page=d["page"],
                bbox=(round(d["x0"], 3), round(d["y0"], 3), round(d["x1"], 3), round(d["y1"], 3)),
                title="白フチ発生（版ズレ隙間・トラッピング不足）" if is_ng else "白フチ注意（微小な版ズレ隙間）",
                reason=f"【{p1}版 ↔ {p2}版】版ズレにより最大 {gap_w:.2f} mm（長さ約 {gap_len:.1f} mm）の白抜き隙間が露出しています。",
                measured=round(gap_w, 3),
                threshold=0.10,
                unit="mm",
                focus_point=(round(d["fx"], 3), round(d["fy"], 3)),
                extra={
                    "sub_type": "reg_white_gap",
                    "plates": [p1, p2],
                    "gap_width_mm": round(gap_w, 3),
                    "gap_length_mm": round(gap_len, 2),
                    "segment_count": d["count"],
                },
            )
        )
    return findings


def analyze_registration_white_gaps(
    *,
    pdf_path: Path,
    page_idx: int,
    page_w_mm: float,
    page_h_mm: float,
    inks: dict[str, InkInfo],
    base_covs: dict[str, np.ndarray],
    shifts_mm: dict[str, tuple[float, float]],
    enabled_plates: list[str] | None,
    min_gap_mm: float,
    reg_cache: RegistrationCache,
) -> dict[str, Any]:
    """指定された各版シフト量 (dx_mm, dy_mm) による白フチ（隙間）を適応 DPI (254/600) で高速検出する。"""
    all_names = list(inks.keys()) if inks else list(base_covs.keys())
    candidate_plates = all_names if enabled_plates is None else [p for p in enabled_plates if p in all_names]
    # 白版（白押さえインキ）は白下地のため「隙間を隠すインキ」から除外する
    target_plates = [p for p in candidate_plates if not is_white_ink_name(p)]
    target_set = set(target_plates)
    known_spots = [name for name, info in inks.items() if info.kind == "spot"]

    any_base = next((a for a in base_covs.values() if a is not None and a.size > 0), None)
    if any_base is not None:
        bh, bw = any_base.shape
        scale_ov = min(1.0, float(_MAX_OVERVIEW_SIDE) / float(max(bh, bw, 1)))
        ov_h = max(16, int(round(bh * scale_ov)))
        ov_w = max(16, int(round(bw * scale_ov)))
    else:
        ov_h, ov_w = 512, 512

    max_shift = max((max(abs(dx), abs(dy)) for dx, dy in shifts_mm.values()), default=0.0)
    pad_mm = _quantize_pad_mm(max_shift)

    coords, tile_present_map = _find_multiplate_boundary_tiles(
        page_idx, base_covs, target_plates, shifts_mm, page_w_mm, page_h_mm, pad_mm, reg_cache
    )
    if not coords:
        ov_png = encode_reg_gap_overlay_png(np.zeros((ov_h, ov_w), dtype=np.uint8))
        ov_key = uuid.uuid4().hex[:12]
        reg_cache.put_overlay(
            ov_key,
            RegistrationAnalysisCacheEntry(
                page_idx=page_idx, overview_png=ov_png, tile_dims={}, tile_crops={}, tile_pngs={}
            ),
        )
        return {
            "page": page_idx,
            "dpi": int(REG_CHECK_DPI_FINE),
            "findings": [],
            "overlay_key": ov_key,
            "gap_tiles": [],
            "gap_pixel_count": 0,
            "checked_tiles": 0,
        }

    check_dpi = REG_CHECK_DPI_FINE if len(coords) <= REG_LARGE_TILE_THRESHOLD else REG_CHECK_DPI_LARGE
    px_per_mm = check_dpi / 25.4
    shift_px = {
        p: (int(round(shifts_mm.get(p, (0.0, 0.0))[0] * px_per_mm)), int(round(shifts_mm.get(p, (0.0, 0.0))[1] * px_per_mm)))
        for p in target_plates
    }

    # 1) タイトなスーパータイル一括抽出 + MuPDF 直接クロップ + 接触シーム事前計算
    raw_by_coord = _extract_reg_tiles_batched(
        pdf_path,
        page_idx,
        page_w_mm,
        page_h_mm,
        coords,
        pad_mm,
        check_dpi,
        target_plates,
        tile_present_map,
        known_spots,
        reg_cache,
    )

    # 2) シームアンカー型・純 C++ 直列検出（Windows でのスレッド競合＆OpenCV スピンを完全回避）
    min_gap_clamped = max(0.02, float(min_gap_mm))
    ov_full = np.zeros((ov_h, ov_w), dtype=np.uint8)
    tile_dims: dict[tuple[int, int], tuple[int, int]] = {}
    tile_crops: dict[tuple[int, int], list[tuple[int, int, np.ndarray, int]]] = {}
    all_raw_findings: list[dict[str, Any]] = []
    total_gap_px = 0

    with cv2_single_thread_pool_guard(1):
        for coord in coords:
            tx, ty = coord
            tile_data = raw_by_coord[coord]
            crops, t_gap_px = _detect_tile_seam_anchored(
                tile_data,
                target_set,
                shifts_mm,
                shift_px,
                tx,
                ty,
                page_w_mm,
                page_h_mm,
                check_dpi,
                min_gap_clamped,
                page_idx,
                ov_full,
                all_raw_findings,
            )
            if t_gap_px > 0 and crops:
                tile_dims[coord] = (tile_data.height, tile_data.width)
                tile_crops[coord] = crops
                total_gap_px += t_gap_px

        if total_gap_px > 0:
            bx, by, bw_o, bh_o = cv2.boundingRect(ov_full)
            if bw_o > 0 and bh_o > 0:
                dy0 = max(0, by - 1)
                dy1 = min(ov_h, by + bh_o + 1)
                dx0 = max(0, bx - 1)
                dx1 = min(ov_w, bx + bw_o + 1)
                ov_full[dy0:dy1, dx0:dx1] = cv2.dilate(ov_full[dy0:dy1, dx0:dx1], _OV_DILATE_KERNEL)

    ov_png = encode_reg_gap_overlay_png(ov_full)
    ov_key = uuid.uuid4().hex[:12]
    reg_cache.put_overlay(
        ov_key,
        RegistrationAnalysisCacheEntry(
            page_idx=page_idx,
            overview_png=ov_png,
            tile_dims=tile_dims,
            tile_crops=tile_crops,
            tile_pngs={},
        ),
    )

    findings = _merge_nearby_gap_findings(all_raw_findings)
    return {
        "page": page_idx,
        "dpi": int(round(check_dpi)),
        "findings": [f.model_dump() for f in findings],
        "overlay_key": ov_key,
        "gap_tiles": [f"{tx}_{ty}" for tx, ty in sorted(tile_crops.keys())],
        "gap_pixel_count": total_gap_px,
        "checked_tiles": len(coords),
    }


def get_reg_tile_overlay_png(
    reg_cache: RegistrationCache,
    overlay_key: str,
    tx: int,
    ty: int,
) -> bytes | None:
    """遅延クロップ合成でタイル単位の白フチハイライト透過 PNG を返す（該当タイルに白フチなしなら None）。"""
    entry = reg_cache.get_overlay(overlay_key)
    if entry is None:
        return None
    cached = entry.tile_pngs.get((tx, ty))
    if cached is not None:
        return cached
    crops = entry.tile_crops.get((tx, ty))
    dims = entry.tile_dims.get((tx, ty))
    if not crops or dims is None:
        return None
    th, tw = dims
    mask = np.zeros((th, tw), dtype=np.uint8)
    for ox0, oy0, crop_255, val in crops:
        ch, cw = crop_255.shape
        dst = mask[oy0 : oy0 + ch, ox0 : ox0 + cw]
        if val == 2:
            dst[crop_255 > 0] = 2
        else:
            dst[(crop_255 > 0) & (dst == 0)] = 1
    png = encode_reg_gap_overlay_png(mask)
    entry.tile_pngs[(tx, ty)] = png
    return png
