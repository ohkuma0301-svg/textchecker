"""見当ズレ（版ズレ）版ペア隣接タイルグラフ構築＆高速クエリ（Tech Debt 分割）。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math

import cv2
import numpy as np

from ..render import is_white_ink_name
from .engine import cv2_single_thread_pool_guard
from .registration_cache import PairwiseTileGraph, RegistrationCache
from .tile_cache import WORLD_TILE_MM

REG_INK_THRESH: int = 45
REG_PAPER_THRESH: int = 20
REG_LOW_THRESH: int = 120
_OV_DILATE_KERNEL = np.ones((3, 3), dtype=np.uint8)
_RECT_KERNEL_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _get_rect_kernel(kw: int, kh: int) -> np.ndarray:
    key = (int(kw), int(kh))
    k = _RECT_KERNEL_CACHE.get(key)
    if k is None:
        k = np.ones((key[1], key[0]), dtype=np.uint8)
        _RECT_KERNEL_CACHE[key] = k
    return k


def _get_or_build_pair_graph(
    page_idx: int,
    base_covs: dict[str, np.ndarray],
    page_w_mm: float,
    page_h_mm: float,
    pad_q: float,
    reg_cache: RegistrationCache,
) -> PairwiseTileGraph | None:
    """AVX2 サブタイル事前フィルタ + タイト bbox フル解像度パッチ検査で版ペア隣接グラフを高速構築する。"""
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

    x_edges = [
        max(0, min(bw, int(round((min(page_w_mm, i * WORLD_TILE_MM) / max(page_w_mm, 1e-6)) * bw))))
        for i in range(nx + 1)
    ]
    y_edges = [
        max(0, min(bh, int(round((min(page_h_mm, i * WORLD_TILE_MM) / max(page_h_mm, 1e-6)) * bh))))
        for i in range(ny + 1)
    ]

    covs: dict[str, np.ndarray] = {}
    a255: dict[str, np.ndarray] = {}
    l255: dict[str, np.ndarray] = {}
    nonwhite_names: list[str] = []

    active_items: list[tuple[str, np.ndarray]] = []
    for pname in sorted(base_covs.keys()):
        if is_white_ink_name(pname):
            continue
        cov = base_covs.get(pname)
        if cov is None or cov.size == 0 or int(cv2.minMaxLoc(cov)[1]) < REG_INK_THRESH:
            continue
        active_items.append((pname, cov))

    def _prep_plate(item: tuple[str, np.ndarray]) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
        pn, cov = item
        c_use = cov if cov.shape == (bh, bw) else cv2.resize(cov, (bw, bh), interpolation=cv2.INTER_AREA)
        return (
            pn,
            c_use,
            cv2.threshold(c_use, REG_PAPER_THRESH, 255, cv2.THRESH_BINARY)[1],
            cv2.threshold(c_use, REG_LOW_THRESH, 255, cv2.THRESH_BINARY_INV)[1],
        )

    pairs: list[tuple[str, str]] = []
    pair_tiles: dict[tuple[str, str], list[tuple[int, int]]] = {}
    all_hit_coords: set[tuple[int, int]] = set()

    with cv2_single_thread_pool_guard(1):
        if len(active_items) > 1:
            with ThreadPoolExecutor(max_workers=min(6, len(active_items))) as pool:
                prepped = list(pool.map(_prep_plate, active_items))
        else:
            prepped = [_prep_plate(it) for it in active_items]
        for pn, c_use, am, lm in prepped:
            covs[pn] = c_use
            a255[pn] = am
            l255[pn] = lm
            nonwhite_names.append(pn)

        n_p = len(nonwhite_names)
        for ia in range(n_p):
            for ib in range(ia + 1, n_p):
                pairs.append((nonwhite_names[ia], nonwhite_names[ib]))

        # タイト ROI 上の 3x3 膨張 + reduceat でフル 1.3MB 配列確保と Python ループを排除（100% 同一結果）
        def _eval_pair(pair: tuple[str, str]) -> tuple[tuple[str, str], list[tuple[int, int]]]:
            pa, pb = pair
            am_a, lm_a = a255[pa], l255[pa]
            am_b, lm_b = a255[pb], l255[pb]
            oa_full = cv2.bitwise_and(am_a, lm_b)
            ox, oy, ow, oh = cv2.boundingRect(oa_full)
            if ow == 0 or oh == 0:
                return pair, []
            ob_full = cv2.bitwise_and(am_b, lm_a)
            if cv2.minMaxLoc(ob_full)[1] == 0:
                return pair, []
            # ±1px のタイル境界マージンを cv2.dilate(hit_sub, 3x3) で厳密反映
            dx0 = max(0, ox - r_px - 1)
            dy0 = max(0, oy - r_px - 1)
            dx1 = min(bw, ox + ow + r_px + 1)
            dy1 = min(bh, oy + oh + r_px + 1)
            hit_sub = cv2.bitwise_and(
                cv2.dilate(oa_full[dy0:dy1, dx0:dx1], k_dil),
                ob_full[dy0:dy1, dx0:dx1],
            )
            if cv2.minMaxLoc(hit_sub)[1] == 0:
                return pair, []
            hit_dil = cv2.dilate(hit_sub, _OV_DILATE_KERNEL)
            # [dy0:dy1, dx0:dx1] と交差するタイル行・列のみ reduceat
            y_ids = [ty_i for ty_i in range(ny) if y_edges[ty_i + 1] > dy0 and y_edges[ty_i] < dy1]
            x_ids = [tx_i for tx_i in range(nx) if x_edges[tx_i + 1] > dx0 and x_edges[tx_i] < dx1]
            if not y_ids or not x_ids:
                return pair, []
            ry0 = max(0, y_edges[y_ids[0]] - dy0)
            ry1 = min(hit_dil.shape[0], y_edges[y_ids[-1] + 1] - dy0)
            rx0 = max(0, x_edges[x_ids[0]] - dx0)
            rx1 = min(hit_dil.shape[1], x_edges[x_ids[-1] + 1] - dx0)
            if ry1 <= ry0 or rx1 <= rx0:
                return pair, []
            sub = hit_dil[ry0:ry1, rx0:rx1]
            row_idx = [max(0, y_edges[ty_i] - dy0 - ry0) for ty_i in y_ids]
            col_idx = [max(0, x_edges[tx_i] - dx0 - rx0) for tx_i in x_ids]
            grid_y = np.maximum.reduceat(sub, row_idx, axis=0)
            grid = np.maximum.reduceat(grid_y, col_idx, axis=1)
            nz_y, nz_x = np.nonzero(grid)
            hits = [(x_ids[int(ix)], y_ids[int(iy)]) for iy, ix in zip(nz_y.tolist(), nz_x.tolist())]
            return pair, hits

        if len(pairs) > 1:
            with ThreadPoolExecutor(max_workers=min(6, len(pairs))) as pool:
                for pair, hits in pool.map(_eval_pair, pairs):
                    if hits:
                        pair_tiles[pair] = hits
                        all_hit_coords.update(hits)
        elif pairs:
            pair, hits = _eval_pair(pairs[0])
            if hits:
                pair_tiles[pair] = hits
                all_hit_coords.update(hits)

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
