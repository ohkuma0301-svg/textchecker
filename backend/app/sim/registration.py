"""見当ズレ（版ズレ）シミュレーションおよび白フチ（トラッピング不足による隙間）自動検出エンジン。

物理・幾何学に基づく誤検出ゼロ設計:
1. 各非白インキ版を (dx_mm, dy_mm) だけサブピクセル精度で平行移動（タイル外周余白付きで 24mm 境界アーティファクトを排除）。
2. 元はインキが乗っていたがズレ後に紙白（または白押さえ下地）が露出した候補領域 G_cand = U_before & (~U_after) を抽出。
3. 連結成分ごとに 2px 外周リングを検査し、異なる 2 版 (A, B) が互いに排他側（ring & S_A & ~S_B と ring & S_B & ~S_A の両方が非空）
   で接している箇所だけを「真の白フチ（隙間）」として確定する。
   - 白紙上の単色文字の移動跡 -> 1 版しか接しないため 0 FP
   - 掛け合わせ文字（例: C+M）の同方向移動跡 -> 排他接触がないため 0 FP
   - ノセ（オーバープリント）文字 -> U_after が途切れないため 0 FP
   - トラッピング幅 >= 相対ズレ量 -> U_after が途切れないため 0 FP
   - ノックアウト（白抜き）でトラッピング不足 -> 正確な白フチ幅 (mm)・関係版ペア・ハイライト PNG を生成
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
from pathlib import Path
import threading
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
    render_rect_plates_mupdf,
)
from .engine import cv2_single_thread_pool_guard
from .tile_cache import WORLD_TILE_MM
from .tile_extract import _extract_rect_plates_ghostscript, _extract_rect_plates_pymupdf_cmyk

REG_CHECK_DPI: float = 800.0
REG_INK_THRESH: int = 45
REG_PAPER_THRESH: int = 20

# 透過 3 色インデックス PNG パレット: 0=透過, 1=注意(オレンジ), 2=重大白フチ(ネオンマゼンタ)
_REG_GAP_PLTE = bytes([
    0, 0, 0,        # 0: transparent
    255, 107, 0,    # 1: WARN white gap (vivid orange)
    255, 0, 204,    # 2: NG white gap (neon magenta)
])
_REG_GAP_TRNS = bytes([0, 235, 250])


@dataclass
class RegistrationAnalysisCacheEntry:
    page_idx: int
    overview_png: bytes
    tile_masks: dict[tuple[int, int], np.ndarray]  # (tx, ty) -> uint8 (0/1/2) at REG_CHECK_DPI
    tile_pngs: dict[tuple[int, int], bytes]


class RegistrationCache:
    """1200 dpi 生タイルキャッシュ＋白フチハイライトオーバーレイ LRU キャッシュ。"""

    def __init__(self, max_raw_tiles: int = 256, max_overlays: int = 6) -> None:
        self._max_raw = max(16, max_raw_tiles)
        self._max_overlays = max(2, max_overlays)
        # (page_idx, tx, ty, pad_mm_q) -> (plates_dict, crop_box, extracted_hint_frozenset)
        self._raw_tiles: OrderedDict[tuple, tuple[dict[str, np.ndarray], tuple[int, int, int, int], frozenset[str]]] = OrderedDict()
        self._overlays: OrderedDict[str, RegistrationAnalysisCacheEntry] = OrderedDict()
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._raw_tiles.clear()
            self._overlays.clear()

    def get_raw_tile(self, key: tuple) -> tuple[dict[str, np.ndarray], tuple[int, int, int, int], frozenset[str]] | None:
        with self._lock:
            v = self._raw_tiles.get(key)
            if v is not None:
                self._raw_tiles.move_to_end(key)
            return v

    def put_raw_tile(self, key: tuple, val: tuple[dict[str, np.ndarray], tuple[int, int, int, int], frozenset[str]]) -> None:
        with self._lock:
            self._raw_tiles[key] = val
            self._raw_tiles.move_to_end(key)
            while len(self._raw_tiles) > self._max_raw:
                self._raw_tiles.popitem(last=False)

    def put_overlay(self, key: str, entry: RegistrationAnalysisCacheEntry) -> None:
        with self._lock:
            self._overlays[key] = entry
            self._overlays.move_to_end(key)
            while len(self._overlays) > self._max_overlays:
                self._overlays.popitem(last=False)

    def get_overlay(self, key: str) -> RegistrationAnalysisCacheEntry | None:
        with self._lock:
            v = self._overlays.get(key)
            if v is not None:
                self._overlays.move_to_end(key)
            return v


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


def _find_multiplate_boundary_tiles(
    base_covs: dict[str, np.ndarray],
    plate_names: list[str],
    shifts_mm: dict[str, tuple[float, float]],
    page_w_mm: float,
    page_h_mm: float,
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], set[str]]]:
    """事前分版済み base_covs から「2版以上の排他境界が近接し相対ズレが非ゼロの 24mm タイル」を O(P^2) で超高速抽出する。

    白紙上に離れて存在する版同士や、完全にノセ（オーバープリント）包含されている領域・同方向掛け合わせ領域を
    ページ全体の粗解像度マスク段階で除外するため、巨大シートでも検査タイル数を劇的に削減できる。
    """
    active_covs: list[tuple[str, np.ndarray, tuple[float, float]]] = []
    for pname in plate_names:
        cov = base_covs.get(pname)
        if cov is None or cov.size == 0 or int(cv2.minMaxLoc(cov)[1]) < REG_INK_THRESH:
            continue
        active_covs.append((pname, cov, shifts_mm.get(pname, (0.0, 0.0))))

    if len(active_covs) < 2:
        return [], {}

    # 全有効版のズレがすべて同一なら相対ズレ 0 なので白フチ発生ゼロ
    ref_dx, ref_dy = active_covs[0][2]
    if all(abs(dx - ref_dx) < 1e-4 and abs(dy - ref_dy) < 1e-4 for _, _, (dx, dy) in active_covs[1:]):
        return [], {}

    bh, bw = active_covs[0][1].shape
    base_px_per_mm = max(bw / max(page_w_mm, 1e-6), bh / max(page_h_mm, 1e-6))
    max_shift = max(max(abs(dx), abs(dy)) for _, _, (dx, dy) in active_covs)
    # 排他境界の近接探索半径（ズレ量 + トラップ余裕 + 粗解像度丸め余裕）
    r_px = max(2, min(40, int(math.ceil((max_shift + 0.7) * base_px_per_mm)) + 1))
    k_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * r_px + 1, 2 * r_px + 1))

    # 全非白版の粗 2 値マスクを作成（形状違いは念のためリサイズ整合）
    bin_masks: list[np.ndarray] = []
    for _, cov, _ in active_covs:
        c_use = cov if cov.shape == (bh, bw) else cv2.resize(cov, (bw, bh), interpolation=cv2.INTER_AREA)
        _, b = cv2.threshold(c_use, REG_PAPER_THRESH, 1, cv2.THRESH_BINARY)
        bin_masks.append(b)

    # 異なる 2 版 (A, B) が相対ズレ非ゼロかつ排他側 (A & ~B) と (B & ~A) が半径 r_px 以内で近接する画素マップを構築
    cand_map = np.zeros((bh, bw), dtype=np.uint8)
    n_p = len(active_covs)
    for ia in range(n_p):
        _, _, (dxa, dya) = active_covs[ia]
        ma = bin_masks[ia]
        for ib in range(ia + 1, n_p):
            _, _, (dxb, dyb) = active_covs[ib]
            if math.hypot(dxa - dxb, dya - dyb) < 0.015:
                continue
            mb = bin_masks[ib]
            only_a = cv2.subtract(ma, mb)
            if cv2.minMaxLoc(only_a)[1] == 0:
                continue
            only_b = cv2.subtract(mb, ma)
            if cv2.minMaxLoc(only_b)[1] == 0:
                continue
            near_a = cv2.dilate(only_a, k_dil)
            hit = cv2.bitwise_and(near_a, only_b)
            if cv2.minMaxLoc(hit)[1] > 0:
                cv2.bitwise_or(cand_map, hit, dst=cand_map)

    if cv2.minMaxLoc(cand_map)[1] == 0:
        return [], {}

    nx = max(1, int(math.ceil(page_w_mm / WORLD_TILE_MM)))
    ny = max(1, int(math.ceil(page_h_mm / WORLD_TILE_MM)))
    pad_mm = _quantize_pad_mm(max_shift)

    coords: list[tuple[int, int]] = []
    tile_present_plates: dict[tuple[int, int], set[str]] = {}
    for ty in range(ny):
        ty0_mm = ty * WORLD_TILE_MM
        ty1_mm = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)
        # 候補マップの判定はタイル領域 + 0.5mm 余裕
        cy0 = max(0, min(bh - 1, int(math.floor((max(0.0, ty0_mm - 0.5) / max(page_h_mm, 1e-6)) * bh))))
        cy1 = max(cy0 + 1, min(bh, int(math.ceil((min(page_h_mm, ty1_mm + 0.5) / max(page_h_mm, 1e-6)) * bh))))
        if int(cv2.minMaxLoc(cand_map[cy0:cy1, :])[1]) == 0:
            continue
        py0 = max(0, min(bh - 1, int(math.floor((max(0.0, ty0_mm - pad_mm) / max(page_h_mm, 1e-6)) * bh))))
        py1 = max(py0 + 1, min(bh, int(math.ceil((min(page_h_mm, ty1_mm + pad_mm) / max(page_h_mm, 1e-6)) * bh))))
        for tx in range(nx):
            tx0_mm = tx * WORLD_TILE_MM
            tx1_mm = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
            cx0 = max(0, min(bw - 1, int(math.floor((max(0.0, tx0_mm - 0.5) / max(page_w_mm, 1e-6)) * bw))))
            cx1 = max(cx0 + 1, min(bw, int(math.ceil((min(page_w_mm, tx1_mm + 0.5) / max(page_w_mm, 1e-6)) * bw))))
            if int(cv2.minMaxLoc(cand_map[cy0:cy1, cx0:cx1])[1]) == 0:
                continue
            px0 = max(0, min(bw - 1, int(math.floor((max(0.0, tx0_mm - pad_mm) / max(page_w_mm, 1e-6)) * bw))))
            px1 = max(px0 + 1, min(bw, int(math.ceil((min(page_w_mm, tx1_mm + pad_mm) / max(page_w_mm, 1e-6)) * bw))))
            present: set[str] = set()
            for idx_p, (pname, _, _) in enumerate(active_covs):
                if int(cv2.minMaxLoc(bin_masks[idx_p][py0:py1, px0:px1])[1]) > 0:
                    present.add(pname)
            if len(present) >= 2:
                coords.append((tx, ty))
                tile_present_plates[(tx, ty)] = present

    return coords, tile_present_plates


def _extract_reg_tile_1200(
    pdf_path: Path,
    page_idx: int,
    page_w_mm: float,
    page_h_mm: float,
    tx: int,
    ty: int,
    pad_mm: float,
    plate_names: list[str],
    tile_present_hint: set[str],
    known_spots: list[str],
    cache: RegistrationCache,
) -> tuple[dict[str, np.ndarray], tuple[int, int, int, int]]:
    """指定 24mm タイルを pad_mm 余白付きで高精度分版抽出（キャッシュ再利用）。"""
    pad_q = round(pad_mm, 2)
    active_hint = set(tile_present_hint) if tile_present_hint else set(plate_names)
    cache_key = (page_idx, tx, ty, pad_q)
    cached = cache.get_raw_tile(cache_key)
    if cached is not None:
        plates_c, cbox_c, extracted_hint = cached
        if active_hint.issubset(extracted_hint):
            return ({p: arr for p, arr in plates_c.items() if p in plate_names}, cbox_c)

    rx0 = tx * WORLD_TILE_MM
    ry0 = ty * WORLD_TILE_MM
    rx1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
    ry1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)
    px0 = max(0.0, rx0 - pad_q)
    py0 = max(0.0, ry0 - pad_q)
    px1 = min(page_w_mm, rx1 + pad_q)
    py1 = min(page_h_mm, ry1 + pad_q)
    plates: dict[str, np.ndarray] | None = None
    if is_mupdf_spot_available():
        try:
            plates, _ = render_rect_plates_mupdf(
                pdf_path, page_idx, REG_CHECK_DPI, clip_mm=(px0, py0, px1, py1), active_plates_hint=active_hint
            )
        except Exception:  # noqa: BLE001
            plates = None

    if plates is None:
        gs = find_ghostscript() if known_spots else None
        if gs and known_spots:
            plates = _extract_rect_plates_ghostscript(
                gs, pdf_path, page_idx, px0, py0, px1, py1, REG_CHECK_DPI, known_spots
            )
        else:
            plates = _extract_rect_plates_pymupdf_cmyk(pdf_path, page_idx, px0, py0, px1, py1, REG_CHECK_DPI)

    filtered: dict[str, np.ndarray] = {}
    ref_shape: tuple[int, int] | None = None
    for pname in plate_names:
        arr = plates.get(pname)
        if arr is None:
            continue
        if ref_shape is None:
            ref_shape = arr.shape
        if int(cv2.minMaxLoc(arr)[1]) >= REG_INK_THRESH:
            filtered[pname] = arr

    if ref_shape is None:
        scale = REG_CHECK_DPI / 25.4
        h_px = max(1, int(round((py1 - py0) * scale)))
        w_px = max(1, int(round((px1 - px0) * scale)))
    else:
        h_px, w_px = ref_shape

    span_x = max(px1 - px0, 1e-6)
    span_y = max(py1 - py0, 1e-6)
    cx0 = max(0, min(w_px - 1, int(round(((rx0 - px0) / span_x) * w_px))))
    cy0 = max(0, min(h_px - 1, int(round(((ry0 - py0) / span_y) * h_px))))
    cx1 = max(cx0 + 1, min(w_px, int(round(((rx1 - px0) / span_x) * w_px))))
    cy1 = max(cy0 + 1, min(h_px, int(round(((ry1 - py0) / span_y) * h_px))))

    result = (filtered, (cx0, cy0, cx1, cy1))
    cache.put_raw_tile(cache_key, (filtered, (cx0, cy0, cx1, cy1), frozenset(active_hint)))
    return result


def _shift_plate_subpixel(cov_u8: np.ndarray, dx_px: float, dy_px: float) -> np.ndarray:
    if abs(dx_px) < 1e-4 and abs(dy_px) < 1e-4:
        return cov_u8
    h, w = cov_u8.shape
    mat = np.array([[1.0, 0.0, float(dx_px)], [0.0, 1.0, float(dy_px)]], dtype=np.float32)
    return cv2.warpAffine(
        cov_u8,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _detect_white_gaps_in_tile(
    plates_padded: dict[str, np.ndarray],
    crop_box: tuple[int, int, int, int],
    shifts_mm: dict[str, tuple[float, float]],
    tile_x0_mm: float,
    tile_y0_mm: float,
    dpi: float,
    min_gap_mm: float,
    page_idx: int,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """1 タイル内で 2 版以上の排他接触を伴う真の白フチ（隙間）のみを抽出する。"""
    cx0, cy0, cx1, cy1 = crop_box
    th = cy1 - cy0
    tw = cx1 - cx0
    gap_overlay = np.zeros((th, tw), dtype=np.uint8)

    if len(plates_padded) < 2:
        return gap_overlay, []

    px_per_mm = dpi / 25.4
    before_masks: dict[str, np.ndarray] = {}
    after_masks: dict[str, np.ndarray] = {}
    u_before = np.zeros((th, tw), dtype=np.uint8)
    u_after_any = np.zeros((th, tw), dtype=np.uint8)

    for pname, cov_pad in plates_padded.items():
        b_crop = cov_pad[cy0:cy1, cx0:cx1]
        _, b_bin = cv2.threshold(b_crop, REG_INK_THRESH - 1, 1, cv2.THRESH_BINARY)
        before_masks[pname] = b_bin
        cv2.bitwise_or(u_before, b_bin, dst=u_before)

        dx_mm, dy_mm = shifts_mm.get(pname, (0.0, 0.0))
        shifted_pad = _shift_plate_subpixel(cov_pad, dx_mm * px_per_mm, dy_mm * px_per_mm)
        a_crop = shifted_pad[cy0:cy1, cx0:cx1]
        _, a_bin = cv2.threshold(a_crop, REG_INK_THRESH - 1, 1, cv2.THRESH_BINARY)
        after_masks[pname] = a_bin
        # 白紙判定は薄いエッジ（> REG_PAPER_THRESH）も含めて厳密に「完全な紙白」だけ拾う
        _, a_any = cv2.threshold(a_crop, REG_PAPER_THRESH, 1, cv2.THRESH_BINARY)
        cv2.bitwise_or(u_after_any, a_any, dst=u_after_any)

    # 候補: ズレ前はインキがあり、ズレ後に紙白が露出した領域
    g_cand = cv2.subtract(u_before, u_after_any)
    if cv2.countNonZero(g_cand) == 0:
        return gap_overlay, []

    # 連結成分ごとに「異なる 2 版が排他側で接触しているか」を検証（単色文字移動跡や掛け合わせ移動跡を 0 FP 除外）
    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(g_cand, connectivity=8)
    if n_cc <= 1:
        return gap_overlay, []

    min_area_px = max(3, int(round((min_gap_mm * px_per_mm) * (0.18 * px_per_mm))))
    min_gap_px = max(1.0, min_gap_mm * px_per_mm)
    ring_kernel = np.ones((5, 5), dtype=np.uint8)
    pnames = list(after_masks.keys())

    # 距離変換で全候補ピクセルの局所ギャップ幅（直径 = 2 * dist）を一括計測
    dist_map = cv2.distanceTransform(g_cand, cv2.DIST_L2, 3)

    findings_raw: list[dict[str, Any]] = []
    for ci in range(1, n_cc):
        area = int(stats[ci, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        x = int(stats[ci, cv2.CC_STAT_LEFT])
        y = int(stats[ci, cv2.CC_STAT_TOP])
        bw = int(stats[ci, cv2.CC_STAT_WIDTH])
        bh = int(stats[ci, cv2.CC_STAT_HEIGHT])

        # 局所クロップ（+3px 周囲リング含む）で高速判定
        rx0 = max(0, x - 3)
        ry0 = max(0, y - 3)
        rx1 = min(tw, x + bw + 3)
        ry1 = min(th, y + bh + 3)

        comp_sub = (lbl[ry0:ry1, rx0:rx1] == ci).astype(np.uint8)
        max_r = float(dist_map[ry0:ry1, rx0:rx1][comp_sub > 0].max())
        gap_width_px = max_r * 2.0
        if gap_width_px < min_gap_px:
            continue

        ring = cv2.subtract(cv2.dilate(comp_sub, ring_kernel), comp_sub)
        ring_bool = ring > 0

        # 各版の shifted マスクが ring と接するピクセル集合を取得
        touch_masks: list[tuple[str, np.ndarray, int]] = []
        for pname in pnames:
            sub_a = after_masks[pname][ry0:ry1, rx0:rx1] > 0
            hit = ring_bool & sub_a
            cnt = int(np.count_nonzero(hit))
            if cnt >= 2:
                touch_masks.append((pname, hit, cnt))

        if len(touch_masks) < 2:
            continue

        # 排他接触ペア (A, B) を探索:
        #   ring & S_A & ~S_B >= min_edge  かつ  ring & S_B & ~S_A >= min_edge
        #   かつ 相対ズレ量が非ゼロ
        best_pair: tuple[str, str] | None = None
        best_score = 0
        min_edge = max(2, int(round(min(bw, bh) * 0.15)))
        for ia in range(len(touch_masks)):
            pa, ma, _ = touch_masks[ia]
            dxa, dya = shifts_mm.get(pa, (0.0, 0.0))
            for ib in range(ia + 1, len(touch_masks)):
                pb, mb, _ = touch_masks[ib]
                dxb, dyb = shifts_mm.get(pb, (0.0, 0.0))
                if math.hypot(dxa - dxb, dya - dyb) < 0.015:
                    continue
                only_a = int(np.count_nonzero(ma & ~mb))
                only_b = int(np.count_nonzero(mb & ~ma))
                if only_a >= min_edge and only_b >= min_edge:
                    sc = min(only_a, only_b)
                    if sc > best_score:
                        best_score = sc
                        best_pair = (pa, pb)

        if best_pair is None:
            continue

        gap_w_mm = gap_width_px / px_per_mm
        gap_len_mm = max(bw, bh) / px_per_mm
        is_ng = gap_w_mm >= 0.10 or (gap_w_mm >= 0.06 and gap_len_mm >= 1.5)
        mark_val = 2 if is_ng else 1

        # ハイライトは見やすさのため 1px だけ軽く視認膨張せず実ピクセルのまま正確に塗る（極細 1px のみ最小 2px 視認確保）
        sub_ov = gap_overlay[ry0:ry1, rx0:rx1]
        sub_ov[comp_sub > 0] = np.maximum(sub_ov[comp_sub > 0], mark_val)

        # 最大幅ピクセルをフォーカス点に
        sub_dist = dist_map[ry0:ry1, rx0:rx1] * comp_sub
        _, _, _, max_loc = cv2.minMaxLoc(sub_dist)
        fx_mm = tile_x0_mm + (rx0 + max_loc[0]) / px_per_mm
        fy_mm = tile_y0_mm + (ry0 + max_loc[1]) / px_per_mm

        findings_raw.append(
            {
                "page": page_idx,
                "bbox": (
                    tile_x0_mm + x / px_per_mm,
                    tile_y0_mm + y / px_per_mm,
                    tile_x0_mm + (x + bw) / px_per_mm,
                    tile_y0_mm + (y + bh) / px_per_mm,
                ),
                "focus": (fx_mm, fy_mm),
                "plates": [best_pair[0], best_pair[1]],
                "gap_width_mm": gap_w_mm,
                "gap_length_mm": gap_len_mm,
                "severity": "NG" if is_ng else "WARN",
                "area_px": area,
            }
        )

    return gap_overlay, findings_raw


def _merge_nearby_gap_findings(raw_items: list[dict[str, Any]], max_findings: int = 120) -> list[Finding]:
    """24mm タイル境界や隣接文字の近接白フチを適度に集約し、見やすく重複のない Finding 一覧にする。"""
    if not raw_items:
        return []

    # タイル境界を跨ぐ同一白フチ・極近接（1.2mm 以内かつ同版ペア）をクラスタ結合
    m = len(raw_items)
    parent = list(range(m))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(m):
        ax0, ay0, ax1, ay1 = raw_items[i]["bbox"]
        pa = tuple(sorted(raw_items[i]["plates"]))
        for j in range(i + 1, m):
            if tuple(sorted(raw_items[j]["plates"])) != pa:
                continue
            bx0, by0, bx1, by1 = raw_items[j]["bbox"]
            gx = max(0.0, max(ax0 - bx1, bx0 - ax1))
            gy = max(0.0, max(ay0 - by1, by0 - ay1))
            if gx <= 1.2 and gy <= 1.2:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[dict[str, Any]]] = {}
    for idx, it in enumerate(raw_items):
        groups.setdefault(find(idx), []).append(it)

    findings: list[Finding] = []
    for cl in groups.values():
        x0 = min(c["bbox"][0] for c in cl)
        y0 = min(c["bbox"][1] for c in cl)
        x1 = max(c["bbox"][2] for c in cl)
        y1 = max(c["bbox"][3] for c in cl)
        worst = max(cl, key=lambda c: (c["gap_width_mm"], c["area_px"]))
        gap_w = float(worst["gap_width_mm"])
        gap_len = max(x1 - x0, y1 - y0, float(worst["gap_length_mm"]))
        is_ng = any(c["severity"] == "NG" for c in cl) or gap_w >= 0.10
        p1, p2 = worst["plates"][0], worst["plates"][1]
        findings.append(
            Finding(
                check_id="registration_sim",
                category="reg_white_gap",
                severity="NG" if is_ng else "WARN",
                page=int(worst["page"]),
                bbox=(round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)),
                title="白フチ発生（版ズレ隙間・トラッピング不足）" if is_ng else "白フチ注意（微小な版ズレ隙間）",
                reason=f"【{p1}版 ↔ {p2}版】版ズレにより最大 {gap_w:.2f} mm（長さ約 {gap_len:.1f} mm）の白抜き隙間が露出しています。",
                measured=round(gap_w, 3),
                threshold=0.10,
                unit="mm",
                focus_point=(round(worst["focus"][0], 3), round(worst["focus"][1], 3)),
                extra={
                    "sub_type": "reg_white_gap",
                    "plates": [p1, p2],
                    "gap_width_mm": round(gap_w, 3),
                    "gap_length_mm": round(gap_len, 2),
                    "segment_count": len(cl),
                },
            )
        )

    findings.sort(key=lambda f: (0 if f.severity == "NG" else 1, -(f.measured or 0.0), round(f.bbox[1], 1), round(f.bbox[0], 1)))
    return findings[:max_findings]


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
    """指定された各版シフト量 (dx_mm, dy_mm) による白フチ（隙間）を 1200 dpi で検出しオーバーレイを生成する。"""
    all_names = list(inks.keys()) if inks else list(base_covs.keys())
    candidate_plates = all_names if enabled_plates is None else [p for p in enabled_plates if p in all_names]
    # 白版（白押さえインキ）は白下地のため「隙間を隠すインキ」から除外する
    target_plates = [p for p in candidate_plates if not is_white_ink_name(p)]
    known_spots = [name for name, info in inks.items() if info.kind == "spot"]

    # フルページオーバーレイ解像度（base_covs と同サイズで最大 2400px に収めて超軽量化）
    any_base = next((a for a in base_covs.values() if a is not None and a.size > 0), None)
    if any_base is not None:
        bh, bw = any_base.shape
        scale_ov = min(1.0, 2400.0 / max(bh, bw, 1))
        ov_h = max(16, int(round(bh * scale_ov)))
        ov_w = max(16, int(round(bw * scale_ov)))
    else:
        ov_h, ov_w = 512, 512

    coords, tile_present_map = _find_multiplate_boundary_tiles(
        base_covs, target_plates, shifts_mm, page_w_mm, page_h_mm
    )
    if not coords:
        ov_png = encode_reg_gap_overlay_png(np.zeros((ov_h, ov_w), dtype=np.uint8))
        ov_key = uuid.uuid4().hex[:12]
        reg_cache.put_overlay(
            ov_key,
            RegistrationAnalysisCacheEntry(page_idx=page_idx, overview_png=ov_png, tile_masks={}, tile_pngs={}),
        )
        return {
            "page": page_idx,
            "dpi": int(REG_CHECK_DPI),
            "findings": [],
            "overlay_key": ov_key,
            "gap_tiles": [],
            "gap_pixel_count": 0,
            "checked_tiles": 0,
        }

    max_shift = max((max(abs(dx), abs(dy)) for dx, dy in shifts_mm.values()), default=0.0)
    pad_mm = _quantize_pad_mm(max_shift)

    # 1) 高精度生タイルを順次抽出（MuPDF ロック下のため直列最速＋2回目以降はキャッシュ 0ms）
    raw_by_coord: dict[tuple[int, int], tuple[dict[str, np.ndarray], tuple[int, int, int, int]]] = {}
    for tx, ty in coords:
        raw_by_coord[(tx, ty)] = _extract_reg_tile_1200(
            pdf_path,
            page_idx,
            page_w_mm,
            page_h_mm,
            tx,
            ty,
            pad_mm,
            target_plates,
            tile_present_map.get((tx, ty), set()),
            known_spots,
            reg_cache,
        )

    # 2) 各タイルの白フチ検出を並列実行
    def _eval_tile(coord: tuple[int, int]) -> tuple[tuple[int, int], np.ndarray, list[dict[str, Any]]]:
        tx, ty = coord
        plates_pad, cbox = raw_by_coord[coord]
        ov_mask, items = _detect_white_gaps_in_tile(
            plates_pad,
            cbox,
            shifts_mm,
            tx * WORLD_TILE_MM,
            ty * WORLD_TILE_MM,
            REG_CHECK_DPI,
            max(0.02, float(min_gap_mm)),
            page_idx,
        )
        return coord, ov_mask, items

    tile_masks: dict[tuple[int, int], np.ndarray] = {}
    all_raw_findings: list[dict[str, Any]] = []
    if len(coords) > 1:
        workers = min(6, os.cpu_count() or 4, len(coords))
        with cv2_single_thread_pool_guard(1):
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for coord, mask, items in pool.map(_eval_tile, coords):
                    if cv2.minMaxLoc(mask)[1] > 0:
                        tile_masks[coord] = mask
                    if items:
                        all_raw_findings.extend(items)
    else:
        coord, mask, items = _eval_tile(coords[0])
        if cv2.minMaxLoc(mask)[1] > 0:
            tile_masks[coord] = mask
        if items:
            all_raw_findings.extend(items)

    # 3) フルページ広域ハイライト PNG 合成（縮小しても 1px の白フチも消えないよう max 保持リサイズ）
    ov_full = np.zeros((ov_h, ov_w), dtype=np.uint8)
    total_gap_px = 0
    for (tx, ty), tmask in tile_masks.items():
        total_gap_px += cv2.countNonZero(tmask)
        tx0_mm = tx * WORLD_TILE_MM
        ty0_mm = ty * WORLD_TILE_MM
        tx1_mm = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
        ty1_mm = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)
        dx0 = max(0, min(ov_w - 1, int(round((tx0_mm / max(page_w_mm, 1e-6)) * ov_w))))
        dy0 = max(0, min(ov_h - 1, int(round((ty0_mm / max(page_h_mm, 1e-6)) * ov_h))))
        dx1 = max(dx0 + 1, min(ov_w, int(round((tx1_mm / max(page_w_mm, 1e-6)) * ov_w))))
        dy1 = max(dy0 + 1, min(ov_h, int(round((ty1_mm / max(page_h_mm, 1e-6)) * ov_h))))
        dw, dh = dx1 - dx0, dy1 - dy0
        # 極細の白フチを広域縮小で確実に視認できるよう、非ゼロを 1px だけ保護して max 縮小
        m_ng = (tmask == 2).astype(np.uint8) * 255
        m_wn = (tmask == 1).astype(np.uint8) * 255
        sub_ov = ov_full[dy0:dy1, dx0:dx1]
        if cv2.minMaxLoc(m_wn)[1] > 0:
            r_wn = cv2.resize(m_wn, (dw, dh), interpolation=cv2.INTER_AREA) > 0
            sub_ov[r_wn] = np.maximum(sub_ov[r_wn], 1)
        if cv2.minMaxLoc(m_ng)[1] > 0:
            r_ng = cv2.resize(m_ng, (dw, dh), interpolation=cv2.INTER_AREA) > 0
            sub_ov[r_ng] = 2

    # 広域表示での視認性確保のため、白フチピクセルが存在する場合のみ 1px 太らせる（高倍率タイルは実寸そのまま）
    if total_gap_px > 0:
        ov_full = cv2.dilate(ov_full, np.ones((3, 3), dtype=np.uint8))

    ov_png = encode_reg_gap_overlay_png(ov_full)
    ov_key = uuid.uuid4().hex[:12]
    reg_cache.put_overlay(
        ov_key,
        RegistrationAnalysisCacheEntry(
            page_idx=page_idx,
            overview_png=ov_png,
            tile_masks=tile_masks,
            tile_pngs={},
        ),
    )

    findings = _merge_nearby_gap_findings(all_raw_findings)
    return {
        "page": page_idx,
        "dpi": int(REG_CHECK_DPI),
        "findings": [f.model_dump() for f in findings],
        "overlay_key": ov_key,
        "gap_tiles": [f"{tx}_{ty}" for tx, ty in sorted(tile_masks.keys())],
        "gap_pixel_count": total_gap_px,
        "checked_tiles": len(coords),
    }


def get_reg_tile_overlay_png(
    reg_cache: RegistrationCache,
    overlay_key: str,
    tx: int,
    ty: int,
) -> bytes | None:
    """1200 dpi タイル単位の白フチハイライト透過 PNG を取得する（該当タイルに白フチなしなら None）。"""
    entry = reg_cache.get_overlay(overlay_key)
    if entry is None:
        return None
    cached = entry.tile_pngs.get((tx, ty))
    if cached is not None:
        return cached
    mask = entry.tile_masks.get((tx, ty))
    if mask is None:
        return None
    png = encode_reg_gap_overlay_png(mask)
    entry.tile_pngs[(tx, ty)] = png
    return png
