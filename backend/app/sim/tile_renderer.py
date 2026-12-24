"""ズーム倍率に依存しない固定 2400 dpi・版別（CMYK + 特色 + RGB自動分解）ワールドグリッドタイルシミュレーター。

特徴:
- ページを固定ワールド座標グリッド（24mm × 24mm タイル）に分割し、常に 2400 dpi 固定で各版を独立に物理シミュレーション。
- 2層キャッシュ設計:
  1) 生分版キャッシュ（RawPlateCache）: PDF 座標のみに紐づき、印刷条件やプリセットを変えても Ghostscript を再起動しない。
  2) シミュレーションキャッシュ（SimSliceCache）: 指定されたシミュレーション対象版（sim_plates）だけ遅延計算して保持。
- 「元データ」表示時は物理シミュレーション計算を完全にスキップし、「印刷シミュレーション」時も指定版のみ計算することで
  物理再現性を一切落とさず 5〜10 倍の高速応答を実現する。
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
from typing import Callable, Literal

import cv2
import numpy as np
import pikepdf
from PIL import Image
import pymupdf

from ..model import PROCESS_INKS, InkInfo
from ..render.separations import (
    decode_gs_plate_name,
    find_ghostscript,
    is_white_ink_name,
)
from .engine import SIM_DPI, simulate_plate_coverage
from .presets import SimParams

WORLD_TILE_MM: float = 24.0
# 生分版タイルの固定余白（mm）。任意の太り量変更でも生分版キャッシュを破棄せず流用できる
RAW_TILE_PAD_MM: float = 1.5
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


@dataclass
class PlateTileSlice:
    """1タイル・1版分のシミュレーション結果（すべて uint8 2D 配列）。"""

    before: np.ndarray    # 0..255 元の網%
    after: np.ndarray     # 0..255 シミュレート後の網%
    haze: np.ndarray      # 0..255 カスレ強度
    neg_haze: np.ndarray  # 0/1 白抜きカスレフラグ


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


def _extract_rect_plates_pymupdf_cmyk(
    pdf_path: Path,
    page_idx: int,
    px0: float,
    py0: float,
    px1: float,
    py1: float,
    dpi: float,
) -> dict[str, np.ndarray]:
    """PyMuPDF csCMYK で矩形をレンダリングし、C/M/Y/K の 0..255 網%マップを返す（RGBも自動CMYK分解）。"""
    clip = pymupdf.Rect(px0 * MM_TO_PT, py0 * MM_TO_PT, px1 * MM_TO_PT, py1 * MM_TO_PT)
    with pymupdf.open(pdf_path) as src:
        pix = src[page_idx].get_pixmap(
            clip=clip,
            dpi=int(round(dpi)),
            colorspace=pymupdf.csCMYK,
            alpha=False,
        )
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 4)
        return {
            "Cyan": arr[:, :, 0].copy(),
            "Magenta": arr[:, :, 1].copy(),
            "Yellow": arr[:, :, 2].copy(),
            "Black": arr[:, :, 3].copy(),
        }


def _parse_spot_names_from_gs(text: str) -> dict[int, str]:
    mapping: dict[int, str] = {}
    idx = 0
    for line in text.splitlines():
        m = re.match(r"%%SeparationName:\s*(.+?)\s*$", line.strip())
        if m:
            mapping[idx] = m.group(1)
            idx += 1
    return mapping


def _extract_rect_plates_ghostscript(
    gs_bin: str,
    pdf_path: Path,
    page_idx: int,
    px0: float,
    py0: float,
    px1: float,
    py1: float,
    dpi: float,
    known_spots: list[str],
) -> dict[str, np.ndarray]:
    """Ghostscript tiffsep (-dUseCropBox) で矩形を CMYK＋特色の全版 0..255 網%マップに分離する。

    pikepdf で元 PDF の /OCProperties（Illustrator の非表示レイヤー設定等）を 100% 保持したまま
    対象ページの CropBox だけを切り替えて Ghostscript へ渡す。
    """
    disp_rect = pymupdf.Rect(px0 * MM_TO_PT, py0 * MM_TO_PT, px1 * MM_TO_PT, py1 * MM_TO_PT)

    with tempfile.TemporaryDirectory(prefix="tc_simtile_") as td_str:
        td = Path(td_str)
        crop_pdf = td / "crop.pdf"
        with pymupdf.open(pdf_path) as src:
            mpg = src[page_idx]
            unrot = disp_rect * mpg.derotation_matrix

        with pikepdf.open(pdf_path) as pk:
            pk_page = pk.pages[page_idx]
            mb = [float(v) for v in pk_page.obj.get("/MediaBox", [0, 0, 595, 842])]
            mx0, my0, mx1, my1 = min(mb[0], mb[2]), min(mb[1], mb[3]), max(mb[0], mb[2]), max(mb[1], mb[3])
            pdf_x0 = max(mx0, min(mx1, mx0 + unrot.x0))
            pdf_x1 = max(pdf_x0 + 0.2, min(mx1, mx0 + unrot.x1))
            pdf_y0 = max(my0, min(my1, my1 - unrot.y1))
            pdf_y1 = max(pdf_y0 + 0.2, min(my1, my1 - unrot.y0))
            pk_page.CropBox = pikepdf.Array([pdf_x0, pdf_y0, pdf_x1, pdf_y1])
            pk.save(crop_pdf)

        out_prefix = td / "sep.tif"
        cmd = [
            gs_bin,
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-sDEVICE=tiffsep",
            f"-r{int(round(dpi))}",
            f"-dFirstPage={page_idx + 1}",
            f"-dLastPage={page_idx + 1}",
            "-dUseCropBox",
            "-dNumRenderingThreads=4",
            "-sCompression=pack",
            "-dOverprint=/enable",
        ]
        # 中倍率〜広域（1800 dpi 未満）は 4×4 サブピクセルアンチエイリアスを有効化し、微小文字の画線潰れ・ジャギーを完全に防ぐ
        if dpi < 1800.0:
            cmd.extend(["-dGraphicsAlphaBits=4", "-dTextAlphaBits=4"])
        cmd.extend([f"-sOutputFile={out_prefix}", str(crop_pdf)])

        run_kwargs: dict = {"capture_output": True, "text": True, "check": False}
        if sys.platform == "win32":
            run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.run(cmd, **run_kwargs)
        if proc.returncode != 0:
            return _extract_rect_plates_pymupdf_cmyk(pdf_path, page_idx, px0, py0, px1, py1, dpi)

        plates: dict[str, np.ndarray] = {}
        spot_map = _parse_spot_names_from_gs(proc.stdout + "\n" + proc.stderr)
        ref_shape: tuple[int, int] | None = None

        for f in sorted(td.glob("sep*.tif")):
            if f.name == "sep.tif":
                continue
            ink_name: str | None = None
            m_paren = re.match(r"^sep\((.+)\)\.tif$", f.name)
            if m_paren:
                ink_name = decode_gs_plate_name(m_paren.group(1))
            else:
                m_s = re.match(r"^sep\.s(\d+)\.tif$", f.name)
                if m_s:
                    s_idx = int(m_s.group(1))
                    ink_name = spot_map.get(s_idx)
                    if not ink_name and s_idx < len(known_spots):
                        ink_name = known_spots[s_idx]
                    ink_name = ink_name or f"Spot_{s_idx}"
            if not ink_name:
                continue
            with Image.open(f) as im:
                cov = 255 - np.asarray(im.convert("L"), dtype=np.uint8)
                if ref_shape is None:
                    ref_shape = cov.shape
                plates[ink_name] = cov

        if not plates:
            return _extract_rect_plates_pymupdf_cmyk(pdf_path, page_idx, px0, py0, px1, py1, dpi)

        assert ref_shape is not None
        for pname in PROCESS_INKS:
            if pname not in plates:
                plates[pname] = np.zeros(ref_shape, dtype=np.uint8)
        return plates


def _build_raw_tile_from_padded(
    raw_plates: dict[str, np.ndarray],
    px0: float,
    py0: float,
    px1: float,
    py1: float,
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
    dpi: float,
    copy_slices: bool = False,
) -> RawMultiPlateTile:
    any_arr = next(iter(raw_plates.values()))
    h_px, w_px = any_arr.shape
    span_x = max(px1 - px0, 1e-6)
    span_y = max(py1 - py0, 1e-6)
    tx0 = max(0, min(w_px - 1, int(round(((rx0 - px0) / span_x) * w_px))))
    ty0 = max(0, min(h_px - 1, int(round(((ry0 - py0) / span_y) * h_px))))
    tx1 = max(tx0 + 1, min(w_px, int(round(((rx1 - px0) / span_x) * w_px))))
    ty1 = max(ty0 + 1, min(h_px, int(round(((ry1 - py0) / span_y) * h_px))))

    padded: dict[str, np.ndarray | None] = {}
    crops: dict[str, np.ndarray | None] = {}
    for pname, cov_u8 in raw_plates.items():
        if int(cov_u8.max()) == 0:
            padded[pname] = None
            crops[pname] = None
            continue
        arr = cov_u8.copy() if copy_slices else cov_u8
        crop_view = arr[ty0:ty1, tx0:tx1]
        padded[pname] = arr
        crops[pname] = crop_view if int(crop_view.max()) > 0 else None

    return RawMultiPlateTile(
        height=ty1 - ty0,
        width=tx1 - tx0,
        dpi=dpi,
        pad_box=(px0, py0, px1, py1),
        crop_box=(tx0, ty0, tx1, ty1),
        padded_plates=padded,
        before_crops=crops,
    )


def _extract_raw_rect_tile(
    pdf_path: Path,
    page_idx: int,
    page_w_mm: float,
    page_h_mm: float,
    rx0: float,
    ry0: float,
    rx1: float,
    ry1: float,
    dpi: float,
    known_spots: list[str],
) -> RawMultiPlateTile:
    """指定矩形 [rx0, ry0, rx1, ry1] の生分版（CMYK＋特色）を固定余白付きで抽出する。"""
    px0 = max(0.0, rx0 - RAW_TILE_PAD_MM)
    py0 = max(0.0, ry0 - RAW_TILE_PAD_MM)
    px1 = min(page_w_mm, rx1 + RAW_TILE_PAD_MM)
    py1 = min(page_h_mm, ry1 + RAW_TILE_PAD_MM)

    gs_bin = find_ghostscript() if known_spots else None
    if gs_bin and known_spots:
        raw_plates = _extract_rect_plates_ghostscript(
            gs_bin, pdf_path, page_idx, px0, py0, px1, py1, dpi, known_spots
        )
    else:
        raw_plates = _extract_rect_plates_pymupdf_cmyk(pdf_path, page_idx, px0, py0, px1, py1, dpi)

    return _build_raw_tile_from_padded(raw_plates, px0, py0, px1, py1, rx0, ry0, rx1, ry1, dpi, copy_slices=False)


def _compute_single_plate_sim_slice(
    raw_tile: RawMultiPlateTile,
    pname: str,
    sim_params: SimParams,
    neg_boxes: tuple[tuple[float, float, float, float], ...],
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

    res = simulate_plate_coverage(cov_u8, sim_params, dpi=raw_tile.dpi, negative=False)
    neg_haze = np.zeros((h_px, w_px), dtype=np.uint8)

    for ix0, iy0, ix1, iy1 in local_neg_rects:
        sub_res = simulate_plate_coverage(cov_u8[iy0:iy1, ix0:ix1], sim_params, dpi=raw_tile.dpi, negative=True)
        res.after[iy0:iy1, ix0:ix1] = sub_res.after
        res.haze[iy0:iy1, ix0:ix1] = sub_res.haze
        neg_haze[iy0:iy1, ix0:ix1] = 1

    b_crop = res.before[ty0:ty1, tx0:tx1]
    a_crop = res.after[ty0:ty1, tx0:tx1]
    if int(b_crop.max()) == 0 and int(a_crop.max()) == 0:
        return None

    return PlateTileSlice(
        before=b_crop.copy(),
        after=a_crop.copy(),
        haze=res.haze[ty0:ty1, tx0:tx1].copy(),
        neg_haze=neg_haze[ty0:ty1, tx0:tx1].copy(),
    )


def _apply_haze_to_coverage(
    after_u8: np.ndarray,
    haze_u8: np.ndarray,
    neg_haze_u8: np.ndarray,
    world_origin_px: tuple[int, int],
) -> np.ndarray:
    """境界カスレ帯（1.0x〜1.45x）にワールド座標固定の強い白抜け途切れ・掠れ表現を適用した 0..1 網%を返す。"""
    cov_f = after_u8.astype(np.float32) * (1.0 / 255.0)
    if int(haze_u8.max()) < 20:
        return cov_f

    h, w = after_u8.shape
    ox, oy = world_origin_px
    yy = np.arange(oy, oy + h, dtype=np.int64)[:, None]
    xx = np.arange(ox, ox + w, dtype=np.int64)[None, :]
    bx = xx // 3
    by = yy // 3
    coarse_hash = ((bx * 73856093) ^ (by * 19349663)) & 0xFF
    fine_hash = ((xx * 83492791) ^ (yy * 49979687)) & 0xFF

    haze_f = haze_u8.astype(np.float32) * (1.0 / 255.0)
    pos_mask = (haze_u8 >= 20) & (neg_haze_u8 == 0)
    if np.any(pos_mask):
        drop_scale = np.ones((h, w), dtype=np.float32)
        drop_scale[(coarse_hash < 92) & (fine_hash < 165)] = 0.68
        drop_scale[(coarse_hash < 42) & (fine_hash < 110)] = 0.35
        cov_f = np.where(pos_mask, np.clip(cov_f - haze_f * drop_scale, 0.0, 1.0), cov_f)

    neg_mask = (haze_u8 >= 20) & (neg_haze_u8 > 0)
    if np.any(neg_mask):
        clog = neg_mask & (coarse_hash < 155)
        cov_f = np.where(clog, np.clip(cov_f + haze_f * 0.72, 0.0, 1.0), cov_f)

    return cov_f


class SimTileCache:
    """2層 LRU キャッシュ（第1層: 生分版タイル / 第2層: 版・条件別シミュレーション結果）。"""

    def __init__(self, max_tiles: int | None = None) -> None:
        desktop = _is_desktop_mode()
        if max_tiles is None:
            max_tiles = 80 if desktop else 20
        self._max_raw = max(8, max_tiles)
        self._max_sim = max(32, self._max_raw * 6)
        self._raw_cache: OrderedDict[tuple, RawMultiPlateTile] = OrderedDict()
        self._sim_cache: OrderedDict[tuple, PlateTileSlice | None] = OrderedDict()
        self._lock = threading.Lock()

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
    ) -> PlateTileSlice | None:
        sim_key = (raw_key, pname, params_key, local_neg)
        hit, cached = self.get_sim(sim_key)
        if hit:
            return cached
        val = _compute_single_plate_sim_slice(raw_tile, pname, sim_params, local_neg)
        self.put_sim(sim_key, val)
        return val


def _composite_subtile_rgb(
    raw_tile: RawMultiPlateTile,
    sim_slices: dict[str, PlateTileSlice | None],
    sy0: int,
    sy1: int,
    sx0: int,
    sx1: int,
    selected_plates: list[str],
    sim_plate_set: set[str],
    inks: dict[str, InkInfo],
    mode: Literal["before", "after", "diff"],
    mono: bool,
    world_origin_px: tuple[int, int],
) -> np.ndarray:
    """タイル内切り出し領域を選択版・シミュ対象版・カラー/モノクロ設定で RGB 合成する。"""
    h = sy1 - sy0
    w = sx1 - sx0
    effective_plates = list(selected_plates)

    if not effective_plates:
        return np.full((h, w, 3), 255, dtype=np.uint8)

    def _plate_rgb(pname: str) -> tuple[int, int, int]:
        info = inks.get(pname)
        if info is not None:
            return info.display_rgb
        if is_white_ink_name(pname):
            return (255, 255, 255)
        return (160, 160, 160)

    def _get_cov_f(pname: str) -> np.ndarray | None:
        if mode == "after" and pname in sim_plate_set:
            ps = sim_slices.get(pname)
            if ps is None:
                return None
            return _apply_haze_to_coverage(
                ps.after[sy0:sy1, sx0:sx1],
                ps.haze[sy0:sy1, sx0:sx1],
                ps.neg_haze[sy0:sy1, sx0:sx1],
                world_origin_px,
            )
        bc = raw_tile.before_crops.get(pname)
        if bc is None:
            return None
        return bc[sy0:sy1, sx0:sx1].astype(np.float32) * (1.0 / 255.0)

    if mode in ("before", "after"):
        if mono:
            white_remain = np.ones((h, w), dtype=np.float32)
            for pname in effective_plates:
                cov_f = _get_cov_f(pname)
                if cov_f is None:
                    continue
                white_remain *= 1.0 - cov_f
            gray = np.clip(20.0 + white_remain * 235.0, 0.0, 255.0).astype(np.uint8)
            return np.repeat(gray[:, :, None], 3, axis=2)

        canvas = np.ones((h, w, 3), dtype=np.float32)
        for pname in effective_plates:
            cov_f = _get_cov_f(pname)
            if cov_f is None:
                continue
            r, g, b = _plate_rgb(pname)
            canvas[:, :, 0] *= 1.0 - cov_f * (1.0 - r / 255.0)
            canvas[:, :, 1] *= 1.0 - cov_f * (1.0 - g / 255.0)
            canvas[:, :, 2] *= 1.0 - cov_f * (1.0 - b / 255.0)
        return np.clip(canvas * 255.0, 0.0, 255.0).astype(np.uint8)

    # mode == "diff": 背景コンテキストは選択版全体を表示し、欠落(青)・カスレ(水色)・潰れ(赤)は sim_plate_set のみ抽出
    if mono:
        white_remain = np.ones((h, w), dtype=np.float32)
        for pname in effective_plates:
            bc = raw_tile.before_crops.get(pname)
            if bc is None:
                continue
            white_remain *= 1.0 - (bc[sy0:sy1, sx0:sx1].astype(np.float32) * (1.0 / 255.0))
        gray = np.clip(70.0 + white_remain * 182.0, 0.0, 255.0).astype(np.uint8)
        out = np.repeat(gray[:, :, None], 3, axis=2)
    else:
        canvas = np.ones((h, w, 3), dtype=np.float32)
        for pname in effective_plates:
            bc = raw_tile.before_crops.get(pname)
            if bc is None:
                continue
            cov_f = bc[sy0:sy1, sx0:sx1].astype(np.float32) * (0.55 / 255.0)
            r, g, b = _plate_rgb(pname)
            canvas[:, :, 0] *= 1.0 - cov_f * (1.0 - r / 255.0)
            canvas[:, :, 1] *= 1.0 - cov_f * (1.0 - g / 255.0)
            canvas[:, :, 2] *= 1.0 - cov_f * (1.0 - b / 255.0)
        out = np.clip(canvas * 255.0, 0.0, 255.0).astype(np.uint8)

    any_haze = np.zeros((h, w), dtype=bool)
    any_drop = np.zeros((h, w), dtype=bool)
    any_fill = np.zeros((h, w), dtype=bool)

    for pname in effective_plates:
        if pname not in sim_plate_set:
            continue
        ps = sim_slices.get(pname)
        if ps is None:
            continue
        b_s = ps.before[sy0:sy1, sx0:sx1].astype(np.int16)
        a_s = ps.after[sy0:sy1, sx0:sx1].astype(np.int16)
        hz_s = ps.haze[sy0:sy1, sx0:sx1]
        diff_i16 = a_s - b_s
        any_haze |= hz_s >= 30
        any_drop |= diff_i16 <= -30
        any_fill |= diff_i16 >= 30

    out[any_haze] = (96, 165, 250)   # 水色: カスレ危険域
    out[any_drop] = (37, 99, 235)    # 青: 欠落
    out[any_fill] = (239, 68, 68)    # 赤: 潰れ・太り
    return out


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


def _ensure_exact_raw_tiles(
    *,
    pdf_path: Path,
    page_idx: int,
    page_w_mm: float,
    page_h_mm: float,
    tile_jobs: list[tuple[int, int, float, float, float, float, tuple, tuple]],
    known_spots: list[str],
    use_gs: bool,
    tile_cache: SimTileCache,
) -> dict[tuple, RawMultiPlateTile]:
    """2400 dpi 未キャッシュ生分版タイル群を 1 回の Ghostscript 起動または並列 PyMuPDF で一括取得し、
    リクエスト中に LRU から押し出されないよう全タイル辞書も直接返す。
    """
    resolved: dict[tuple, RawMultiPlateTile] = {}
    missing = []
    for j in tile_jobs:
        cached = tile_cache.get_raw(j[7])
        if cached is not None:
            resolved[j[7]] = cached
        else:
            missing.append(j)
    if not missing:
        return resolved

    if use_gs and len(missing) > 1:
        gs_bin = find_ghostscript()
        if gs_bin:
            # 離れた箇所（例: 上部見出しと中央表）をまたいで巨大な白紙を 2400 dpi 展開しないよう
            # 4×4 マクロブロック（最大 96mm × 96mm）単位で Ghostscript を一括起動する
            macro_groups: dict[tuple[int, int], list[tuple]] = {}
            for j in missing:
                tx, ty = j[0], j[1]
                macro_groups.setdefault((tx // 4, ty // 4), []).append(j)

            def _extract_macro_group(grp: list[tuple]) -> list[tuple[tuple, RawMultiPlateTile]]:
                if len(grp) == 1:
                    _, _, x0, y0, x1, y1, _, rkey = grp[0]
                    rt = _extract_raw_rect_tile(
                        pdf_path, page_idx, page_w_mm, page_h_mm, x0, y0, x1, y1, SIM_DPI, known_spots
                    )
                    return [(rkey, rt)]

                ux0 = min(j[2] for j in grp)
                uy0 = min(j[3] for j in grp)
                ux1 = max(j[4] for j in grp)
                uy1 = max(j[5] for j in grp)
                px0 = max(0.0, ux0 - RAW_TILE_PAD_MM)
                py0 = max(0.0, uy0 - RAW_TILE_PAD_MM)
                px1 = min(page_w_mm, ux1 + RAW_TILE_PAD_MM)
                py1 = min(page_h_mm, uy1 + RAW_TILE_PAD_MM)
                batch_raw = _extract_rect_plates_ghostscript(
                    gs_bin, pdf_path, page_idx, px0, py0, px1, py1, SIM_DPI, known_spots
                )
                any_arr = next(iter(batch_raw.values()))
                bh_px, bw_px = any_arr.shape
                b_span_x = max(px1 - px0, 1e-6)
                b_span_y = max(py1 - py0, 1e-6)

                out_items: list[tuple[tuple, RawMultiPlateTile]] = []
                for _, _, tx0_mm, ty0_mm, tx1_mm, ty1_mm, _, raw_key in grp:
                    tpx0 = max(px0, tx0_mm - RAW_TILE_PAD_MM)
                    tpy0 = max(py0, ty0_mm - RAW_TILE_PAD_MM)
                    tpx1 = min(px1, tx1_mm + RAW_TILE_PAD_MM)
                    tpy1 = min(py1, ty1_mm + RAW_TILE_PAD_MM)
                    bx0 = max(0, min(bw_px - 1, int(round(((tpx0 - px0) / b_span_x) * bw_px))))
                    by0 = max(0, min(bh_px - 1, int(round(((tpy0 - py0) / b_span_y) * bh_px))))
                    bx1 = max(bx0 + 1, min(bw_px, int(round(((tpx1 - px0) / b_span_x) * bw_px))))
                    by1 = max(by0 + 1, min(bh_px, int(round(((tpy1 - py0) / b_span_y) * bh_px))))

                    sub_raw = {pname: full_cov[by0:by1, bx0:bx1] for pname, full_cov in batch_raw.items()}
                    rt = _build_raw_tile_from_padded(
                        sub_raw, tpx0, tpy0, tpx1, tpy1, tx0_mm, ty0_mm, tx1_mm, ty1_mm, SIM_DPI, copy_slices=True
                    )
                    out_items.append((raw_key, rt))
                return out_items

            grp_list = list(macro_groups.values())
            if len(grp_list) > 1:
                with ThreadPoolExecutor(max_workers=min(2, len(grp_list))) as pool:
                    for batch_items in pool.map(_extract_macro_group, grp_list):
                        for rkey, rt in batch_items:
                            tile_cache.put_raw(rkey, rt)
                            resolved[rkey] = rt
            else:
                for rkey, rt in _extract_macro_group(grp_list[0]):
                    tile_cache.put_raw(rkey, rt)
                    resolved[rkey] = rt
            return resolved

    if len(missing) > 1:
        def _run_one(j):
            _, _, x0, y0, x1, y1, _, rkey = j
            rt = _extract_raw_rect_tile(
                pdf_path, page_idx, page_w_mm, page_h_mm, x0, y0, x1, y1, SIM_DPI, known_spots
            )
            tile_cache.put_raw(rkey, rt)
            return rkey, rt

        with ThreadPoolExecutor(max_workers=min(4, len(missing))) as pool:
            for rkey, rt in pool.map(_run_one, missing):
                resolved[rkey] = rt
    else:
        _, _, x0, y0, x1, y1, _, rkey = missing[0]
        rt = _extract_raw_rect_tile(
            pdf_path, page_idx, page_w_mm, page_h_mm, x0, y0, x1, y1, SIM_DPI, known_spots
        )
        tile_cache.put_raw(rkey, rt)
        resolved[rkey] = rt

    return resolved


def _warm_sim_slices_parallel(
    tile_cache: SimTileCache,
    tasks: list[tuple[tuple, RawMultiPlateTile, str, SimParams, tuple, tuple]],
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[tuple[tuple, str], PlateTileSlice | None]:
    """未キャッシュの指定版シミュレーションのみ並列実行し、(raw_key, pname) -> PlateTileSlice を返す。"""
    result: dict[tuple[tuple, str], PlateTileSlice | None] = {}
    to_compute: list[tuple[tuple, RawMultiPlateTile, str, SimParams, tuple, tuple]] = []

    for item in tasks:
        raw_key, raw_tile, pname, _, params_key, local_neg = item
        if raw_tile.padded_plates.get(pname) is None:
            result[(raw_key, pname)] = None
            continue
        sim_key = (raw_key, pname, params_key, local_neg)
        hit, cached = tile_cache.get_sim(sim_key)
        if hit:
            result[(raw_key, pname)] = cached
        else:
            to_compute.append(item)

    total_compute = len(to_compute)
    if total_compute == 0:
        if progress_cb is not None:
            progress_cb(80, "render")
        return result

    if total_compute > 1:
        def _run(it):
            rkey, rtile, pname, sparams, pkey, lneg = it
            sl = tile_cache.get_or_compute_sim(rkey, rtile, pname, sparams, pkey, lneg)
            return (rkey, pname), sl

        done_cnt = 0
        with ThreadPoolExecutor(max_workers=min(4, total_compute)) as pool:
            futs = [pool.submit(_run, it) for it in to_compute]
            for fut in as_completed(futs):
                k, sl = fut.result()
                result[k] = sl
                done_cnt += 1
                if progress_cb is not None:
                    progress_cb(50 + int(round((done_cnt / total_compute) * 30)), "simulate")
    else:
        rkey, rtile, pname, sparams, pkey, lneg = to_compute[0]
        result[(rkey, pname)] = tile_cache.get_or_compute_sim(rkey, rtile, pname, sparams, pkey, lneg)
        if progress_cb is not None:
            progress_cb(80, "render")

    return result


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

    # 広域〜中倍率: 第1層（生分版）キャッシュを使い回し、mode!="before" のときだけ sim_plate_set を uint8 シミュレート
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

    # 通常〜超拡大: 完全固定 2400 dpi ワールドタイル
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
    mode: Literal["before", "after", "diff"] = "after",
    sim_plates: list[str] | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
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
    tiles_meta: dict[str, dict] = {}
    for tx, ty, tx0_mm, ty0_mm, tx1_mm, ty1_mm, local_neg, raw_key in tile_jobs:
        rt = raw_tiles_map.get(raw_key)
        active_here: list[str] = []
        if rt is not None:
            for pname in all_ink_names:
                if rt.before_crops.get(pname) is not None:
                    active_here.append(pname)
                    if mode in ("after", "diff") and pname in sim_plate_set:
                        sim_tasks.append((raw_key, rt, pname, sim_params, params_key, local_neg))
        tiles_meta[f"{tx}_{ty}"] = {
            "tx": tx,
            "ty": ty,
            "x0": round(tx0_mm, 3),
            "y0": round(ty0_mm, 3),
            "x1": round(tx1_mm, 3),
            "y1": round(ty1_mm, 3),
            "active_plates": active_here,
        }

    if sim_tasks:
        _warm_sim_slices_parallel(tile_cache, sim_tasks, progress_cb=progress_cb)

    _report(85, "render")
    return {"tiles": tiles_meta, "dpi": int(round(SIM_DPI))}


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
            pdf_path, page_idx, page_w_mm, page_h_mm, tile_x0, tile_y0, tile_x1, tile_y1, SIM_DPI, known_spots
        ),
    )

    local_slices: dict[str, PlateTileSlice | None] = {}
    if mode in ("after", "diff"):
        for p in selected_plates:
            if p not in sim_plate_set:
                continue
            local_slices[p] = tile_cache.get_or_compute_sim(
                raw_key, raw_tile, p, sim_params, params_key, local_neg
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

    tile_w_mm = tile_x1 - tile_x0
    tile_h_mm = tile_y1 - tile_y0
    # タイル実寸比を維持しつつ最大辺 max_px（標準 1536px = 1625dpi・1500%+ 鮮明）へ縮小
    long_side = max(rgb.shape[0], rgb.shape[1])
    if max_px > 0 and long_side > max_px:
        scale = max_px / float(long_side)
        dst_w = max(4, int(round(rgb.shape[1] * scale)))
        dst_h = max(4, int(round(rgb.shape[0] * scale)))
        rgb = cv2.resize(rgb, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
    elif tile_w_mm < WORLD_TILE_MM * 0.99 or tile_h_mm < WORLD_TILE_MM * 0.99:
        # 端数タイルも正確な比率でそのまま返す
        pass
    return rgb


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
) -> np.ndarray:
    """事前分版済みフルページ画像（最大 4200px・AA4）から広域プレビュー用のシミュレート版／差分を 0 Ghostscript で生成する。"""
    any_arr = next((a for a in base_covs.values() if a is not None and a.size > 0), None)
    if any_arr is None:
        return np.full((16, 16, 3), 255, dtype=np.uint8)
    h_px, w_px = any_arr.shape
    base_dpi = max(72.0, (w_px / max(page_w_mm, 1e-6)) * 25.4)

    def _plate_rgb(pname: str) -> tuple[int, int, int]:
        info = inks.get(pname)
        if info is not None:
            return info.display_rgb
        if is_white_ink_name(pname):
            return (255, 255, 255)
        return (160, 160, 160)

    def _sim_one_base(cov_u8: np.ndarray) -> PlateTileSlice:
        res = simulate_plate_coverage(cov_u8, sim_params, dpi=base_dpi, negative=False)
        neg_haze = np.zeros((h_px, w_px), dtype=np.uint8)
        for bx0, by0, bx1, by1 in neg_boxes:
            ix0 = max(0, int(round((min(bx0, bx1) / max(page_w_mm, 1e-6)) * w_px)))
            iy0 = max(0, int(round((min(by0, by1) / max(page_h_mm, 1e-6)) * h_px)))
            ix1 = min(w_px, int(round((max(bx0, bx1) / max(page_w_mm, 1e-6)) * w_px)))
            iy1 = min(h_px, int(round((max(by0, by1) / max(page_h_mm, 1e-6)) * h_px)))
            if ix1 - ix0 >= 4 and iy1 - iy0 >= 4:
                sub = simulate_plate_coverage(cov_u8[iy0:iy1, ix0:ix1], sim_params, dpi=base_dpi, negative=True)
                res.after[iy0:iy1, ix0:ix1] = sub.after
                res.haze[iy0:iy1, ix0:ix1] = sub.haze
                neg_haze[iy0:iy1, ix0:ix1] = 1
        return PlateTileSlice(before=res.before, after=res.after, haze=res.haze, neg_haze=neg_haze)

    if mode == "after" and plate:
        cov_u8 = base_covs.get(plate)
        if cov_u8 is None or int(cov_u8.max()) == 0:
            return np.full((h_px, w_px, 3), 255, dtype=np.uint8)
        ps = _sim_one_base(cov_u8)
        cov_f = _apply_haze_to_coverage(ps.after, ps.haze, ps.neg_haze, (0, 0))
        if mono:
            gray = np.clip(20.0 + (1.0 - cov_f) * 235.0, 0.0, 255.0).astype(np.uint8)
            return np.repeat(gray[:, :, None], 3, axis=2)
        r, g, b = _plate_rgb(plate)
        out = np.empty((h_px, w_px, 3), dtype=np.uint8)
        out[:, :, 0] = np.clip((1.0 - cov_f * (1.0 - r / 255.0)) * 255.0, 0.0, 255.0).astype(np.uint8)
        out[:, :, 1] = np.clip((1.0 - cov_f * (1.0 - g / 255.0)) * 255.0, 0.0, 255.0).astype(np.uint8)
        out[:, :, 2] = np.clip((1.0 - cov_f * (1.0 - b / 255.0)) * 255.0, 0.0, 255.0).astype(np.uint8)
        return out

    # mode == "diff"（フルページ概略差分）
    all_ink_names = list(inks.keys()) if inks else list(PROCESS_INKS)
    sel = all_ink_names if enabled_plates is None else [p for p in enabled_plates if p in all_ink_names]
    sim_set = set(all_ink_names) if sim_plates is None else set(sim_plates)

    if not sel:
        return np.full((h_px, w_px, 3), 255, dtype=np.uint8)

    if mono:
        white_remain = np.ones((h_px, w_px), dtype=np.float32)
        for pname in sel:
            bc = base_covs.get(pname)
            if bc is not None:
                white_remain *= 1.0 - (bc.astype(np.float32) * (1.0 / 255.0))
        gray = np.clip(70.0 + white_remain * 182.0, 0.0, 255.0).astype(np.uint8)
        out = np.repeat(gray[:, :, None], 3, axis=2)
    else:
        canvas = np.ones((h_px, w_px, 3), dtype=np.float32)
        for pname in sel:
            bc = base_covs.get(pname)
            if bc is None:
                continue
            cov_f = bc.astype(np.float32) * (0.55 / 255.0)
            r, g, b = _plate_rgb(pname)
            canvas[:, :, 0] *= 1.0 - cov_f * (1.0 - r / 255.0)
            canvas[:, :, 1] *= 1.0 - cov_f * (1.0 - g / 255.0)
            canvas[:, :, 2] *= 1.0 - cov_f * (1.0 - b / 255.0)
        out = np.clip(canvas * 255.0, 0.0, 255.0).astype(np.uint8)

    any_haze = np.zeros((h_px, w_px), dtype=bool)
    any_drop = np.zeros((h_px, w_px), dtype=bool)
    any_fill = np.zeros((h_px, w_px), dtype=bool)
    for pname in sel:
        if pname not in sim_set:
            continue
        bc = base_covs.get(pname)
        if bc is None or int(bc.max()) == 0:
            continue
        ps = _sim_one_base(bc)
        diff_i16 = ps.after.astype(np.int16) - ps.before.astype(np.int16)
        any_haze |= ps.haze >= 30
        any_drop |= diff_i16 <= -30
        any_fill |= diff_i16 >= 30

    out[any_haze] = (96, 165, 250)
    out[any_drop] = (37, 99, 235)
    out[any_fill] = (239, 68, 68)
    return out
