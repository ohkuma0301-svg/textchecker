"""ズーム倍率に依存しない固定 2400 dpi・版別（CMYK + 特色 + RGB自動分解）ワールドグリッドタイルシミュレーター。

特徴:
- ページを固定ワールド座標グリッド（24mm × 24mm タイル）に分割し、常に 2400 dpi 固定で各版を独立に物理シミュレーション。
- RGB / Lab 色を含む PDF も自動的に CMYK 4版へ分解（特色版がない場合は PyMuPDF csCMYK で高速処理、
  特色版がある場合は Ghostscript tiffsep -dUseCropBox で CMYK＋特色の全版を正確に分離）。
- 1回のタイル計算で全版のシミュレーション結果をキャッシュするため、
  版の ON/OFF 切替・カラー⇔モノクロ切替・元データ⇔印刷シミュレーション⇔差分⇔比較スライダー切替が即座に反映される。
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
from typing import Literal
import urllib.parse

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
    """中倍率・広域表示で文字潰れを防ぐスーパーサンプリング DPI を決定する。

    - デスクトップ版は表示幅の最大 2倍相当（3600〜4200px, 最大 1200 dpi）＋ GS 4×4 アンチエイリアスで描画し、
      cv2.INTER_AREA で縮小することで 100%〜400% のどの倍率でも極小漢字を鮮明・正確に再現する。
    - クラウド無料枠は 512MB メモリ枠内に収めつつ最大 2400px / 600 dpi + AA4 を確保する。
    """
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
class MultiPlateTile:
    """1タイル分の全版シミュレーション結果（空版は None でメモリ節約）。"""

    height: int
    width: int
    plates: dict[str, PlateTileSlice | None]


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
            # 万一 Ghostscript が失敗した場合は PyMuPDF CMYK へ安全フォールバック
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
                # Ghostscript 10.x の UTF-8 / CP932(Shift-JIS) URL エンコード特色名を正しく復号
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
                # tiffsep は 白=255(0%), 黒=0(100%) なので反転して 0=紙白, 255=100% に揃える
                cov = (255 - np.asarray(im.convert("L"), dtype=np.uint8))
                if ref_shape is None:
                    ref_shape = cov.shape
                plates[ink_name] = cov

        if not plates:
            return _extract_rect_plates_pymupdf_cmyk(pdf_path, page_idx, px0, py0, px1, py1, dpi)

        # CMYK 4版は常にキーを揃える
        assert ref_shape is not None
        for pname in PROCESS_INKS:
            if pname not in plates:
                plates[pname] = np.zeros(ref_shape, dtype=np.uint8)
        return plates


def _simulate_rect_multiplate(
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
    known_spots: list[str],
) -> MultiPlateTile:
    """指定矩形 [rx0, ry0, rx1, ry1] の全版を固定 DPI で抽出・物理シミュレートする。"""
    pad_mm = min(1.5, max(0.30, max(sim_params.gain_v_mm, sim_params.gain_h_mm) * 2.5 + 0.18))
    px0 = max(0.0, rx0 - pad_mm)
    py0 = max(0.0, ry0 - pad_mm)
    px1 = min(page_w_mm, rx1 + pad_mm)
    py1 = min(page_h_mm, ry1 + pad_mm)

    gs_bin = find_ghostscript() if known_spots else None
    if gs_bin and known_spots:
        raw_plates = _extract_rect_plates_ghostscript(
            gs_bin, pdf_path, page_idx, px0, py0, px1, py1, dpi, known_spots
        )
    else:
        raw_plates = _extract_rect_plates_pymupdf_cmyk(pdf_path, page_idx, px0, py0, px1, py1, dpi)

    any_arr = next(iter(raw_plates.values()))
    h_px, w_px = any_arr.shape

    span_x = max(px1 - px0, 1e-6)
    span_y = max(py1 - py0, 1e-6)
    tx0 = max(0, min(w_px - 1, int(round(((rx0 - px0) / span_x) * w_px))))
    ty0 = max(0, min(h_px - 1, int(round(((ry0 - py0) / span_y) * h_px))))
    tx1 = max(tx0 + 1, min(w_px, int(round(((rx1 - px0) / span_x) * w_px))))
    ty1 = max(ty0 + 1, min(h_px, int(round(((ry1 - py0) / span_y) * h_px))))

    out_h = ty1 - ty0
    out_w = tx1 - tx0

    # 白抜き指定領域（タイル内のピクセル座標）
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

    sim_plates: dict[str, PlateTileSlice | None] = {}
    non_empty_items: list[tuple[str, np.ndarray]] = []
    for pname, cov_u8 in raw_plates.items():
        # 空版（全面 0%）は None にしてメモリ＆計算時間をゼロに
        if int(cov_u8.max()) == 0:
            sim_plates[pname] = None
        else:
            non_empty_items.append((pname, cov_u8))

    def _sim_one_plate(item: tuple[str, np.ndarray]) -> tuple[str, PlateTileSlice | None]:
        pname, cov_u8 = item
        res = simulate_plate_coverage(cov_u8, sim_params, dpi=dpi, negative=False)
        neg_haze = np.zeros((h_px, w_px), dtype=np.uint8)

        for ix0, iy0, ix1, iy1 in local_neg_rects:
            sub_res = simulate_plate_coverage(cov_u8[iy0:iy1, ix0:ix1], sim_params, dpi=dpi, negative=True)
            res.after[iy0:iy1, ix0:ix1] = sub_res.after
            res.haze[iy0:iy1, ix0:ix1] = sub_res.haze
            neg_haze[iy0:iy1, ix0:ix1] = 1

        b_crop = res.before[ty0:ty1, tx0:tx1]
        a_crop = res.after[ty0:ty1, tx0:tx1]
        if int(b_crop.max()) == 0 and int(a_crop.max()) == 0:
            return pname, None

        return pname, PlateTileSlice(
            before=b_crop.copy(),
            after=a_crop.copy(),
            haze=res.haze[ty0:ty1, tx0:tx1].copy(),
            neg_haze=neg_haze[ty0:ty1, tx0:tx1].copy(),
        )

    if len(non_empty_items) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(non_empty_items))) as pool:
            for pname, pslice in pool.map(_sim_one_plate, non_empty_items):
                sim_plates[pname] = pslice
    else:
        for item in non_empty_items:
            pname, pslice = _sim_one_plate(item)
            sim_plates[pname] = pslice

    return MultiPlateTile(height=out_h, width=out_w, plates=sim_plates)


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
        # 約 68% を周囲地色/紙白へ飛ばし、約 22% を薄掠れ、約 10% のみインキ粒を残す（潰れと一目瞭然に区別）
        drop_scale = np.ones((h, w), dtype=np.float32)
        drop_scale[(coarse_hash < 92) & (fine_hash < 165)] = 0.68
        drop_scale[(coarse_hash < 42) & (fine_hash < 110)] = 0.35
        cov_f = np.where(pos_mask, np.clip(cov_f - haze_f * drop_scale, 0.0, 1.0), cov_f)

    neg_mask = (haze_u8 >= 20) & (neg_haze_u8 > 0)
    if np.any(neg_mask):
        clog = neg_mask & (coarse_hash < 155)
        cov_f = np.where(clog, np.clip(cov_f + haze_f * 0.72, 0.0, 1.0), cov_f)

    return cov_f


def _composite_subtile_rgb(
    tile: MultiPlateTile,
    sy0: int,
    sy1: int,
    sx0: int,
    sx1: int,
    selected_plates: list[str],
    inks: dict[str, InkInfo],
    mode: Literal["before", "after", "diff"],
    mono: bool,
    world_origin_px: tuple[int, int],
) -> np.ndarray:
    """タイル内切り出し領域を選択版リスト・カラー/モノクロ設定で RGB 合成する。"""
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

    if mode in ("before", "after"):
        if mono:
            # モノクロ版表示: 選択版の合成網%を白(0%)〜黒(100%)で鮮明表示
            white_remain = np.ones((h, w), dtype=np.float32)
            for pname in effective_plates:
                ps = tile.plates.get(pname)
                if ps is None:
                    continue
                if mode == "before":
                    cov_f = ps.before[sy0:sy1, sx0:sx1].astype(np.float32) * (1.0 / 255.0)
                else:
                    cov_f = _apply_haze_to_coverage(
                        ps.after[sy0:sy1, sx0:sx1],
                        ps.haze[sy0:sy1, sx0:sx1],
                        ps.neg_haze[sy0:sy1, sx0:sx1],
                        world_origin_px,
                    )
                white_remain *= 1.0 - cov_f
            gray = np.clip(20.0 + white_remain * 235.0, 0.0, 255.0).astype(np.uint8)
            return np.repeat(gray[:, :, None], 3, axis=2)

        # カラー版表示: 各版のインキ色で減法混色合成（背景と文字が色ごとに分離し同化しない）
        canvas = np.ones((h, w, 3), dtype=np.float32)
        for pname in effective_plates:
            ps = tile.plates.get(pname)
            if ps is None:
                continue
            if mode == "before":
                cov_f = ps.before[sy0:sy1, sx0:sx1].astype(np.float32) * (1.0 / 255.0)
            else:
                cov_f = _apply_haze_to_coverage(
                    ps.after[sy0:sy1, sx0:sx1],
                    ps.haze[sy0:sy1, sx0:sx1],
                    ps.neg_haze[sy0:sy1, sx0:sx1],
                    world_origin_px,
                )
            r, g, b = _plate_rgb(pname)
            canvas[:, :, 0] *= 1.0 - cov_f * (1.0 - r / 255.0)
            canvas[:, :, 1] *= 1.0 - cov_f * (1.0 - g / 255.0)
            canvas[:, :, 2] *= 1.0 - cov_f * (1.0 - b / 255.0)
        return np.clip(canvas * 255.0, 0.0, 255.0).astype(np.uint8)

    # mode == "diff": 選択版ごとの欠落(青)・カスレ危険域(水色)・潰れ/太り(赤)を合成表示
    if mono:
        white_remain = np.ones((h, w), dtype=np.float32)
        for pname in effective_plates:
            ps = tile.plates.get(pname)
            if ps is None:
                continue
            white_remain *= 1.0 - (ps.before[sy0:sy1, sx0:sx1].astype(np.float32) * (1.0 / 255.0))
        # 背景コンテキストが邪魔しないよう、元画像をやや淡く表示
        gray = np.clip(70.0 + white_remain * 182.0, 0.0, 255.0).astype(np.uint8)
        out = np.repeat(gray[:, :, None], 3, axis=2)
    else:
        canvas = np.ones((h, w, 3), dtype=np.float32)
        for pname in effective_plates:
            ps = tile.plates.get(pname)
            if ps is None:
                continue
            cov_f = ps.before[sy0:sy1, sx0:sx1].astype(np.float32) * (0.55 / 255.0)
            r, g, b = _plate_rgb(pname)
            canvas[:, :, 0] *= 1.0 - cov_f * (1.0 - r / 255.0)
            canvas[:, :, 1] *= 1.0 - cov_f * (1.0 - g / 255.0)
            canvas[:, :, 2] *= 1.0 - cov_f * (1.0 - b / 255.0)
        out = np.clip(canvas * 255.0, 0.0, 255.0).astype(np.uint8)

    any_haze = np.zeros((h, w), dtype=bool)
    any_drop = np.zeros((h, w), dtype=bool)
    any_fill = np.zeros((h, w), dtype=bool)

    for pname in effective_plates:
        ps = tile.plates.get(pname)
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


class SimTileCache:
    """ジョブ単位の 2400 dpi 固定ワールドマルチ版タイル LRU キャッシュ。"""

    def __init__(self, max_tiles: int | None = None) -> None:
        if max_tiles is None:
            # マルチ版キャッシュはデスクトップ 32 タイル、クラウド無料枠 8 タイル
            max_tiles = 32 if os.environ.get("TC_DESKTOP_MODE") == "1" else 8
        self._max_tiles = max(4, max_tiles)
        self._cache: OrderedDict[tuple, MultiPlateTile] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple) -> MultiPlateTile | None:
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
            return cached

    def put(self, key: tuple, val: MultiPlateTile) -> None:
        with self._lock:
            self._cache[key] = val
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_tiles:
                self._cache.popitem(last=False)

    def get_or_compute(self, key: tuple, compute_fn) -> MultiPlateTile:
        cached = self.get(key)
        if cached is not None:
            return cached
        val = compute_fn()
        self.put(key, val)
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
    mode: Literal["before", "after", "diff"],
    sim_params: SimParams,
    neg_boxes: list[tuple[float, float, float, float]],
    max_px: int,
    tile_cache: SimTileCache,
    inks: dict[str, InkInfo],
    enabled_plates: list[str] | None = None,
    mono: bool = False,
) -> tuple[np.ndarray, float, bool]:
    """ズーム倍率に依存しない固定 2400 dpi 版別タイル合成で RGB 画像を生成する。"""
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
    known_spots = [name for name, info in inks.items() if info.kind == "spot"]
    use_gs = bool(known_spots and find_ghostscript())
    exact_tile_limit = _exact_tile_limit(use_gs)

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

    # 広域〜中倍率: 1回の AA4＋スーパーサンプリング分版＋シミュレートで全版をキャッシュし、文字潰れなし＆瞬時切替
    if num_tiles > exact_tile_limit:
        overview_dpi = _calc_overview_dpi(view_w_mm, view_h_mm, max_px, use_gs)
        ov_key = (
            "overview",
            page_idx,
            round(cx0, 1),
            round(cy0, 1),
            round(cx1, 1),
            round(cy1, 1),
            int(round(overview_dpi)),
            params_key,
            norm_neg,
        )
        ov_tile = tile_cache.get_or_compute(
            ov_key,
            lambda: _simulate_rect_multiplate(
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
                known_spots=known_spots,
            ),
        )
        px_per_mm = overview_dpi / 25.4
        rgb = _composite_subtile_rgb(
            ov_tile,
            0,
            ov_tile.height,
            0,
            ov_tile.width,
            selected_plates,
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
            cache_key = ("tile", page_idx, tx, ty, params_key, local_neg)
            tile_jobs.append((tx, ty, tile_x0, tile_y0, tile_x1, tile_y1, local_neg, cache_key))

    missing = [j for j in tile_jobs if tile_cache.get(j[7]) is None]
    if missing and use_gs and len(missing) > 1:
        # 特色 PDF: 未キャッシュタイル群の外接矩形を「1回の Ghostscript 起動」だけで一括分版して各タイルへ切り出す
        ux0 = min(j[2] for j in missing)
        uy0 = min(j[3] for j in missing)
        ux1 = max(j[4] for j in missing)
        uy1 = max(j[5] for j in missing)
        pad_mm = min(1.5, max(0.30, max(sim_params.gain_v_mm, sim_params.gain_h_mm) * 2.5 + 0.18))
        px0 = max(0.0, ux0 - pad_mm)
        py0 = max(0.0, uy0 - pad_mm)
        px1 = min(page_w_mm, ux1 + pad_mm)
        py1 = min(page_h_mm, uy1 + pad_mm)
        gs_bin = find_ghostscript()
        if gs_bin:
            batch_raw = _extract_rect_plates_ghostscript(
                gs_bin, pdf_path, page_idx, px0, py0, px1, py1, SIM_DPI, known_spots
            )
            any_arr = next(iter(batch_raw.values()))
            bh_px, bw_px = any_arr.shape
            b_span_x = max(px1 - px0, 1e-6)
            b_span_y = max(py1 - py0, 1e-6)

            for _, _, tx0_mm, ty0_mm, tx1_mm, ty1_mm, lneg, ckey in missing:
                # 各タイル + パディング分を切り出して独立に物理シミュレート
                tpx0 = max(px0, tx0_mm - pad_mm)
                tpy0 = max(py0, ty0_mm - pad_mm)
                tpx1 = min(px1, tx1_mm + pad_mm)
                tpy1 = min(py1, ty1_mm + pad_mm)
                bx0 = max(0, min(bw_px - 1, int(round(((tpx0 - px0) / b_span_x) * bw_px))))
                by0 = max(0, min(bh_px - 1, int(round(((tpy0 - py0) / b_span_y) * bh_px))))
                bx1 = max(bx0 + 1, min(bw_px, int(round(((tpx1 - px0) / b_span_x) * bw_px))))
                by1 = max(by0 + 1, min(bh_px, int(round(((tpy1 - py0) / b_span_y) * bh_px))))

                sub_w = bx1 - bx0
                sub_h = by1 - by0
                s_span_x = max(tpx1 - tpx0, 1e-6)
                s_span_y = max(tpy1 - tpy0, 1e-6)
                cx_s0 = max(0, min(sub_w - 1, int(round(((tx0_mm - tpx0) / s_span_x) * sub_w))))
                cy_s0 = max(0, min(sub_h - 1, int(round(((ty0_mm - tpy0) / s_span_y) * sub_h))))
                cx_s1 = max(cx_s0 + 1, min(sub_w, int(round(((tx1_mm - tpx0) / s_span_x) * sub_w))))
                cy_s1 = max(cy_s0 + 1, min(sub_h, int(round(((ty1_mm - tpy0) / s_span_y) * sub_h))))

                local_neg_rects: list[tuple[int, int, int, int]] = []
                for nbx0, nby0, nbx1, nby1 in lneg:
                    if nbx1 <= tpx0 or nbx0 >= tpx1 or nby1 <= tpy0 or nby0 >= tpy1:
                        continue
                    ix0 = max(0, int(round(((nbx0 - tpx0) / s_span_x) * sub_w)))
                    iy0 = max(0, int(round(((nby0 - tpy0) / s_span_y) * sub_h)))
                    ix1 = min(sub_w, int(round(((nbx1 - tpx0) / s_span_x) * sub_w)))
                    iy1 = min(sub_h, int(round(((nby1 - tpy0) / s_span_y) * sub_h)))
                    if ix1 - ix0 >= 4 and iy1 - iy0 >= 4:
                        local_neg_rects.append((ix0, iy0, ix1, iy1))

                sim_plates: dict[str, PlateTileSlice | None] = {}
                for pname, full_cov in batch_raw.items():
                    sub_cov = full_cov[by0:by1, bx0:bx1]
                    if int(sub_cov.max()) == 0:
                        sim_plates[pname] = None
                        continue
                    res = simulate_plate_coverage(sub_cov, sim_params, dpi=SIM_DPI, negative=False)
                    neg_haze = np.zeros((sub_h, sub_w), dtype=np.uint8)
                    for ix0, iy0, ix1, iy1 in local_neg_rects:
                        sub_res = simulate_plate_coverage(sub_cov[iy0:iy1, ix0:ix1], sim_params, dpi=SIM_DPI, negative=True)
                        res.after[iy0:iy1, ix0:ix1] = sub_res.after
                        res.haze[iy0:iy1, ix0:ix1] = sub_res.haze
                        neg_haze[iy0:iy1, ix0:ix1] = 1
                    b_crop = res.before[cy_s0:cy_s1, cx_s0:cx_s1]
                    a_crop = res.after[cy_s0:cy_s1, cx_s0:cx_s1]
                    if int(b_crop.max()) == 0 and int(a_crop.max()) == 0:
                        sim_plates[pname] = None
                        continue
                    sim_plates[pname] = PlateTileSlice(
                        before=b_crop.copy(),
                        after=a_crop.copy(),
                        haze=res.haze[cy_s0:cy_s1, cx_s0:cx_s1].copy(),
                        neg_haze=neg_haze[cy_s0:cy_s1, cx_s0:cx_s1].copy(),
                    )
                tile_cache.put(ckey, MultiPlateTile(height=cy_s1 - cy_s0, width=cx_s1 - cx_s0, plates=sim_plates))
    elif len(missing) > 1:
        def _run_one(j):
            _, _, x0, y0, x1, y1, lneg, ckey = j
            t = _simulate_rect_multiplate(
                pdf_path, page_idx, page_w_mm, page_h_mm, x0, y0, x1, y1, sim_params, lneg, SIM_DPI, known_spots
            )
            tile_cache.put(ckey, t)
        with ThreadPoolExecutor(max_workers=min(4, len(missing))) as pool:
            list(pool.map(_run_one, missing))

    out_canvas = np.full((out_h, out_w, 3), 255, dtype=np.uint8)
    px_per_mm = SIM_DPI / 25.4

    for tx, ty, tile_x0, tile_y0, tile_x1, tile_y1, local_neg, cache_key in tile_jobs:
        mp_tile = tile_cache.get_or_compute(
            cache_key,
            lambda _x0=tile_x0, _y0=tile_y0, _x1=tile_x1, _y1=tile_y1, _neg=local_neg: _simulate_rect_multiplate(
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
                known_spots=known_spots,
            ),
        )

        ix0 = max(cx0, tile_x0)
        iy0 = max(cy0, tile_y0)
        ix1 = min(cx1, tile_x1)
        iy1 = min(cy1, tile_y1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue

        th, tw = mp_tile.height, mp_tile.width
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
        sub_rgb = _composite_subtile_rgb(
            mp_tile,
            sy0,
            sy1,
            sx0,
            sx1,
            selected_plates,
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
) -> dict:
    """指定表示領域のマルチ版タイルを1回だけ計算・キャッシュし、インクが存在する版名一覧を返す。"""
    view_w_mm = max(cx1 - cx0, 0.2)
    view_h_mm = max(cy1 - cy0, 0.2)
    all_ink_names = list(inks.keys()) if inks else list(PROCESS_INKS)
    known_spots = [name for name, info in inks.items() if info.kind == "spot"]
    use_gs = bool(known_spots and find_ghostscript())
    exact_tile_limit = _exact_tile_limit(use_gs)

    # 1回 render_viewport_sim をダミー空選択ではなく最小コストで実行すると全版キャッシュが埋まる
    # まずキャッシュを確実に埋めるため、空でない全版チェック付きで計算
    _, used_dpi, is_overview = render_viewport_sim(
        pdf_path=pdf_path,
        page_idx=page_idx,
        page_w_mm=page_w_mm,
        page_h_mm=page_h_mm,
        cx0=cx0,
        cy0=cy0,
        cx1=cx1,
        cy1=cy1,
        mode="before",
        sim_params=sim_params,
        neg_boxes=neg_boxes,
        max_px=max_px,
        tile_cache=tile_cache,
        inks=inks,
        enabled_plates=[],  # タイル計算＆キャッシュのみ実行し、合成コストは最小化
        mono=False,
    )

    # キャッシュ済みタイルからこの表示領域に実際に存在する非空版を抽出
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

    active: set[str] = set()
    if is_overview:
        overview_dpi = _calc_overview_dpi(view_w_mm, view_h_mm, max_px, use_gs)
        ov_key = (
            "overview",
            page_idx,
            round(cx0, 1),
            round(cy0, 1),
            round(cx1, 1),
            round(cy1, 1),
            int(round(overview_dpi)),
            params_key,
            norm_neg,
        )
        ov_tile = tile_cache.get(ov_key)
        if ov_tile is not None:
            for pname, ps in ov_tile.plates.items():
                if ps is not None:
                    active.add(pname)
    else:
        tx_start = max(0, int(math.floor(cx0 / WORLD_TILE_MM)))
        ty_start = max(0, int(math.floor(cy0 / WORLD_TILE_MM)))
        tx_end = int(math.floor(max(cx1 - 1e-6, cx0) / WORLD_TILE_MM))
        ty_end = int(math.floor(max(cy1 - 1e-6, cy0) / WORLD_TILE_MM))
        for ty in range(ty_start, ty_end + 1):
            tile_y0 = ty * WORLD_TILE_MM
            tile_y1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)
            for tx in range(tx_start, tx_end + 1):
                tile_x0 = tx * WORLD_TILE_MM
                tile_x1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
                local_neg = tuple(
                    b
                    for b in norm_neg
                    if b[2] > tile_x0 - 2.0 and b[0] < tile_x1 + 2.0 and b[3] > tile_y0 - 2.0 and b[1] < tile_y1 + 2.0
                )
                ckey = ("tile", page_idx, tx, ty, params_key, local_neg)
                t = tile_cache.get(ckey)
                if t is not None:
                    for pname, ps in t.plates.items():
                        if ps is not None:
                            active.add(pname)

    ordered_active = [n for n in all_ink_names if n in active]
    return {
        "active_plates": ordered_active,
        "dpi": int(round(used_dpi)),
        "overview": is_overview,
    }
