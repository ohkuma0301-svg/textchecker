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
from ..render import (
    decode_gs_plate_name,
    encode_fast_png,
    encode_single_plate_png,
    encode_uniform_plate_png,
    encode_white_plate_png,
    find_ghostscript,
    is_mupdf_spot_available,
    is_white_ink_name,
    make_plate_lut,
    render_rect_plates_mupdf,
)
from .engine import SIM_DPI, compute_plate_haze, cv2_single_thread_pool_guard, simulate_plate_coverage
from .presets import SimParams

WORLD_TILE_MM: float = 24.0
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


@dataclass
class PlateTileSlice:
    """1タイル・1版分のシミュレーション結果（すべて uint8 2D 配列）。`haze` はプレビュー時に遅延計算可。"""

    before: np.ndarray           # 0..255 元の網%
    after: np.ndarray            # 0..255 シミュレート後の網%
    haze: np.ndarray | None      # 0..255 カスレ強度（None = 未計算）
    neg_haze: np.ndarray         # 0/1 白抜きカスレフラグ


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


def _plate_display_rgb(inks: dict[str, InkInfo], pname: str) -> tuple[int, int, int]:
    info = inks.get(pname)
    if info is not None:
        return info.display_rgb
    if is_white_ink_name(pname):
        return (255, 255, 255)
    return (160, 160, 160)


def _compute_tile_hint_from_base_covs(
    base_plate_covs: dict[str, np.ndarray],
    page_w_mm: float,
    page_h_mm: float,
    px0: float,
    py0: float,
    px1: float,
    py1: float,
    safety_mm: float = 1.0,
) -> tuple[set[str], tuple[float, float, float, float] | None]:
    """事前分版済み `base_plate_covs` から、タイル内の非空版ヒントとタイトインキ矩形を返す。"""
    active_plates: set[str] = set()
    union_x0: int | None = None
    union_y0: int | None = None
    union_x1: int = 0
    union_y1: int = 0
    ref_h = 0
    ref_w = 0

    for pname, cov in base_plate_covs.items():
        if cov is None or cov.size == 0:
            continue
        bh, bw = cov.shape
        ref_h, ref_w = bh, bw
        sx = bw / max(page_w_mm, 1e-6)
        sy = bh / max(page_h_mm, 1e-6)
        ix0 = max(0, min(bw - 1, int(math.floor((px0 - safety_mm) * sx))))
        iy0 = max(0, min(bh - 1, int(math.floor((py0 - safety_mm) * sy))))
        ix1 = max(ix0 + 1, min(bw, int(math.ceil((px1 + safety_mm) * sx))))
        iy1 = max(iy0 + 1, min(bh, int(math.ceil((py1 + safety_mm) * sy))))
        sub = cov[iy0:iy1, ix0:ix1]
        if cv2.minMaxLoc(sub)[1] == 0:
            continue
        active_plates.add(pname)
        row_idx = np.flatnonzero(np.any(sub, axis=1))
        if row_idx.size == 0:
            continue
        col_idx = np.flatnonzero(np.any(sub[row_idx[0] : row_idx[-1] + 1, :], axis=0))
        if col_idx.size == 0:
            continue
        gy0 = iy0 + int(row_idx[0])
        gy1 = iy0 + int(row_idx[-1]) + 1
        gx0 = ix0 + int(col_idx[0])
        gx1 = ix0 + int(col_idx[-1]) + 1
        if union_x0 is None:
            union_x0, union_y0, union_x1, union_y1 = gx0, gy0, gx1, gy1
        else:
            union_x0 = min(union_x0, gx0)
            union_y0 = min(union_y0, gy0)  # type: ignore[type-var]
            union_x1 = max(union_x1, gx1)
            union_y1 = max(union_y1, gy1)

    if not active_plates or union_x0 is None or union_y0 is None or ref_w == 0 or ref_h == 0:
        return active_plates, None

    mm_x0 = max(px0, (union_x0 / ref_w) * page_w_mm - safety_mm)
    mm_y0 = max(py0, (union_y0 / ref_h) * page_h_mm - safety_mm)
    mm_x1 = min(px1, (union_x1 / ref_w) * page_w_mm + safety_mm)
    mm_y1 = min(py1, (union_y1 / ref_h) * page_h_mm + safety_mm)
    if mm_x1 <= mm_x0 or mm_y1 <= mm_y0:
        return active_plates, None
    return active_plates, (mm_x0, mm_y0, mm_x1, mm_y1)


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
    base_plate_covs: dict[str, np.ndarray] | None = None,
) -> RawMultiPlateTile:
    """指定矩形 [rx0, ry0, rx1, ry1] の生分版（CMYK＋特色）を固定余白付きで抽出する。"""
    px0 = max(0.0, rx0 - RAW_TILE_PAD_MM)
    py0 = max(0.0, ry0 - RAW_TILE_PAD_MM)
    px1 = min(page_w_mm, rx1 + RAW_TILE_PAD_MM)
    py1 = min(page_h_mm, ry1 + RAW_TILE_PAD_MM)

    active_hint: set[str] | None = None
    tight_mm: tuple[float, float, float, float] | None = None
    if base_plate_covs:
        active_hint, tight_mm = _compute_tile_hint_from_base_covs(
            base_plate_covs, page_w_mm, page_h_mm, px0, py0, px1, py1, safety_mm=1.0
        )
        if not active_hint:
            # 完全に白紙のタイルは MuPDF/Ghostscript を一切起動せず 0ms で返す
            scale = float(dpi) / 25.4
            tw = max(1, int(round((rx1 - rx0) * scale)))
            th = max(1, int(round((ry1 - ry0) * scale)))
            return RawMultiPlateTile(
                height=th,
                width=tw,
                dpi=dpi,
                pad_box=(px0, py0, px1, py1),
                crop_box=(0, 0, tw, th),
                padded_plates={},
                before_crops={},
            )

    raw_plates: dict[str, np.ndarray] | None = None
    if is_mupdf_spot_available():
        try:
            tile_area = max((px1 - px0) * (py1 - py0), 1e-6)
            use_tight = (
                tight_mm is not None
                and ((tight_mm[2] - tight_mm[0]) * (tight_mm[3] - tight_mm[1])) < 0.72 * tile_area
            )
            if use_tight and tight_mm is not None:
                sub_plates, (sw, sh) = render_rect_plates_mupdf(
                    pdf_path, page_idx, dpi, clip_mm=tight_mm, active_plates_hint=active_hint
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
                raw_plates = {}
                for pname, sarr in sub_plates.items():
                    if cv2.minMaxLoc(sarr)[1] == 0:
                        continue
                    canvas = np.zeros((pad_h, pad_w), dtype=np.uint8)
                    if cw > 0 and ch > 0:
                        canvas[oy : oy + ch, ox : ox + cw] = sarr[:ch, :cw]
                    raw_plates[pname] = canvas
                if not raw_plates:
                    # 非空版ゼロだった場合は 1 枚だけ空配列を入れて形状を保持
                    raw_plates["Black"] = np.zeros((pad_h, pad_w), dtype=np.uint8)
            else:
                raw_plates, (pw, ph) = render_rect_plates_mupdf(
                    pdf_path, page_idx, dpi, clip_mm=(px0, py0, px1, py1), active_plates_hint=active_hint
                )
                if not raw_plates:
                    raw_plates["Black"] = np.zeros((ph, pw), dtype=np.uint8)
        except Exception:  # noqa: BLE001
            raw_plates = None

    if raw_plates is None:
        gs_bin = find_ghostscript() if known_spots else None
        if gs_bin and known_spots:
            raw_plates = _extract_rect_plates_ghostscript(
                gs_bin, pdf_path, page_idx, px0, py0, px1, py1, dpi, known_spots
            )
        else:
            raw_plates = _extract_rect_plates_pymupdf_cmyk(pdf_path, page_idx, px0, py0, px1, py1, dpi)

    return _build_raw_tile_from_padded(raw_plates, px0, py0, px1, py1, rx0, ry0, rx1, ry1, dpi, copy_slices=False)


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
    neg_haze = np.zeros((h_px, w_px), dtype=np.uint8)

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
        neg_haze[iy0:iy1, ix0:ix1] = 1

    b_crop = res.before[ty0:ty1, tx0:tx1]
    a_crop = res.after[ty0:ty1, tx0:tx1]
    if cv2.minMaxLoc(b_crop)[1] == 0 and cv2.minMaxLoc(a_crop)[1] == 0:
        return None

    return PlateTileSlice(
        before=b_crop.copy(),
        after=a_crop.copy(),
        haze=res.haze[ty0:ty1, tx0:tx1].copy() if compute_haze else None,
        neg_haze=neg_haze[ty0:ty1, tx0:tx1].copy(),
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
    bx = wx // 3
    by = wy // 3
    coarse_hash = ((bx * 73856093) ^ (by * 19349663)) & 0xFF
    fine_hash = ((wx * 83492791) ^ (wy * 49979687)) & 0xFF

    hz_vals = haze_u8[ys, xs].astype(np.float32)
    aft_vals = after_u8[ys, xs].astype(np.float32)
    is_neg = neg_haze_u8[ys, xs] > 0

    pos_idx = ~is_neg
    if np.any(pos_idx):
        ch = coarse_hash[pos_idx]
        fh = fine_hash[pos_idx]
        drop_scale = np.ones(ch.shape, dtype=np.float32)
        drop_scale[(ch < 92) & (fh < 165)] = 0.68
        drop_scale[(ch < 42) & (fh < 110)] = 0.35
        new_pos = np.clip(aft_vals[pos_idx] - hz_vals[pos_idx] * drop_scale, 0.0, 255.0).astype(np.uint8)
        out[ys[pos_idx], xs[pos_idx]] = new_pos

    if np.any(is_neg):
        clog = is_neg & (coarse_hash < 155)
        if np.any(clog):
            new_neg = np.clip(aft_vals[clog] + hz_vals[clog] * 0.72, 0.0, 255.0).astype(np.uint8)
            out[ys[clog], xs[clog]] = new_neg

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
            max_tiles = 80 if desktop else 20
        self._max_raw = max(8, max_tiles)
        self._max_sim = max(32, self._max_raw * 6)
        self._raw_cache: OrderedDict[tuple, RawMultiPlateTile] = OrderedDict()
        self._sim_cache: OrderedDict[tuple, PlateTileSlice | None] = OrderedDict()
        self._active_tiles_cache: dict[tuple, list[tuple[int, int]]] = {}
        self._glyph_boxes_cache: OrderedDict[tuple, list[tuple[int, int, int, int]]] = OrderedDict()
        self._lock = threading.Lock()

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
            val = _compute_single_plate_sim_slice(raw_tile, pname, sim_params, local_neg)
        else:
            val = _compute_single_plate_sim_slice_impl(raw_tile, pname, sim_params, local_neg, compute_haze=False)
        self.put_sim(sim_key, val)
        return val


def _downsample_mask_preserve_any(mask_u8: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    """2値差分マスク（0 or 255）を縮小時に 1px の欠落・潰れも落とさず bool マスクで返す。"""
    if mask_u8.shape[1] == dst_w and mask_u8.shape[0] == dst_h:
        return mask_u8 > 0
    return cv2.resize(mask_u8, (dst_w, dst_h), interpolation=cv2.INTER_AREA) > 0


def _make_diff_bg_luts(rgb: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """diff 背景（0.55x 濃度）用 `cv2.LUT` uint8 1ch テーブル 3 枚 (R, G, B) を生成する。"""
    t = np.arange(256, dtype=np.float32) * (0.55 / 255.0)
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    lr = np.clip((1.0 - t * (1.0 - r / 255.0)) * 255.0, 0.0, 255.0).astype(np.uint8)
    lg = np.clip((1.0 - t * (1.0 - g / 255.0)) * 255.0, 0.0, 255.0).astype(np.uint8)
    lb = np.clip((1.0 - t * (1.0 - b / 255.0)) * 255.0, 0.0, 255.0).astype(np.uint8)
    return lr, lg, lb


def _composite_diff_bg_rgb(
    cov_getter,
    effective_plates: list[str],
    inks: dict[str, InkInfo],
    h: int,
    w: int,
    mono: bool,
) -> np.ndarray:
    """diff モードの淡色背景画像を OpenCV SIMD uint8 演算で高速合成する（白版・空版・均一版を最適化）。"""
    # cov_getter(pname) は ndarray (h, w) またはスカラー int (均一濃度 0..255) または None を返す
    active: list[tuple[str, np.ndarray | int, tuple[int, int, int]]] = []
    for pname in effective_plates:
        bc = cov_getter(pname)
        if bc is None:
            continue
        rgb = _plate_display_rgb(inks, pname)
        if not mono and rgb == (255, 255, 255):
            # カラー合成で純白版は乗算 1.0 の恒等変換 -> 完全スキップ
            continue
        if isinstance(bc, int) and bc == 0:
            continue
        active.append((pname, bc, rgb))

    if not active:
        return np.full((h, w, 3), 255, dtype=np.uint8)

    if mono:
        rem_scalar = 1.0
        arrays_m: list[np.ndarray] = []
        for _, bc, _ in active:
            if isinstance(bc, int):
                rem_scalar *= 1.0 - (bc / 255.0)
            else:
                arrays_m.append(bc)
        if not arrays_m:
            g_val = int(np.clip(70.0 + rem_scalar * 182.0, 0.0, 255.0))
            return np.full((h, w, 3), g_val, dtype=np.uint8)
        rem = np.full((h, w), int(round(rem_scalar * 255.0)), dtype=np.uint8)
        for arr in arrays_m:
            inv = cv2.bitwise_not(arr)
            cv2.multiply(rem, inv, dst=rem, scale=1.0 / 255.0)
        lut_m = np.clip(70.0 + (np.arange(256, dtype=np.float32) / 255.0) * 182.0, 0.0, 255.0).astype(np.uint8)
        gray = cv2.LUT(rem, lut_m)
        return cv2.merge((gray, gray, gray))

    # 均一スカラー版をベース初期値として先に畳み込み、配列版だけ SIMD 乗算
    base_r = base_g = base_b = 1.0
    array_plates: list[tuple[np.ndarray, tuple[int, int, int]]] = []
    for _, bc, rgb in active:
        if isinstance(bc, int):
            f = (bc / 255.0) * 0.55
            base_r *= 1.0 - f * (1.0 - rgb[0] / 255.0)
            base_g *= 1.0 - f * (1.0 - rgb[1] / 255.0)
            base_b *= 1.0 - f * (1.0 - rgb[2] / 255.0)
        else:
            array_plates.append((bc, rgb))

    br_u8 = int(np.clip(base_r * 255.0, 0.0, 255.0))
    bg_u8 = int(np.clip(base_g * 255.0, 0.0, 255.0))
    bb_u8 = int(np.clip(base_b * 255.0, 0.0, 255.0))
    if not array_plates:
        return np.full((h, w, 3), (br_u8, bg_u8, bb_u8), dtype=np.uint8)

    # 非白・非均一版が 1 枚だけかつスカラー背景が白なら cv2.LUT 1 パスで完了
    if len(array_plates) == 1 and br_u8 == 255 and bg_u8 == 255 and bb_u8 == 255:
        arr, rgb = array_plates[0]
        lr, lg, lb = _make_diff_bg_luts(rgb)
        return cv2.merge((cv2.LUT(arr, lr), cv2.LUT(arr, lg), cv2.LUT(arr, lb)))

    ch_r = np.full((h, w), br_u8, dtype=np.uint8)
    ch_g = np.full((h, w), bg_u8, dtype=np.uint8)
    ch_b = np.full((h, w), bb_u8, dtype=np.uint8)
    for arr, rgb in array_plates:
        lr, lg, lb = _make_diff_bg_luts(rgb)
        if rgb[0] < 255:
            cv2.multiply(ch_r, cv2.LUT(arr, lr), dst=ch_r, scale=1.0 / 255.0)
        if rgb[1] < 255:
            cv2.multiply(ch_g, cv2.LUT(arr, lg), dst=ch_g, scale=1.0 / 255.0)
        if rgb[2] < 255:
            cv2.multiply(ch_b, cv2.LUT(arr, lb), dst=ch_b, scale=1.0 / 255.0)
    return cv2.merge((ch_r, ch_g, ch_b))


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

    def _get_cov_u8(pname: str) -> np.ndarray | None:
        if mode == "after" and pname in sim_plate_set:
            ps = sim_slices.get(pname)
            if ps is None or ps.haze is None:
                return None if ps is None else ps.after[sy0:sy1, sx0:sx1]
            return _apply_haze_to_coverage_u8(
                ps.after[sy0:sy1, sx0:sx1],
                ps.haze[sy0:sy1, sx0:sx1],
                ps.neg_haze[sy0:sy1, sx0:sx1],
                world_origin_px,
            )
        bc = raw_tile.before_crops.get(pname)
        if bc is None:
            return None
        return bc[sy0:sy1, sx0:sx1]

    if mode in ("before", "after"):
        # 単版時は uint8 LUT 直参照（float32 ゼロ）
        if len(effective_plates) == 1:
            pname = effective_plates[0]
            cov_u8 = _get_cov_u8(pname)
            if cov_u8 is None:
                return np.full((h, w, 3), 255, dtype=np.uint8)
            return make_plate_lut(_plate_display_rgb(inks, pname), mono=mono)[cov_u8]

        if mono:
            white_remain = np.ones((h, w), dtype=np.float32)
            for pname in effective_plates:
                cov_u8 = _get_cov_u8(pname)
                if cov_u8 is None:
                    continue
                white_remain *= 1.0 - (cov_u8.astype(np.float32) * (1.0 / 255.0))
            gray = np.clip(20.0 + white_remain * 235.0, 0.0, 255.0).astype(np.uint8)
            return np.repeat(gray[:, :, None], 3, axis=2)

        canvas = np.ones((h, w, 3), dtype=np.float32)
        for pname in effective_plates:
            cov_u8 = _get_cov_u8(pname)
            if cov_u8 is None:
                continue
            cov_f = cov_u8.astype(np.float32) * (1.0 / 255.0)
            r, g, b = _plate_display_rgb(inks, pname)
            canvas[:, :, 0] *= 1.0 - cov_f * (1.0 - r / 255.0)
            canvas[:, :, 1] *= 1.0 - cov_f * (1.0 - g / 255.0)
            canvas[:, :, 2] *= 1.0 - cov_f * (1.0 - b / 255.0)
        return np.clip(canvas * 255.0, 0.0, 255.0).astype(np.uint8)

    # mode == "diff": 背景コンテキストは選択版全体を表示し、欠落(青)・カスレ(水色)・潰れ(赤)は sim_plate_set のみ抽出
    out = _composite_diff_bg_rgb(
        lambda pn: None if raw_tile.before_crops.get(pn) is None else raw_tile.before_crops[pn][sy0:sy1, sx0:sx1],  # type: ignore[index]
        effective_plates,
        inks,
        h,
        w,
        mono,
    )

    any_haze = np.zeros((h, w), dtype=bool)
    any_drop = np.zeros((h, w), dtype=bool)
    any_fill = np.zeros((h, w), dtype=bool)

    for pname in effective_plates:
        if pname not in sim_plate_set:
            continue
        ps = sim_slices.get(pname)
        if ps is None:
            continue
        b_s = ps.before[sy0:sy1, sx0:sx1]
        a_s = ps.after[sy0:sy1, sx0:sx1]
        hz_s = ps.haze[sy0:sy1, sx0:sx1] if ps.haze is not None else None
        if hz_s is not None:
            any_haze |= hz_s >= 30
        any_drop |= cv2.subtract(b_s, a_s) >= 30
        any_fill |= cv2.subtract(a_s, b_s) >= 30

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
    base_plate_covs: dict[str, np.ndarray] | None = None,
) -> dict[tuple, RawMultiPlateTile]:
    """2400 dpi 未キャッシュ生分版タイル群を MuPDF C 分版（またはフォールバック GS/PyMuPDF）で取得する。"""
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

    # MuPDF 特色セパレーションが有効な場合は Ghostscript マクロブロック起動・pikepdf 再保存を完全にスキップ
    if is_mupdf_spot_available():
        for _, _, x0, y0, x1, y1, _, rkey in missing:
            rt = _extract_raw_rect_tile(
                pdf_path, page_idx, page_w_mm, page_h_mm, x0, y0, x1, y1, SIM_DPI, known_spots,
                base_plate_covs=base_plate_covs,
            )
            tile_cache.put_raw(rkey, rt)
            resolved[rkey] = rt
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
    *,
    compute_haze: bool = True,
) -> dict[tuple[tuple, str], PlateTileSlice | None]:
    """未キャッシュの指定版シミュレーションのみ並列実行し、(raw_key, pname) -> PlateTileSlice を返す。"""
    result: dict[tuple[tuple, str], PlateTileSlice | None] = {}
    to_compute: list[tuple[tuple, RawMultiPlateTile, str, SimParams, tuple, tuple]] = []

    for item in tasks:
        raw_key, raw_tile, pname, sparams, params_key, local_neg = item
        if raw_tile.padded_plates.get(pname) is None:
            result[(raw_key, pname)] = None
            continue
        sim_key = (raw_key, pname, params_key, local_neg)
        hit, cached = tile_cache.get_sim(sim_key)
        if hit:
            if cached is not None and compute_haze and cached.haze is None:
                to_compute.append(item)
            else:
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
            sl = tile_cache.get_or_compute_sim(
                rkey, rtile, pname, sparams, pkey, lneg, compute_haze=compute_haze
            )
            return (rkey, pname), sl

        done_cnt = 0
        with cv2_single_thread_pool_guard(1):
            with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4, total_compute)) as pool:
                futs = [pool.submit(_run, it) for it in to_compute]
                for fut in as_completed(futs):
                    k, sl = fut.result()
                    result[k] = sl
                    done_cnt += 1
                    if progress_cb is not None:
                        progress_cb(50 + int(round((done_cnt / total_compute) * 30)), "simulate")
    else:
        rkey, rtile, pname, sparams, pkey, lneg = to_compute[0]
        result[(rkey, pname)] = tile_cache.get_or_compute_sim(
            rkey, rtile, pname, sparams, pkey, lneg, compute_haze=compute_haze
        )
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
    base_plate_covs: dict[str, np.ndarray] | None = None,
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
        base_plate_covs=base_plate_covs,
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
        _warm_sim_slices_parallel(tile_cache, sim_tasks, progress_cb=progress_cb, compute_haze=True)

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


def render_world_tile_layer_png(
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
) -> bytes:
    """固定 24mm ワールドタイル (tx, ty) を高速 PNG エンコードして返す。

    単版 before/after は 3ch RGB 展開や float32 を一切行わず、
    1ch uint8 縮小 -> グレースケール/インデックスカラー PNG エンコードで最速応答する。
    """
    all_ink_names = list(inks.keys()) if inks else list(PROCESS_INKS)
    selected_plates = (
        all_ink_names if enabled_plates is None else [p for p in enabled_plates if p in all_ink_names]
    )

    if mode in ("before", "after") and len(selected_plates) == 1:
        tile_x0 = tx * WORLD_TILE_MM
        tile_y0 = ty * WORLD_TILE_MM
        tile_x1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
        tile_y1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)
        if tile_x1 <= tile_x0 or tile_y1 <= tile_y0:
            return encode_single_plate_png(np.zeros((16, 16), dtype=np.uint8), (255, 255, 255), mono=mono)

        pname = selected_plates[0]
        disp_rgb = _plate_display_rgb(inks, pname)
        # カラーモードの純白単版（白版等）は全画素 255 のため分版・シミュ・縮小を完全スキップ
        if not mono and disp_rgb == (255, 255, 255):
            scale_px = SIM_DPI / 25.4
            w_est = max(1, int(round((tile_x1 - tile_x0) * scale_px)))
            h_est = max(1, int(round((tile_y1 - tile_y0) * scale_px)))
            long_est = max(h_est, w_est)
            if max_px > 0 and long_est > max_px:
                s_est = max_px / float(long_est)
                w_est = max(4, int(round(w_est * s_est)))
                h_est = max(4, int(round(h_est * s_est)))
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
        long_side = max(h, w)
        if max_px > 0 and long_side > max_px:
            scale = max_px / float(long_side)
            dst_w = max(4, int(round(w * scale)))
            dst_h = max(4, int(round(h * scale)))
        else:
            dst_w, dst_h = w, h

        if cov_u8 is None:
            return encode_uniform_plate_png(dst_h, dst_w, 0, disp_rgb, mono=mono)

        # 全面均一濃度のタイル（ベタ背景・白紙等）は resize・再圧縮をスキップしてキャッシュ即返却
        min_v, max_v, _, _ = cv2.minMaxLoc(cov_u8)
        if min_v == max_v:
            return encode_uniform_plate_png(dst_h, dst_w, int(min_v), disp_rgb, mono=mono)

        if dst_w != w or dst_h != h:
            # 縮小比 < 2.0（例: 2268->1536 = 1.48x）は固定小数点 SIMD の INTER_LINEAR が ~8x 高速
            interp = cv2.INTER_LINEAR if long_side < max(dst_w, dst_h) * 2 else cv2.INTER_AREA
            cov_u8 = cv2.resize(cov_u8, (dst_w, dst_h), interpolation=interp)
        return encode_single_plate_png(cov_u8, disp_rgb, mono=mono)

    if mode == "diff" and selected_plates:
        tile_x0 = tx * WORLD_TILE_MM
        tile_y0 = ty * WORLD_TILE_MM
        tile_x1 = min(page_w_mm, (tx + 1) * WORLD_TILE_MM)
        tile_y1 = min(page_h_mm, (ty + 1) * WORLD_TILE_MM)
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
        long_side = max(h, w)
        if max_px > 0 and long_side > max_px:
            scale = max_px / float(long_side)
            dst_w = max(4, int(round(w * scale)))
            dst_h = max(4, int(round(h * scale)))
        else:
            dst_w, dst_h = w, h

        # 差分マスクは 2400 dpi で厳密抽出してから縮小（1px 欠落・潰れも落とさない）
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
                # 淡色コンテキスト背景は高速 INTER_LINEAR（差分マスク側は INTER_AREA で 1px 欠落なし保持）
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
        mode=mode,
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

    # mode == "diff"（フルページ概略差分）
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
    mode: Literal["after", "diff"] = "after",
    plate: str | None = None,
    enabled_plates: list[str] | None = None,
    sim_plates: list[str] | None = None,
    mono: bool = False,
    page_idx: int = 0,
    sim_slice_cache: OrderedDict[tuple, PlateTileSlice] | None = None,
    sim_slice_lock: threading.Lock | None = None,
    diff_max_px: int = 2048,
) -> bytes:
    """広域プレビュー用シミュレート版／差分を高速 PNG エンコードして返す。"""
    any_arr = next((a for a in base_covs.values() if a is not None and a.size > 0), None)
    if any_arr is None:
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

    # mode == "diff": フルページ概略差分は max_px=2048 に縮小してから高速 SIMD RGB 合成＆エンコード
    all_ink_names = list(inks.keys()) if inks else list(PROCESS_INKS)
    sel = all_ink_names if enabled_plates is None else [p for p in enabled_plates if p in all_ink_names]
    sim_set = set(all_ink_names) if sim_plates is None else set(sim_plates)

    long_side = max(h_px, w_px)
    if diff_max_px > 0 and long_side > diff_max_px:
        scale = diff_max_px / float(long_side)
        dst_w = max(4, int(round(w_px * scale)))
        dst_h = max(4, int(round(h_px * scale)))
    else:
        dst_w, dst_h = w_px, h_px

    if not sel:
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
