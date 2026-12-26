"""24mm ワールドタイルの生分版抽出（MuPDF C-native / Ghostscript / PyMuPDF CMYK）と並列シミュレーション起動。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Callable

import cv2
import numpy as np
import pikepdf
from PIL import Image
import pymupdf

from ..model import PROCESS_INKS
from ..render import (
    decode_gs_plate_name,
    find_ghostscript,
    is_mupdf_spot_available,
    render_rect_plates_mupdf,
    render_super_tile_crops_mupdf,
)
from .engine import SIM_DPI, cv2_single_thread_pool_guard
from .presets import SimParams
from .tile_cache import (
    MM_TO_PT,
    RAW_TILE_PAD_MM,
    PlateTileSlice,
    RawMultiPlateTile,
    SimTileCache,
)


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
    """Ghostscript tiffsep (-dUseCropBox) で矩形を CMYK＋特色の全版 0..255 網%マップに分離する。"""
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
    extracted_plates: frozenset[str] | None = None,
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
        if cv2.minMaxLoc(cov_u8)[1] == 0:
            padded[pname] = None
            crops[pname] = None
            continue
        arr = cov_u8.copy() if copy_slices else cov_u8
        crop_view = arr[ty0:ty1, tx0:tx1]
        padded[pname] = arr
        crops[pname] = crop_view if cv2.minMaxLoc(crop_view)[1] > 0 else None

    return RawMultiPlateTile(
        height=ty1 - ty0,
        width=tx1 - tx0,
        dpi=dpi,
        pad_box=(px0, py0, px1, py1),
        crop_box=(tx0, ty0, tx1, ty1),
        padded_plates=padded,
        before_crops=crops,
        extracted_plates=extracted_plates,
    )


def _compute_tile_hint_from_base_covs(
    base_plate_covs: dict[str, np.ndarray],
    page_w_mm: float,
    page_h_mm: float,
    px0: float,
    py0: float,
    px1: float,
    py1: float,
    safety_mm: float = 1.0,
    target_plates: set[str] | None = None,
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
        if target_plates is not None and pname not in target_plates:
            continue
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
    target_plates: set[str] | None = None,
) -> RawMultiPlateTile:
    """指定矩形 [rx0, ry0, rx1, ry1] の生分版（CMYK＋特色）を固定余白付きで抽出する。"""
    px0 = max(0.0, rx0 - RAW_TILE_PAD_MM)
    py0 = max(0.0, ry0 - RAW_TILE_PAD_MM)
    px1 = min(page_w_mm, rx1 + RAW_TILE_PAD_MM)
    py1 = min(page_h_mm, ry1 + RAW_TILE_PAD_MM)

    ext_set = frozenset(target_plates) if target_plates is not None else None
    active_hint: set[str] | None = set(target_plates) if target_plates is not None else None
    tight_mm: tuple[float, float, float, float] | None = None
    if base_plate_covs:
        active_hint, tight_mm = _compute_tile_hint_from_base_covs(
            base_plate_covs, page_w_mm, page_h_mm, px0, py0, px1, py1, safety_mm=1.0,
            target_plates=target_plates,
        )
        if not active_hint:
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
                extracted_plates=ext_set,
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

    return _build_raw_tile_from_padded(
        raw_plates, px0, py0, px1, py1, rx0, ry0, rx1, ry1, dpi, copy_slices=False, extracted_plates=ext_set
    )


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
    target_plates: set[str] | None = None,
) -> dict[tuple, RawMultiPlateTile]:
    """2400 dpi 未キャッシュ生分版タイル群を MuPDF C 分版（2x2 スーパータイル一括）で高速取得する。"""
    resolved: dict[tuple, RawMultiPlateTile] = {}
    missing = []
    for j in tile_jobs:
        cached = tile_cache.get_raw(j[7])
        if cached is not None and (
            cached.extracted_plates is None
            or (target_plates is not None and target_plates.issubset(cached.extracted_plates))
        ):
            resolved[j[7]] = cached
        else:
            missing.append(j)
    if not missing:
        return resolved

    tr_mod = sys.modules.get("app.sim.tile_renderer")
    extract_fn = getattr(tr_mod, "_extract_raw_rect_tile", _extract_raw_rect_tile)
    ext_set = frozenset(target_plates) if target_plates is not None else None

    if is_mupdf_spot_available():
        # 複数タイル時は 2x2 スーパータイル一括描画（個別描画比 ~1.43x 高速）
        if len(missing) >= 2 and extract_fn is _extract_raw_rect_tile:
            groups: dict[tuple[int, int], list[tuple]] = {}
            for j in missing:
                groups.setdefault((j[0] // 2, j[1] // 2), []).append(j)

            for grp in groups.values():
                if len(grp) == 1:
                    _, _, x0, y0, x1, y1, _, rkey = grp[0]
                    rt = _extract_raw_rect_tile(
                        pdf_path, page_idx, page_w_mm, page_h_mm, x0, y0, x1, y1, SIM_DPI, known_spots,
                        base_plate_covs=base_plate_covs, target_plates=target_plates,
                    )
                    tile_cache.put_raw(rkey, rt)
                    resolved[rkey] = rt
                    continue

                ux0 = max(0.0, min(j[2] for j in grp) - RAW_TILE_PAD_MM)
                uy0 = max(0.0, min(j[3] for j in grp) - RAW_TILE_PAD_MM)
                ux1 = min(page_w_mm, max(j[4] for j in grp) + RAW_TILE_PAD_MM)
                uy1 = min(page_h_mm, max(j[5] for j in grp) + RAW_TILE_PAD_MM)

                tile_clips_mm: dict[tuple[int, int], tuple[float, float, float, float]] = {}
                tile_hints: dict[tuple[int, int], set[str]] = {}
                union_hint: set[str] = set()
                has_hints = bool(base_plate_covs)
                if has_hints and base_plate_covs is not None:
                    for tx, ty, x0, y0, x1, y1, _, _ in grp:
                        px0 = max(0.0, x0 - RAW_TILE_PAD_MM)
                        py0 = max(0.0, y0 - RAW_TILE_PAD_MM)
                        px1 = min(page_w_mm, x1 + RAW_TILE_PAD_MM)
                        py1 = min(page_h_mm, y1 + RAW_TILE_PAD_MM)
                        tile_clips_mm[(tx, ty)] = (px0, py0, px1, py1)
                        thint, _ = _compute_tile_hint_from_base_covs(
                            base_plate_covs, page_w_mm, page_h_mm, px0, py0, px1, py1,
                            safety_mm=1.0, target_plates=target_plates,
                        )
                        tile_hints[(tx, ty)] = thint
                        union_hint.update(thint)
                    if not union_hint:
                        scale = SIM_DPI / 25.4
                        for tx, ty, x0, y0, x1, y1, _, rkey in grp:
                            px0, py0, px1, py1 = tile_clips_mm[(tx, ty)]
                            tw = max(1, int(round((x1 - x0) * scale)))
                            th = max(1, int(round((y1 - y0) * scale)))
                            rt = RawMultiPlateTile(
                                height=th, width=tw, dpi=SIM_DPI,
                                pad_box=(px0, py0, px1, py1), crop_box=(0, 0, tw, th),
                                padded_plates={}, before_crops={}, extracted_plates=ext_set,
                            )
                            tile_cache.put_raw(rkey, rt)
                            resolved[rkey] = rt
                        continue
                else:
                    for tx, ty, x0, y0, x1, y1, _, _ in grp:
                        tile_clips_mm[(tx, ty)] = (
                            max(0.0, x0 - RAW_TILE_PAD_MM),
                            max(0.0, y0 - RAW_TILE_PAD_MM),
                            min(page_w_mm, x1 + RAW_TILE_PAD_MM),
                            min(page_h_mm, y1 + RAW_TILE_PAD_MM),
                        )
                    if target_plates is not None:
                        union_hint = set(target_plates)
                    else:
                        union_hint = {"Cyan", "Magenta", "Yellow", "Black", *known_spots}

                try:
                    crops_by_coord, sizes_by_coord = render_super_tile_crops_mupdf(
                        pdf_path, page_idx, SIM_DPI,
                        super_clip_mm=(ux0, uy0, ux1, uy1),
                        tile_clips_mm=tile_clips_mm,
                        super_active_plates_hint=union_hint,
                        tile_plate_hints=tile_hints if has_hints else None,
                        target_plates=target_plates,
                        disable_aa=True,
                    )
                    for tx, ty, x0, y0, x1, y1, _, rkey in grp:
                        px0, py0, px1, py1 = tile_clips_mm[(tx, ty)]
                        t_plates = crops_by_coord.get((tx, ty), {})
                        if not t_plates:
                            scale = SIM_DPI / 25.4
                            tw = max(1, int(round((x1 - x0) * scale)))
                            th = max(1, int(round((y1 - y0) * scale)))
                            rt = RawMultiPlateTile(
                                height=th, width=tw, dpi=SIM_DPI,
                                pad_box=(px0, py0, px1, py1), crop_box=(0, 0, tw, th),
                                padded_plates={}, before_crops={}, extracted_plates=ext_set,
                            )
                        else:
                            rt = _build_raw_tile_from_padded(
                                t_plates, px0, py0, px1, py1, x0, y0, x1, y1, SIM_DPI,
                                copy_slices=False, extracted_plates=ext_set,
                            )
                        tile_cache.put_raw(rkey, rt)
                        resolved[rkey] = rt
                    continue
                except Exception:  # noqa: BLE001
                    pass

                for _, _, x0, y0, x1, y1, _, rkey in grp:
                    rt = _extract_raw_rect_tile(
                        pdf_path, page_idx, page_w_mm, page_h_mm, x0, y0, x1, y1, SIM_DPI, known_spots,
                        base_plate_covs=base_plate_covs, target_plates=target_plates,
                    )
                    tile_cache.put_raw(rkey, rt)
                    resolved[rkey] = rt
            return resolved

        for _, _, x0, y0, x1, y1, _, rkey in missing:
            rt = extract_fn(
                pdf_path, page_idx, page_w_mm, page_h_mm, x0, y0, x1, y1, SIM_DPI, known_spots,
                base_plate_covs=base_plate_covs,
                **({"target_plates": target_plates} if extract_fn is _extract_raw_rect_tile else {}),
            )
            tile_cache.put_raw(rkey, rt)
            resolved[rkey] = rt
        return resolved

    if use_gs and len(missing) > 1:
        gs_bin = find_ghostscript()
        if gs_bin:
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
            rt = extract_fn(
                pdf_path, page_idx, page_w_mm, page_h_mm, x0, y0, x1, y1, SIM_DPI, known_spots
            )
            tile_cache.put_raw(rkey, rt)
            return rkey, rt

        with ThreadPoolExecutor(max_workers=min(4, len(missing))) as pool:
            for rkey, rt in pool.map(_run_one, missing):
                resolved[rkey] = rt
    else:
        _, _, x0, y0, x1, y1, _, rkey = missing[0]
        rt = extract_fn(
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
