"""版別タイル合成（減法混色 RGB・モノクロ・差分背景・透過差分マーク PNG）。"""

from __future__ import annotations

from typing import Literal

import cv2
import numpy as np

from ..model import InkInfo
from ..render import encode_diff_marks_png, encode_empty_diff_marks_png, make_plate_lut
from .tile_cache import (
    PlateTileSlice,
    RawMultiPlateTile,
    _apply_haze_to_coverage_u8,
    _plate_display_rgb,
)


def _downsample_mask_preserve_any(mask_u8: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    """2値差分マスク（0 or 255）を縮小時に 1px の欠落・潰れも落とさず bool マスクで返す。"""
    if mask_u8.shape[1] == dst_w and mask_u8.shape[0] == dst_h:
        return mask_u8 > 0
    return cv2.resize(mask_u8, (dst_w, dst_h), interpolation=cv2.INTER_AREA) > 0


def _paint_mask_to_idx(idx: np.ndarray, mask_u8: np.ndarray, dst_w: int, dst_h: int, val: int) -> None:
    """2値差分マスク（0..255）をタイト bbox 内だけ縮小し、非ゼロ画素を `idx` へ高速書き込みする。"""
    bx, by, bw, bh = cv2.boundingRect(mask_u8)
    if bw == 0 or bh == 0:
        return
    mh, mw = mask_u8.shape
    if mw == dst_w and mh == dst_h:
        sub_idx = idx[by : by + bh, bx : bx + bw]
        sub_idx[mask_u8[by : by + bh, bx : bx + bw] > 0] = val
        return
    sx = float(dst_w) / float(mw)
    sy = float(dst_h) / float(mh)
    dx0 = max(0, min(dst_w - 1, int(bx * sx)))
    dy0 = max(0, min(dst_h - 1, int(by * sy)))
    dx1 = max(dx0 + 1, min(dst_w, int(round((bx + bw) * sx)) + 1))
    dy1 = max(dy0 + 1, min(dst_h, int(round((by + bh) * sy)) + 1))
    # 元座標に逆射影して境界ピクセルの欠落を防止
    px0 = max(0, min(mw - 1, int(dx0 / sx)))
    py0 = max(0, min(mh - 1, int(dy0 / sy)))
    px1 = max(px0 + 1, min(mw, int(round(dx1 / sx))))
    py1 = max(py0 + 1, min(mh, int(round(dy1 / sy))))
    roi_src = mask_u8[py0:py1, px0:px1]
    roi_ds = cv2.resize(roi_src, (dx1 - dx0, dy1 - dy0), interpolation=cv2.INTER_AREA)
    sub_idx = idx[dy0:dy1, dx0:dx1]
    sub_idx[roi_ds > 0] = val


def build_diff_marks_png(
    haze_u8: np.ndarray | None,
    drop_u8: np.ndarray,
    fill_u8: np.ndarray,
    dst_w: int,
    dst_h: int,
) -> bytes:
    """1版分の欠落(青)・カスレ(水色)・潰れ(赤)を透過インデックス PNG に高速エンコードする。

    優先度: 潰れ赤 (3) > カスレ水色 (1) > 完全欠落青 (2) > 透過 (0)
    """
    idx = np.zeros((dst_h, dst_w), dtype=np.uint8)
    _paint_mask_to_idx(idx, drop_u8, dst_w, dst_h, 2)
    if haze_u8 is not None:
        _paint_mask_to_idx(idx, haze_u8, dst_w, dst_h, 1)
    _paint_mask_to_idx(idx, fill_u8, dst_w, dst_h, 3)
    return encode_diff_marks_png(idx)


def build_diff_marks_png_from_sim(
    before_u8: np.ndarray,
    after_u8: np.ndarray,
    haze_arr: np.ndarray | None,
    dst_w: int,
    dst_h: int,
) -> bytes:
    """`before`/`after`/`haze` からフル配列の subtract/threshold を回避し、タイト ROI 内で高速に差分マーク PNG を生成する。"""
    has_haze = haze_arr is not None and haze_arr.size > 0 and int(cv2.minMaxLoc(haze_arr)[1]) >= 30
    diff_any = cv2.absdiff(before_u8, after_u8)
    _, diff_bin = cv2.threshold(diff_any, 29, 255, cv2.THRESH_BINARY)
    bx, by, bw, bh = cv2.boundingRect(diff_bin)
    if bw == 0 and not has_haze:
        return encode_empty_diff_marks_png(dst_h, dst_w)

    idx = np.zeros((dst_h, dst_w), dtype=np.uint8)
    mh, mw = before_u8.shape
    if bw > 0:
        b_roi = before_u8[by : by + bh, bx : bx + bw]
        a_roi = after_u8[by : by + bh, bx : bx + bw]
        _, drop_roi = cv2.threshold(cv2.subtract(b_roi, a_roi), 29, 255, cv2.THRESH_BINARY)
        _, fill_roi = cv2.threshold(cv2.subtract(a_roi, b_roi), 29, 255, cv2.THRESH_BINARY)
        if mw == dst_w and mh == dst_h:
            sub_idx = idx[by : by + bh, bx : bx + bw]
            sub_idx[drop_roi > 0] = 2
            if has_haze:
                hz_roi = haze_arr[by : by + bh, bx : bx + bw]  # type: ignore[index]
                # haze が bbox 外にもある場合は下で全範囲処理
                sub_idx[hz_roi >= 30] = 1
            sub_idx[fill_roi > 0] = 3
            if has_haze:
                hx, hy, hw, hh = cv2.boundingRect(cv2.threshold(haze_arr, 29, 255, cv2.THRESH_BINARY)[1])  # type: ignore[arg-type]
                if hw > 0 and (hx < bx or hy < by or hx + hw > bx + bw or hy + hh > by + bh):
                    # haze のみ先に反映して優先度 (fill > haze > drop) を完全維持
                    idx_h = np.zeros((dst_h, dst_w), dtype=np.uint8)
                    idx_h[by : by + bh, bx : bx + bw][drop_roi > 0] = 2
                    idx_h[hy : hy + hh, hx : hx + hw][haze_arr[hy : hy + hh, hx : hx + hw] >= 30] = 1  # type: ignore[index]
                    idx_h[by : by + bh, bx : bx + bw][fill_roi > 0] = 3
                    return encode_diff_marks_png(idx_h)
            return encode_diff_marks_png(idx)

        def _paint_roi(roi_mask: np.ndarray, rx: int, ry: int, val: int) -> None:
            lbx, lby, lbw, lbh = cv2.boundingRect(roi_mask)
            if lbw == 0:
                return
            gbx, gby = rx + lbx, ry + lby
            sx = float(dst_w) / float(mw)
            sy = float(dst_h) / float(mh)
            dx0 = max(0, min(dst_w - 1, int(gbx * sx)))
            dy0 = max(0, min(dst_h - 1, int(gby * sy)))
            dx1 = max(dx0 + 1, min(dst_w, int(round((gbx + lbw) * sx)) + 1))
            dy1 = max(dy0 + 1, min(dst_h, int(round((gby + lbh) * sy)) + 1))
            px0 = max(0, min(mw - 1, int(dx0 / sx)))
            py0 = max(0, min(mh - 1, int(dy0 / sy)))
            px1 = max(px0 + 1, min(mw, int(round(dx1 / sx))))
            py1 = max(py0 + 1, min(mh, int(round(dy1 / sy))))
            src_pad = np.zeros((py1 - py0, px1 - px0), dtype=np.uint8)
            ix0 = max(px0, rx)
            iy0 = max(py0, ry)
            ix1 = min(px1, rx + roi_mask.shape[1])
            iy1 = min(py1, ry + roi_mask.shape[0])
            if ix1 > ix0 and iy1 > iy0:
                src_pad[iy0 - py0 : iy1 - py0, ix0 - px0 : ix1 - px0] = roi_mask[
                    iy0 - ry : iy1 - ry, ix0 - rx : ix1 - rx
                ]
            roi_ds = cv2.resize(src_pad, (dx1 - dx0, dy1 - dy0), interpolation=cv2.INTER_AREA)
            idx[dy0:dy1, dx0:dx1][roi_ds > 0] = val

        _paint_roi(drop_roi, bx, by, 2)
        if has_haze:
            _, hz_bin = cv2.threshold(haze_arr, 29, 255, cv2.THRESH_BINARY)  # type: ignore[arg-type]
            _paint_mask_to_idx(idx, hz_bin, dst_w, dst_h, 1)
        _paint_roi(fill_roi, bx, by, 3)
        return encode_diff_marks_png(idx)

    # bw == 0 かつ has_haze == True
    _, hz_bin = cv2.threshold(haze_arr, 29, 255, cv2.THRESH_BINARY)  # type: ignore[arg-type]
    _paint_mask_to_idx(idx, hz_bin, dst_w, dst_h, 1)
    return encode_diff_marks_png(idx)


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
    active: list[tuple[str, np.ndarray | int, tuple[int, int, int]]] = []
    for pname in effective_plates:
        bc = cov_getter(pname)
        if bc is None:
            continue
        rgb = _plate_display_rgb(inks, pname)
        if not mono and rgb == (255, 255, 255):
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
                ps.neg_haze[sy0:sy1, sx0:sx1] if ps.neg_haze.size else ps.neg_haze,
                world_origin_px,
            )
        bc = raw_tile.before_crops.get(pname)
        if bc is None:
            return None
        return bc[sy0:sy1, sx0:sx1]

    if mode in ("before", "after"):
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

    out[any_drop] = (37, 99, 235)
    out[any_haze] = (96, 165, 250)
    out[any_fill] = (239, 68, 68)
    return out
