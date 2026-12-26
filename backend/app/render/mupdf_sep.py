"""PyMuPDF (MuPDF C-native) マルチ版セパレーションエンジン。

Ghostscript プロセス起動・pikepdf 一時ファイル再保存を完全に排除し、
CMYK + 全特色版（Shift-JIS/UTF-8 特色名・白版・オーバープリント・非表示 OCG レイヤー・ページ回転を含む）
をメモリ上で直接高速抽出する。

※ PyMuPDF はプロセス全体で単一の `fz_context` を共有するため、
   すべての MuPDF 呼び出しはモジュールレベル `_MUPDF_LOCK` で直列化する。
   C レベルでの描画は 1 回あたり数十〜数百 ms で完了するため、
   直列化しても Ghostscript 起動比で 10〜50 倍高速かつ完全にスレッドセーフ。
"""

from __future__ import annotations

import atexit
from collections import OrderedDict
import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import re
import threading

import cv2
import numpy as np
import pymupdf
from pymupdf import mupdf as m

from ..model import PROCESS_INKS
from .separations import decode_gs_plate_name, infer_rgb_from_composite, is_white_ink_name

MM_TO_PT: float = 72.0 / 25.4
_MUPDF_LOCK = threading.RLock()
_MAX_CACHED_PAGES = 6

# Pre-faulted scratch buffer for MuPDF CMYK+Spot pixmaps (strictly guarded by _MUPDF_LOCK).
# Avoids Windows soft page faults on repeated super-tile allocations (~7.8x faster alloc+memset).
_SCRATCH_BUF: object | None = None
_SCRATCH_CAP: int = 0
_MAX_SCRATCH_BYTES: int = 64 * 1024 * 1024


def _free_scratch_buf() -> None:
    global _SCRATCH_BUF, _SCRATCH_CAP
    if _SCRATCH_BUF is not None:
        buf = _SCRATCH_BUF
        _SCRATCH_BUF = None
        _SCRATCH_CAP = 0
        try:
            if hasattr(m, "delete_bytes"):
                m.delete_bytes(buf)
        except Exception:  # noqa: BLE001
            pass


atexit.register(_free_scratch_buf)


def _get_scratch_buf(need_bytes: int) -> object | None:
    """`_MUPDF_LOCK` 保持中に再利用可能な pre-faulted MuPDF バッファを返す。"""
    global _SCRATCH_BUF, _SCRATCH_CAP
    if (
        need_bytes <= 0
        or need_bytes > _MAX_SCRATCH_BYTES
        or not hasattr(m, "new_bytes")
        or not hasattr(m, "fz_new_pixmap_with_bbox_and_data")
    ):
        return None
    if _SCRATCH_BUF is None or _SCRATCH_CAP < need_bytes:
        _free_scratch_buf()
        new_cap = min(_MAX_SCRATCH_BYTES, max(need_bytes, _SCRATCH_CAP * 2, 4 * 1024 * 1024))
        _SCRATCH_BUF = m.new_bytes(new_cap)
        _SCRATCH_CAP = new_cap
    return _SCRATCH_BUF


@dataclass
class _CachedPage:
    doc: pymupdf.Document
    page: pymupdf.Page
    dlist: pymupdf.DisplayList
    seps: object  # m.FzSeparations
    spot_names: list[str]
    page_w_pt: float
    page_h_pt: float


_PAGE_CACHE: OrderedDict[tuple[str, int, int, int], _CachedPage] = OrderedDict()


def is_mupdf_spot_available() -> bool:
    """PyMuPDF が特色セパレーション描画 (FZ_ENABLE_SPOT_RENDERING) に対応しているか返す。"""
    return bool(getattr(m, "FZ_ENABLE_SPOT_RENDERING", 0) == 1 and hasattr(m, "fz_page_separations"))


_RE_PCT_HEX = re.compile(r"%[0-9A-Fa-f]{2}")


def _sanitize_utf8(s: str) -> str:
    """サロゲート文字等の UTF-8 エンコード不能文字を確実に除去・置換する。"""
    try:
        s.encode("utf-8")
        return s
    except UnicodeEncodeError:
        return s.encode("utf-8", "replace").decode("utf-8")


def _decode_raw_pdf_bytes(raw_bytes: bytes) -> str:
    for enc in ("utf-8", "cp932", "euc_jp", "latin-1"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", "replace")


def decode_mupdf_plate_name(raw_name: str) -> str:
    """MuPDF の `fz_separation_name` が返す文字列（surrogateescape 化 CP932 / UTF-8 / latin-1 / %XX）を復号する。"""
    if not raw_name:
        return raw_name
    # 1) PyMuPDF SWIG は PDF Name 内の非 UTF-8 バイト列（Illustrator の Shift-JIS/CP932 特色名等）を
    #    UTF-8 surrogateescape（U+DC80..U+DCFF）で返すため、元バイト列へ戻してから CP932 等で復号する。
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in raw_name):
        raw_bytes = raw_name.encode("utf-8", "surrogateescape")
        return _sanitize_utf8(_decode_raw_pdf_bytes(raw_bytes))

    # 2) 生バイト列が latin-1 として解釈された場合（全文字 <= 0xFF かつ 0x80..0xFF を含む）
    if any(0x80 <= ord(ch) <= 0xFF for ch in raw_name) and all(ord(ch) <= 0xFF for ch in raw_name):
        try:
            raw_bytes = raw_name.encode("latin-1")
            for enc in ("utf-8", "cp932"):
                try:
                    decoded = raw_bytes.decode(enc)
                    if decoded != raw_name:
                        return _sanitize_utf8(decoded)
                except UnicodeDecodeError:
                    continue
        except UnicodeEncodeError:
            pass

    # 3) URL エンコード (%XX) が含まれる場合は既存 Ghostscript デコーダーへフォールバック
    if _RE_PCT_HEX.search(raw_name):
        return _sanitize_utf8(decode_gs_plate_name(raw_name))
    return _sanitize_utf8(raw_name)


def _file_cache_key(pdf_path: Path, page_idx: int) -> tuple[str, int, int, int]:
    resolved = pdf_path.resolve()
    st = resolved.stat()
    return (str(resolved), int(st.st_size), int(st.st_mtime_ns), int(page_idx))


def _evict_entry(entry: _CachedPage) -> None:
    try:
        entry.seps = None
        entry.dlist = None  # type: ignore[assignment]
        entry.page = None  # type: ignore[assignment]
        entry.doc.close()
    except Exception:  # noqa: BLE001
        pass


def clear_mupdf_sep_cache(pdf_path: Path | None = None) -> None:
    """キャッシュされた PyMuPDF Document / DisplayList を解放する。"""
    with _MUPDF_LOCK:
        if pdf_path is None:
            while _PAGE_CACHE:
                _, entry = _PAGE_CACHE.popitem(last=False)
                _evict_entry(entry)
            return
        target = str(pdf_path.resolve())
        to_remove = [k for k in _PAGE_CACHE if k[0] == target]
        for k in to_remove:
            entry = _PAGE_CACHE.pop(k)
            _evict_entry(entry)


def _get_cached_page(pdf_path: Path, page_idx: int, *, pdf_bytes: bytes | None = None) -> _CachedPage:
    """指定ページの Document / DisplayList / Separations をロック下で取得・キャッシュする。"""
    key = _file_cache_key(pdf_path, page_idx)
    cached = _PAGE_CACHE.get(key)
    if cached is not None:
        _PAGE_CACHE.move_to_end(key)
        return cached

    if pdf_bytes is not None:
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    else:
        st = pdf_path.resolve().stat()
        if st.st_size <= 64 * 1024 * 1024:
            # Windows でのファイルロック残留を防ぐため、通常サイズの PDF はメモリから開く
            doc = pymupdf.open(stream=pdf_path.read_bytes(), filetype="pdf")
        else:
            doc = pymupdf.open(pdf_path)
    try:
        if page_idx < 0 or page_idx >= len(doc):
            raise IndexError(f"ページインデックス範囲外: {page_idx} / {len(doc)}")
        page = doc[page_idx]
        seps = m.fz_page_separations(page.this)
        spot_names: list[str] = []
        if seps is not None and getattr(seps, "m_internal", None):
            n_spots = int(m.fz_count_separations(seps))
            if n_spots > int(m.FZ_MAX_SEPARATIONS) - 4:
                raise RuntimeError(f"特色版数が MuPDF 上限を超えています: {n_spots}")
            for i in range(n_spots):
                raw_name = m.fz_separation_name(seps, i)
                spot_names.append(decode_mupdf_plate_name(raw_name))
                m.fz_set_separation_behavior(seps, i, m.FZ_SEPARATION_SPOT)
        else:
            # 特色なし純 CMYK PDF でも空 FzSeparations を渡すことで
            # MuPDF のオーバープリント（ノセ /OP /op /OPM）シミュレーションを完全に有効化する
            seps = m.fz_new_separations(0)

        dlist = page.get_displaylist()
        rect = page.rect
        entry = _CachedPage(
            doc=doc,
            page=page,
            dlist=dlist,
            seps=seps,
            spot_names=spot_names,
            page_w_pt=float(rect.width),
            page_h_pt=float(rect.height),
        )
    except Exception:
        try:
            doc.close()
        except Exception:  # noqa: BLE001
            pass
        raise

    _PAGE_CACHE[key] = entry
    _PAGE_CACHE.move_to_end(key)
    while len(_PAGE_CACHE) > _MAX_CACHED_PAGES:
        _, old = _PAGE_CACHE.popitem(last=False)
        _evict_entry(old)
    return entry


def warm_cached_page(pdf_path: Path, page_idx: int, *, pdf_bytes: bytes | None = None) -> None:
    """ワーカー起動後・空きワーカーに PDF の DisplayList / Separations を事前ロードする。"""
    if not is_mupdf_spot_available():
        return
    with _MUPDF_LOCK:
        _get_cached_page(pdf_path, page_idx, pdf_bytes=pdf_bytes)


def render_strip_plates_mupdf(
    pdf_path: Path,
    page_idx: int,
    dpi: float | None,
    strip_idx: int,
    num_strips: int,
    *,
    return_meta: bool = False,
    pdf_bytes: bytes | None = None,
    base_cap_px: int | None = None,
) -> dict[str, Any]:
    """ページ全体を整数ピクセル行 `num_strips` 分割で 100% シームレス並列描画する。"""
    if not is_mupdf_spot_available():
        raise RuntimeError("PyMuPDF の特色セパレーション描画が利用できません。")

    with _MUPDF_LOCK:
        entry = _get_cached_page(pdf_path, page_idx, pdf_bytes=pdf_bytes)
        if dpi is None:
            cap = int(base_cap_px or 1400)
            long_mm = max(entry.page_w_pt, entry.page_h_pt, 1.0) * (25.4 / 72.0)
            eff_dpi = float(max(28, min(280, int((cap * 25.4) / long_mm))))
        else:
            eff_dpi = float(dpi)
        scale = eff_dpi / 72.0
        full_w = max(1, int(round(entry.page_w_pt * scale)))
        full_h = max(1, int(round(entry.page_h_pt * scale)))
        by0 = (full_h * strip_idx) // num_strips
        by1 = (full_h * (strip_idx + 1)) // num_strips
        bx0, bx1 = 0, full_w

        meta: dict[str, Any] | None = None
        if return_meta:
            page = entry.page
            inv = ~page.transformation_matrix
            d = page.get_text("dict")
            raw_spans: list[tuple[tuple[float, float, float, float], str, str]] = []
            for block in d.get("blocks", []):
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if not text:
                            continue
                        r = pymupdf.Rect(span["bbox"]) * inv
                        raw_spans.append(((float(r.x0), float(r.y0), float(r.x1), float(r.y1)), text, str(span.get("font", ""))))
            meta = {
                "spot_names": list(entry.spot_names),
                "raw_spans": raw_spans,
                "full_w": full_w,
                "full_h": full_h,
            }

        plates: dict[str, np.ndarray] = {}
        if by1 > by0 and entry.seps is not None:
            bbox = m.FzIrect(bx0, by0, bx1, by1)
            mat = m.FzMatrix(scale, 0, 0, scale, 0, 0)
            scissor = m.fz_rect_from_irect(bbox)
            use_disable_aa = eff_dpi >= 1800.0
            pix = None
            dev = None
            raw_buf = None
            interleaved = None
            try:
                enabled_spot_names = list(entry.spot_names)
                est_bytes = (bx1 - bx0) * (by1 - by0) * (4 + len(enabled_spot_names)) + (by1 - by0) * 16 + 64
                scratch = _get_scratch_buf(est_bytes)
                if scratch is not None:
                    pix = m.fz_new_pixmap_with_bbox_and_data(m.fz_device_cmyk(), bbox, entry.seps, 0, scratch)
                    clear_bytes = int(pix.h()) * int(pix.stride())
                    if clear_bytes > _SCRATCH_CAP:
                        del pix
                        pix = m.fz_new_pixmap_with_bbox(m.fz_device_cmyk(), bbox, entry.seps, 0)
                        clear_bytes = int(pix.h()) * int(pix.stride())
                else:
                    pix = m.fz_new_pixmap_with_bbox(m.fz_device_cmyk(), bbox, entry.seps, 0)
                    clear_bytes = int(pix.h()) * int(pix.stride())
                ctypes.memset(int(pix.samples()), 0, clear_bytes)
                if use_disable_aa:
                    prev_gaa = int(m.fz_graphics_aa_level())
                    prev_taa = int(m.fz_text_aa_level())
                    m.fz_set_aa_level(0)
                dev = m.fz_new_draw_device(m.FzMatrix(1, 0, 0, 1, 0, 0), pix)
                try:
                    m.fz_run_display_list(entry.dlist.this, dev, mat, scissor, m.FzCookie())
                finally:
                    m.fz_close_device(dev)
                    if use_disable_aa:
                        m.fz_set_graphics_aa_level(prev_gaa)
                        m.fz_set_text_aa_level(prev_taa)
                w = int(pix.w())
                h = int(pix.h())
                n = int(pix.n())
                stride = int(pix.stride())
                raw_buf = (ctypes.c_ubyte * (h * stride)).from_address(int(pix.samples()))
                interleaved = np.frombuffer(raw_buf, dtype=np.uint8).reshape(h, stride)[:, : w * n].reshape(h, w, n)
                for idx_c, pname in enumerate(PROCESS_INKS):
                    plates[pname] = cv2.extractChannel(interleaved, idx_c)
                for idx_s, sname in enumerate(enabled_spot_names):
                    ch = 4 + idx_s
                    if ch >= n:
                        break
                    if not sname or sname in ("All", "None"):
                        continue
                    extracted = cv2.extractChannel(interleaved, ch)
                    if sname in plates:
                        cv2.max(plates[sname], extracted, dst=plates[sname])
                    else:
                        plates[sname] = extracted
            finally:
                del interleaved
                del raw_buf
                del dev
                del pix

    return {
        "by0": by0,
        "by1": by1,
        "full_w": full_w,
        "full_h": full_h,
        "plates": plates,
        "meta": meta,
    }


def extract_page_spot_names(pdf_path: Path, page_idx: int) -> list[str]:
    """指定ページ内の全特色版名（復号済み）を高速取得する。"""
    if not is_mupdf_spot_available():
        return []
    with _MUPDF_LOCK:
        entry = _get_cached_page(pdf_path, page_idx)
        return list(entry.spot_names)


def extract_page_spots_and_live_text(
    pdf_path: Path,
    page_idx: int,
) -> tuple[list[str], list[tuple[tuple[float, float, float, float], str, str]]]:
    """キャッシュ済み MuPDF ページから特色版名とライブテキスト span を 1 回のオープンで同時取得する。"""
    with _MUPDF_LOCK:
        entry = _get_cached_page(pdf_path, page_idx)
        spots = list(entry.spot_names)
        page = entry.page
        inv = ~page.transformation_matrix  # MuPDF 座標 → PDF ユーザー空間
        d = page.get_text("dict")
        raw_spans: list[tuple[tuple[float, float, float, float], str, str]] = []
        for block in d.get("blocks", []):
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text = span.get("text", "").strip()
                    if not text:
                        continue
                    r = pymupdf.Rect(span["bbox"]) * inv
                    raw_spans.append(((float(r.x0), float(r.y0), float(r.x1), float(r.y1)), text, str(span.get("font", ""))))
        return spots, raw_spans


def render_rect_plates_mupdf(
    pdf_path: Path,
    page_idx: int,
    dpi: float,
    clip_mm: tuple[float, float, float, float] | None = None,
    *,
    active_plates_hint: set[str] | None = None,
    disable_aa: bool | None = None,
) -> tuple[dict[str, np.ndarray], tuple[int, int]]:
    """MuPDF C ネイティブ描画で CMYK + 全特色版を 0..255 網%配列（0=紙白, 255=100%）として返す。

    - `active_plates_hint` が渡された場合でも描画自体は全版（overprint/knockout 保存）で行い、
      チャンネル分割コピー時のみ対象版へ絞ることで不要なメモリコピーを排除する。

    Returns:
        (plates_dict, (width_px, height_px))
    """
    if not is_mupdf_spot_available():
        raise RuntimeError("PyMuPDF の特色セパレーション描画 (FZ_ENABLE_SPOT_RENDERING) が無効です。")

    scale = float(dpi) / 72.0
    with _MUPDF_LOCK:
        entry = _get_cached_page(pdf_path, page_idx)
        full_w = max(1, int(round(entry.page_w_pt * scale)))
        full_h = max(1, int(round(entry.page_h_pt * scale)))

        if clip_mm is None:
            bx0, by0, bx1, by1 = 0, 0, full_w, full_h
        else:
            cx0, cy0, cx1, cy1 = clip_mm
            bx0 = max(0, min(full_w - 1, int(math.floor(cx0 * MM_TO_PT * scale))))
            by0 = max(0, min(full_h - 1, int(math.floor(cy0 * MM_TO_PT * scale))))
            bx1 = max(bx0 + 1, min(full_w, int(math.ceil(cx1 * MM_TO_PT * scale))))
            by1 = max(by0 + 1, min(full_h, int(math.ceil(cy1 * MM_TO_PT * scale))))

        if entry.seps is not None:
            # active_plates_hint が渡された場合は存在しない特色版を FZ_SEPARATION_DISABLED にして
            # ピクセルメモリ帯域・クリア・描画コストを大幅削減（不在版はインキ0のため結果ビット完全一致）
            beh_changed = False
            enabled_spot_names: list[str] = []
            if active_plates_hint is not None and entry.spot_names:
                for i, sname in enumerate(entry.spot_names):
                    if sname in ("All", "None") or sname in active_plates_hint:
                        m.fz_set_separation_behavior(entry.seps, i, m.FZ_SEPARATION_SPOT)
                        enabled_spot_names.append(sname)
                    else:
                        m.fz_set_separation_behavior(entry.seps, i, m.FZ_SEPARATION_DISABLED)
                        beh_changed = True
            else:
                enabled_spot_names = list(entry.spot_names)

            bbox = m.FzIrect(bx0, by0, bx1, by1)
            mat = m.FzMatrix(scale, 0, 0, scale, 0, 0)
            scissor = m.fz_rect_from_irect(bbox)
            use_disable_aa = (float(dpi) >= 1800.0) if disable_aa is None else bool(disable_aa)
            pix = None
            dev = None
            raw_buf = None
            interleaved = None
            try:
                est_bytes = (bx1 - bx0) * (by1 - by0) * (4 + len(enabled_spot_names)) + (by1 - by0) * 16 + 64
                scratch = _get_scratch_buf(est_bytes)
                if scratch is not None:
                    pix = m.fz_new_pixmap_with_bbox_and_data(m.fz_device_cmyk(), bbox, entry.seps, 0, scratch)
                    clear_bytes = int(pix.h()) * int(pix.stride())
                    if clear_bytes > _SCRATCH_CAP:
                        del pix
                        pix = m.fz_new_pixmap_with_bbox(m.fz_device_cmyk(), bbox, entry.seps, 0)
                        clear_bytes = int(pix.h()) * int(pix.stride())
                else:
                    pix = m.fz_new_pixmap_with_bbox(m.fz_device_cmyk(), bbox, entry.seps, 0)
                    clear_bytes = int(pix.h()) * int(pix.stride())
                ctypes.memset(int(pix.samples()), 0, clear_bytes)
                # 高解像度・見当ズレ検査領域はアンチエイリアスを無効化し、エッジ鮮鋭度と物理幅精度を確保する
                if use_disable_aa:
                    prev_gaa = int(m.fz_graphics_aa_level())
                    prev_taa = int(m.fz_text_aa_level())
                    m.fz_set_aa_level(0)
                dev = m.fz_new_draw_device(m.FzMatrix(1, 0, 0, 1, 0, 0), pix)
                try:
                    m.fz_run_display_list(entry.dlist.this, dev, mat, scissor, m.FzCookie())
                finally:
                    m.fz_close_device(dev)
                    if use_disable_aa:
                        m.fz_set_graphics_aa_level(prev_gaa)
                        m.fz_set_text_aa_level(prev_taa)

                w = int(pix.w())
                h = int(pix.h())
                n = int(pix.n())
                stride = int(pix.stride())
                expected_n = 4 + len(enabled_spot_names)
                if n < 4:
                    raise RuntimeError(f"予期しない pixmap チャンネル数: n={n}, expected={expected_n}")

                # `pix` のメモリを参照している間に各版を独立な contiguous uint8 配列へコピー
                raw_buf = (ctypes.c_ubyte * (h * stride)).from_address(int(pix.samples()))
                interleaved = np.frombuffer(raw_buf, dtype=np.uint8).reshape(h, stride)[:, : w * n].reshape(h, w, n)

                plates: dict[str, np.ndarray] = {}
                for idx_c, pname in enumerate(PROCESS_INKS):
                    if active_plates_hint is not None and pname not in active_plates_hint:
                        continue
                    plates[pname] = cv2.extractChannel(interleaved, idx_c)

                for idx_s, sname in enumerate(enabled_spot_names):
                    ch = 4 + idx_s
                    if ch >= n:
                        break
                    if not sname or sname in ("All", "None"):
                        continue
                    if active_plates_hint is not None and sname not in active_plates_hint:
                        continue
                    ch_arr = cv2.extractChannel(interleaved, ch)
                    if sname in plates:
                        cv2.max(plates[sname], ch_arr, dst=plates[sname])
                    else:
                        plates[sname] = ch_arr
            finally:
                del interleaved
                del raw_buf
                del dev
                del pix
                if beh_changed:
                    for i in range(len(entry.spot_names)):
                        m.fz_set_separation_behavior(entry.seps, i, m.FZ_SEPARATION_SPOT)
        else:
            clip_pt = pymupdf.Rect(bx0 / scale, by0 / scale, bx1 / scale, by1 / scale)
            pix = entry.dlist.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale),
                clip=clip_pt,
                colorspace=pymupdf.csCMYK,
                alpha=False,
            )
            w, h = int(pix.width), int(pix.height)
            cmyk = np.frombuffer(pix.samples, dtype=np.uint8).reshape(h, w, 4)
            plates = {
                pname: np.ascontiguousarray(cmyk[:, :, idx_c])
                for idx_c, pname in enumerate(PROCESS_INKS)
                if active_plates_hint is None or pname in active_plates_hint
            }
            del cmyk
            del pix

    return plates, (w, h)


def render_super_tile_crops_mupdf(
    pdf_path: Path,
    page_idx: int,
    dpi: float,
    super_clip_mm: tuple[float, float, float, float],
    tile_clips_mm: dict[tuple[int, int], tuple[float, float, float, float]],
    *,
    super_active_plates_hint: set[str],
    tile_plate_hints: dict[tuple[int, int], set[str]] | None = None,
    target_plates: set[str] | None = None,
    disable_aa: bool = True,
) -> tuple[dict[tuple[int, int], dict[str, np.ndarray]], dict[tuple[int, int], tuple[int, int]]]:
    """スーパータイルを MuPDF で 1 回だけ描画し、必要な各タイル矩形・該当版のみを直接切り出す。

    フルスーパータイル配列および各タイルに不在な版のコピーを完全に排除する。
    """
    if not is_mupdf_spot_available():
        raise RuntimeError("PyMuPDF の特色セパレーション描画 (FZ_ENABLE_SPOT_RENDERING) が無効です。")

    scale = float(dpi) / 72.0
    crops_by_coord: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    sizes_by_coord: dict[tuple[int, int], tuple[int, int]] = {}

    with _MUPDF_LOCK:
        entry = _get_cached_page(pdf_path, page_idx)
        full_w = max(1, int(round(entry.page_w_pt * scale)))
        full_h = max(1, int(round(entry.page_h_pt * scale)))

        cx0, cy0, cx1, cy1 = super_clip_mm
        bx0 = max(0, min(full_w - 1, int(math.floor(cx0 * MM_TO_PT * scale))))
        by0 = max(0, min(full_h - 1, int(math.floor(cy0 * MM_TO_PT * scale))))
        bx1 = max(bx0 + 1, min(full_w, int(math.ceil(cx1 * MM_TO_PT * scale))))
        by1 = max(by0 + 1, min(full_h, int(math.ceil(cy1 * MM_TO_PT * scale))))

        if entry.seps is not None:
            beh_changed = False
            enabled_spot_names: list[str] = []
            if entry.spot_names:
                for i, sname in enumerate(entry.spot_names):
                    if sname in ("All", "None") or sname in super_active_plates_hint:
                        m.fz_set_separation_behavior(entry.seps, i, m.FZ_SEPARATION_SPOT)
                        enabled_spot_names.append(sname)
                    else:
                        m.fz_set_separation_behavior(entry.seps, i, m.FZ_SEPARATION_DISABLED)
                        beh_changed = True
            else:
                enabled_spot_names = list(entry.spot_names)

            bbox = m.FzIrect(bx0, by0, bx1, by1)
            mat = m.FzMatrix(scale, 0, 0, scale, 0, 0)
            scissor = m.fz_rect_from_irect(bbox)
            pix = None
            dev = None
            raw_buf = None
            interleaved = None
            try:
                est_bytes = (bx1 - bx0) * (by1 - by0) * (4 + len(enabled_spot_names)) + (by1 - by0) * 16 + 64
                scratch = _get_scratch_buf(est_bytes)
                if scratch is not None:
                    pix = m.fz_new_pixmap_with_bbox_and_data(m.fz_device_cmyk(), bbox, entry.seps, 0, scratch)
                    clear_bytes = int(pix.h()) * int(pix.stride())
                    if clear_bytes > _SCRATCH_CAP:
                        del pix
                        pix = m.fz_new_pixmap_with_bbox(m.fz_device_cmyk(), bbox, entry.seps, 0)
                        clear_bytes = int(pix.h()) * int(pix.stride())
                else:
                    pix = m.fz_new_pixmap_with_bbox(m.fz_device_cmyk(), bbox, entry.seps, 0)
                    clear_bytes = int(pix.h()) * int(pix.stride())
                ctypes.memset(int(pix.samples()), 0, clear_bytes)
                if disable_aa:
                    prev_gaa = int(m.fz_graphics_aa_level())
                    prev_taa = int(m.fz_text_aa_level())
                    m.fz_set_aa_level(0)
                dev = m.fz_new_draw_device(m.FzMatrix(1, 0, 0, 1, 0, 0), pix)
                try:
                    m.fz_run_display_list(entry.dlist.this, dev, mat, scissor, m.FzCookie())
                finally:
                    m.fz_close_device(dev)
                    if disable_aa:
                        m.fz_set_graphics_aa_level(prev_gaa)
                        m.fz_set_text_aa_level(prev_taa)

                w = int(pix.w())
                h = int(pix.h())
                n = int(pix.n())
                stride = int(pix.stride())
                if n < 4:
                    raise RuntimeError(f"予期しない pixmap チャンネル数: n={n}")

                raw_buf = (ctypes.c_ubyte * (h * stride)).from_address(int(pix.samples()))
                interleaved = np.frombuffer(raw_buf, dtype=np.uint8).reshape(h, stride)[:, : w * n].reshape(h, w, n)

                ch_by_name: dict[str, list[int]] = {}
                for idx_c, pname in enumerate(PROCESS_INKS):
                    if pname in super_active_plates_hint and (target_plates is None or pname in target_plates):
                        ch_by_name.setdefault(pname, []).append(idx_c)
                for idx_s, sname in enumerate(enabled_spot_names):
                    ch = 4 + idx_s
                    if ch >= n:
                        break
                    if not sname or sname in ("All", "None"):
                        continue
                    if sname in super_active_plates_hint and (target_plates is None or sname in target_plates):
                        ch_by_name.setdefault(sname, []).append(ch)

                for coord, (tpx0, tpy0, tpx1, tpy1) in tile_clips_mm.items():
                    tbx0 = max(0, min(w - 1, int(math.floor(tpx0 * MM_TO_PT * scale)) - bx0))
                    tby0 = max(0, min(h - 1, int(math.floor(tpy0 * MM_TO_PT * scale)) - by0))
                    tbx1 = max(tbx0 + 1, min(w, int(math.ceil(tpx1 * MM_TO_PT * scale)) - bx0))
                    tby1 = max(tby0 + 1, min(h, int(math.ceil(tpy1 * MM_TO_PT * scale)) - by0))
                    sizes_by_coord[coord] = (tbx1 - tbx0, tby1 - tby0)

                    want_hint = tile_plate_hints.get(coord, super_active_plates_hint) if tile_plate_hints else super_active_plates_hint
                    tile_plates: dict[str, np.ndarray] = {}
                    sub_inter = interleaved[tby0:tby1, tbx0:tbx1]
                    for pname, ch_list in ch_by_name.items():
                        if pname not in want_hint:
                            continue
                        arr = cv2.extractChannel(sub_inter, ch_list[0])
                        for extra_ch in ch_list[1:]:
                            cv2.max(arr, cv2.extractChannel(sub_inter, extra_ch), dst=arr)
                        tile_plates[pname] = arr
                    crops_by_coord[coord] = tile_plates
            finally:
                del interleaved
                del raw_buf
                del dev
                del pix
                if beh_changed:
                    for i in range(len(entry.spot_names)):
                        m.fz_set_separation_behavior(entry.seps, i, m.FZ_SEPARATION_SPOT)
        else:
            clip_pt = pymupdf.Rect(bx0 / scale, by0 / scale, bx1 / scale, by1 / scale)
            pix = entry.dlist.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale),
                clip=clip_pt,
                colorspace=pymupdf.csCMYK,
                alpha=False,
            )
            w, h = int(pix.width), int(pix.height)
            cmyk = np.frombuffer(pix.samples, dtype=np.uint8).reshape(h, w, 4)
            for coord, (tpx0, tpy0, tpx1, tpy1) in tile_clips_mm.items():
                tbx0 = max(0, min(w - 1, int(math.floor(tpx0 * MM_TO_PT * scale)) - bx0))
                tby0 = max(0, min(h - 1, int(math.floor(tpy0 * MM_TO_PT * scale)) - by0))
                tbx1 = max(tbx0 + 1, min(w, int(math.ceil(tpx1 * MM_TO_PT * scale)) - bx0))
                tby1 = max(tby0 + 1, min(h, int(math.ceil(tpy1 * MM_TO_PT * scale)) - by0))
                sizes_by_coord[coord] = (tbx1 - tbx0, tby1 - tby0)
                want_hint = tile_plate_hints.get(coord, super_active_plates_hint) if tile_plate_hints else super_active_plates_hint
                crops_by_coord[coord] = {
                    pname: np.ascontiguousarray(cmyk[tby0:tby1, tbx0:tbx1, idx_c])
                    for idx_c, pname in enumerate(PROCESS_INKS)
                    if pname in want_hint and (target_plates is None or pname in target_plates)
                }
            del cmyk
            del pix

    return crops_by_coord, sizes_by_coord


def infer_spot_rgbs_mupdf_batch(
    pdf_path: Path,
    page_idx: int,
    plate_names: list[str],
    plates_cov_u8: dict[str, np.ndarray],
    *,
    max_side: int = 128,
) -> dict[str, tuple[int, int, int]]:
    """複数の未知特色版の表示 RGB を、縮小合成 RGB 1 回のみの描画で一括推定する。"""
    result: dict[str, tuple[int, int, int]] = {}
    to_infer: list[str] = []
    for pname in plate_names:
        if is_white_ink_name(pname):
            result[pname] = (255, 255, 255)
        elif plates_cov_u8.get(pname) is None:
            result[pname] = (160, 160, 160)
        else:
            to_infer.append(pname)

    if not to_infer:
        return result

    ref_cov = plates_cov_u8[to_infer[0]]
    h, w = ref_cov.shape
    scale_thumb = min(1.0, float(max_side) / float(max(h, w, 1)))
    tw = max(1, int(round(w * scale_thumb)))
    th = max(1, int(round(h * scale_thumb)))

    with _MUPDF_LOCK:
        entry = _get_cached_page(pdf_path, page_idx)
        scale_x = float(tw) / max(entry.page_w_pt, 1e-6)
        scale_y = float(th) / max(entry.page_h_pt, 1e-6)
        pix = entry.dlist.get_pixmap(
            matrix=pymupdf.Matrix(scale_x, scale_y),
            colorspace=pymupdf.csRGB,
            alpha=False,
        )
        comp_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()

    ch, cw = comp_rgb.shape[:2]
    thumb_covs: dict[str, np.ndarray] = {}
    for pname, cov in plates_cov_u8.items():
        if cov.shape == (ch, cw):
            thumb_covs[pname] = cov
        else:
            thumb_covs[pname] = cv2.resize(cov, (cw, ch), interpolation=cv2.INTER_AREA)

    for pname in to_infer:
        result[pname] = infer_rgb_from_composite(comp_rgb, thumb_covs, pname)
    return result


def infer_spot_rgb_mupdf(
    pdf_path: Path,
    page_idx: int,
    plate_name: str,
    plates_cov_u8: dict[str, np.ndarray],
) -> tuple[int, int, int]:
    """未知特色版（`known_inks` 未登録）の表示 RGB を MuPDF 合成レンダリングから推定する。"""
    return infer_spot_rgbs_mupdf_batch(pdf_path, page_idx, [plate_name], plates_cov_u8)[plate_name]
