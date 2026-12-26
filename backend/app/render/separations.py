"""Ghostscript tiffsep を使った版別レンダリング・合成・インキ値取得。

- オーバープリント反映 (SimulateOverprint=true) と非反映 (SimulateOverprint=false) の
  両方で各版のグレースケール画像（8bit: 0=インキなし, 255=100%）を生成する。
  ※ Ghostscript の tiffsep 出力は「白=255(インキ0%), 黒=0(インキ100%)」なので読み込み時に反転して扱う。
- 選択された版の組み合わせでリアルタイム合成 PNG を返す（減法混色モデル）。
- カーソル座標 (mm) の各版網% (0.0-100.0) を返す。
"""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import sys
import urllib.parse
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..model import DocumentModel, InkInfo


def _app_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[3]


_GS_CACHE: tuple[str | None, str | None] | None = None


def find_ghostscript() -> str | None:
    """Ghostscript 実行バイナリパスを探索する（`TC_GS_BIN` 変更に追従するキャッシュ付き）。"""
    global _GS_CACHE
    env = os.environ.get("TC_GS_BIN")
    if _GS_CACHE is not None and _GS_CACHE[0] == env:
        cached = _GS_CACHE[1]
        if cached is None or Path(cached).exists():
            return cached

    found_path: str | None = None
    if env and Path(env).exists():
        found_path = env
    else:
        base = _app_base_dir()
        local_candidates = [
            base / "tools" / "gs" / "bin" / "gswin64c.exe",
            base / "_internal" / "tools" / "gs" / "bin" / "gswin64c.exe",
            base / "tools" / "gs" / "bin" / "gs",
            Path("/opt/homebrew/bin/gs"),
            Path("/usr/local/bin/gs"),
        ]
        for c in local_candidates:
            if c.exists():
                found_path = str(c)
                break
        if found_path is None:
            for name in ("gswin64c", "gswin32c", "gs"):
                found = shutil.which(name)
                if found:
                    found_path = found
                    break

    _GS_CACHE = (env, found_path)
    return found_path


@dataclass
class SeparationSet:
    """1ページ分の版別ラスター群（overprint ON / OFF）。"""

    page_index: int
    dpi: int
    overprint: bool
    width_px: int
    height_px: int
    # 版名 -> TIFF パス
    plate_paths: dict[str, Path]
    # Ghostscript が生成した合成プレビュー TIFF
    composite_path: Path | None = None


def decode_gs_plate_name(raw_name: str) -> str:
    """Ghostscript 10.x が URL エンコードした特色名（UTF-8 / CP932 / 二重UTF-8化CP932）を正しく復号する。"""
    raw_bytes = urllib.parse.unquote_to_bytes(raw_name)
    try:
        s = raw_bytes.decode("utf-8")
        # Ghostscript 10.x は PDF 内の生 CP932(Shift-JIS) バイト列を Latin-1 と見なして
        # UTF-8 エンコードする（例: 白 = 0x94 0x92 -> %C2%94%C2%92 -> '\x94\x92'）。
        # 全文字が 0x00..0xFF かつ 0x80..0xFF を含む場合は CP932 として復元を試みる。
        if any(0x80 <= ord(ch) <= 0xFF for ch in s) and all(ord(ch) <= 0xFF for ch in s):
            try:
                return s.encode("latin-1").decode("cp932")
            except UnicodeDecodeError:
                pass
        return s
    except UnicodeDecodeError:
        pass
    try:
        return raw_bytes.decode("cp932")
    except UnicodeDecodeError:
        return urllib.parse.unquote(raw_name)


def is_white_ink_name(name: str) -> bool:
    low = name.strip().lower()
    if low in ("w", "w1", "w2", "opw", "op-w"):
        return True
    return any(tok in low for tok in ("white", "白", "シロ", "しろ", "ホワイト", "opaq"))


def infer_rgb_from_composite(
    comp_rgb: np.ndarray,
    plate_covs_u8: dict[str, np.ndarray],
    plate_name: str,
) -> tuple[int, int, int]:
    """合成 RGB 画像と各版の 0..255 網%配列から、指定特色版の純粋な表示 RGB を中央値で推定する。"""
    if is_white_ink_name(plate_name):
        return (255, 255, 255)
    target_cov = plate_covs_u8.get(plate_name)
    if target_cov is None or comp_rgb.shape[:2] != target_cov.shape:
        return (160, 160, 160)

    mask = target_cov >= 191  # >= 75%
    if not np.any(mask):
        mask = target_cov >= 64  # >= 25%
    if not np.any(mask):
        return (160, 160, 160)

    clean_mask = mask.copy()
    for other_name, other_cov in plate_covs_u8.items():
        if other_name == plate_name or other_cov.shape != target_cov.shape:
            continue
        clean_mask &= other_cov < 38  # < 15%
    use_mask = clean_mask if int(clean_mask.sum()) >= 16 else mask

    pts = comp_rgb[use_mask]
    if pts.shape[0] > 512:
        pts = pts[:: max(1, pts.shape[0] // 512)]
    med = np.median(pts, axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def infer_plate_display_rgb(
    sep: SeparationSet,
    plate_name: str,
    known_inks: dict[str, InkInfo],
) -> tuple[int, int, int]:
    """未登録の特色版（白版・DIC・金 等）の正確な表示 RGB を Ghostscript の合成 TIFF から推定する。"""
    if plate_name in known_inks:
        return known_inks[plate_name].display_rgb
    if is_white_ink_name(plate_name):
        return (255, 255, 255)
    if sep.composite_path is None or plate_name not in sep.plate_paths:
        return (160, 160, 160)

    try:
        plate_covs_u8: dict[str, np.ndarray] = {}
        for name, path in sep.plate_paths.items():
            with Image.open(path) as im:
                plate_covs_u8[name] = 255 - np.asarray(im.convert("L"), dtype=np.uint8)
        with Image.open(sep.composite_path) as comp_im:
            comp_rgb = np.asarray(comp_im.convert("RGB"), dtype=np.uint8)
        return infer_rgb_from_composite(comp_rgb, plate_covs_u8, plate_name)
    except Exception:  # noqa: BLE001
        pass
    return (160, 160, 160)


@lru_cache(maxsize=128)
def make_plate_lut(display_rgb: tuple[int, int, int], mono: bool = False) -> np.ndarray:
    """0..255 網% -> RGB (256, 3) uint8 ルックアップテーブルを生成する。"""
    t = np.arange(256, dtype=np.float32) * (1.0 / 255.0)
    r, g, b = (20.0, 20.0, 20.0) if mono else (float(display_rgb[0]), float(display_rgb[1]), float(display_rgb[2]))
    lut = np.empty((256, 3), dtype=np.uint8)
    lut[:, 0] = np.clip(255.0 - t * (255.0 - r), 0.0, 255.0).astype(np.uint8)
    lut[:, 1] = np.clip(255.0 - t * (255.0 - g), 0.0, 255.0).astype(np.uint8)
    lut[:, 2] = np.clip(255.0 - t * (255.0 - b), 0.0, 255.0).astype(np.uint8)
    lut.setflags(write=False)
    return lut


_MONO_COV_LUT: np.ndarray = np.ascontiguousarray(make_plate_lut((0, 0, 0), mono=True)[:, 0])
_MONO_COV_LUT.setflags(write=False)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    payload = chunk_type + data
    return struct.pack(">I", len(data)) + payload + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF)


def _is_desktop_fast_png() -> bool:
    return os.environ.get("TC_DESKTOP_MODE") == "1"


def _deflate_bytes(buf: bytes | memoryview, *, color_type: int, compress_level: int | None) -> bytes:
    # 必ず zlib.compressobj を使用して GIL を解放する（zlib.compress は GIL 保持で 8 並列時に 3x 遅延する）
    lvl = 1 if compress_level is None else compress_level
    strategy = zlib.Z_RLE if color_type in (0, 3) else zlib.Z_FIXED
    comp = zlib.compressobj(lvl, zlib.DEFLATED, 15, 9, strategy)
    return comp.compress(buf) + comp.flush()


def encode_fast_png(
    img: np.ndarray,
    *,
    color_type: int,
    bit_depth: int = 8,
    plte_rgb: bytes | None = None,
    trns: bytes | None = None,
    compress_level: int | None = None,
) -> bytes:
    """PNG フィルタ=0 + 高速 DEFLATE で PNG エンコードする（デスクトップ時は level=0 で ~20x 高速化）。

    - color_type=0: 8bit グレースケール (H, W)
    - color_type=2: 24bit RGB (H, W, 3)（RGB そのまま渡し可）
    - color_type=3: 1/2/8bit インデックスカラー (H, W) + `plte_rgb`
    """
    if color_type in (0, 3):
        if img.ndim != 2:
            raise ValueError(f"Expected 2D array for color_type={color_type}, got shape={img.shape}")
        h, w = img.shape
        if color_type == 3 and (plte_rgb is None or len(plte_rgb) == 0):
            raise ValueError("plte_rgb is required for color_type=3")
        src_u8 = np.ascontiguousarray(img, dtype=np.uint8)
        if color_type == 3 and bit_depth == 1:
            view_2d = np.packbits(src_u8, axis=1)
            row_bytes = view_2d.shape[1]
            raw = np.empty((h, row_bytes + 1), dtype=np.uint8)
            raw[:, 0] = 0
            raw[:, 1:] = view_2d
        elif color_type == 3 and bit_depth == 2:
            row_bytes = (w + 3) // 4
            raw = np.zeros((h, row_bytes + 1), dtype=np.uint8)
            # 非ゼロ行範囲だけ 2-bit パック（疎な diff_marks / 見当ズレオーバーレイで ~7x 高速）
            _, by, _, bh = cv2.boundingRect(src_u8)
            if bh > 0:
                sub = src_u8[by : by + bh]
                pad_w = (-w) & 3
                if pad_w:
                    sub = np.pad(sub, ((0, 0), (0, pad_w)), mode="constant")
                v = sub.reshape(bh, -1, 4)
                out_p = np.left_shift(v[:, :, 0], 6)
                out_p |= np.left_shift(v[:, :, 1], 4)
                out_p |= np.left_shift(v[:, :, 2], 2)
                out_p |= v[:, :, 3]
                raw[by : by + bh, 1:] = out_p
        else:
            bit_depth = 8
            row_bytes = w
            raw = np.empty((h, row_bytes + 1), dtype=np.uint8)
            raw[:, 0] = 0
            raw[:, 1:] = src_u8
    elif color_type == 2:
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB array for color_type=2, got shape={img.shape}")
        h, w, _ = img.shape
        bit_depth = 8
        row_bytes = w * 3
        view_2d = np.ascontiguousarray(img, dtype=np.uint8).reshape(h, row_bytes)
        raw = np.empty((h, row_bytes + 1), dtype=np.uint8)
        raw[:, 0] = 0
        raw[:, 1:] = view_2d
    else:
        raise ValueError(f"Unsupported PNG color_type={color_type}")

    idat = _deflate_bytes(memoryview(raw), color_type=color_type, compress_level=compress_level)

    ihdr = struct.pack(">IIBBBBB", w, h, bit_depth, color_type, 0, 0, 0)
    parts = [b"\x89PNG\r\n\x1a\n", _png_chunk(b"IHDR", ihdr)]
    if color_type == 3 and plte_rgb is not None:
        parts.append(_png_chunk(b"PLTE", plte_rgb))
        if trns is not None:
            parts.append(_png_chunk(b"tRNS", trns))
    parts.append(_png_chunk(b"IDAT", idat))
    parts.append(_png_chunk(b"IEND", b""))
    return b"".join(parts)


_DIFF_MARKS_PLTE = bytes([
    0, 0, 0,        # 0: transparent
    96, 165, 250,   # 1: haze (skyblue)
    37, 99, 235,    # 2: dropout (blue)
    239, 68, 68,    # 3: fill-in / gain (red)
])
_DIFF_MARKS_TRNS = bytes([0, 225, 245, 245])


@lru_cache(maxsize=64)
def encode_empty_diff_marks_png(h: int, w: int) -> bytes:
    """完全透過の差分マーク PNG（差分なし版向け 0ms キャッシュ応答）。"""
    return encode_fast_png(
        np.zeros((h, w), dtype=np.uint8),
        color_type=3,
        bit_depth=2,
        plte_rgb=_DIFF_MARKS_PLTE,
        trns=_DIFF_MARKS_TRNS,
    )


def encode_diff_marks_png(idx_u8: np.ndarray) -> bytes:
    """差分マーク配列 (0=透過, 1=カスレ水色, 2=欠落青, 3=潰れ赤) を 2-bit 透過インデックス PNG で超高速出力する。"""
    if cv2.minMaxLoc(idx_u8)[1] == 0:
        h, w = idx_u8.shape
        return encode_empty_diff_marks_png(h, w)
    return encode_fast_png(
        idx_u8,
        color_type=3,
        bit_depth=2,
        plte_rgb=_DIFF_MARKS_PLTE,
        trns=_DIFF_MARKS_TRNS,
    )


def _grayscale_png_to_indexed_png(gray_png: bytes, palette_rgb_bytes: bytes) -> bytes:
    """1ch グレースケール PNG (color_type=0, bit_depth=8) を 8bit インデックスカラー PNG (color_type=3 + PLTE) に高速変換する。"""
    # PNG signature (8) + IHDR length (4) + "IHDR" (4) + IHDR data (13) + CRC (4) = 33 bytes
    if len(gray_png) < 33 or gray_png[:8] != b"\x89PNG\r\n\x1a\n" or gray_png[12:16] != b"IHDR":
        raise ValueError("Invalid PNG header")
    ihdr_data = bytearray(gray_png[16:29])
    if ihdr_data[8] != 8 or ihdr_data[9] != 0:
        raise ValueError(f"Expected 8-bit grayscale PNG, got depth={ihdr_data[8]} type={ihdr_data[9]}")
    ihdr_data[9] = 3  # Indexed color
    ihdr_payload = b"IHDR" + bytes(ihdr_data)
    ihdr_crc = struct.pack(">I", zlib.crc32(ihdr_payload) & 0xFFFFFFFF)

    plte_payload = b"PLTE" + palette_rgb_bytes
    plte_chunk = (
        struct.pack(">I", len(palette_rgb_bytes))
        + plte_payload
        + struct.pack(">I", zlib.crc32(plte_payload) & 0xFFFFFFFF)
    )
    return gray_png[:16] + bytes(ihdr_data) + ihdr_crc + plte_chunk + gray_png[33:]


@lru_cache(maxsize=128)
def _make_plate_lut_channels(display_rgb: tuple[int, int, int], mono: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`cv2.LUT` 用の 1ch uint8 (256,) テーブル 3 枚 (R, G, B) をキャッシュ生成する。"""
    lut = make_plate_lut(display_rgb, mono=mono)
    r = np.ascontiguousarray(lut[:, 0])
    g = np.ascontiguousarray(lut[:, 1])
    b = np.ascontiguousarray(lut[:, 2])
    r.setflags(write=False)
    g.setflags(write=False)
    b.setflags(write=False)
    return r, g, b


def render_single_plate_layer(
    cov_u8: np.ndarray,
    display_rgb: tuple[int, int, int],
    *,
    mono: bool = False,
) -> np.ndarray:
    """1版分の 0..255 網%配列から、CSS mix-blend-mode: multiply 合成用の RGB 画像を SIMD `cv2.LUT` で高速生成する。

    - 0% (インキなし) = 白 (255, 255, 255) -> multiply で下層に一切影響しない
    - 100% (ベタ) = mono なら黒 (20, 20, 20)、color なら display_rgb
    """
    rgb_key = (int(display_rgb[0]), int(display_rgb[1]), int(display_rgb[2]))
    if mono:
        g_lut = _MONO_COV_LUT
        g = cv2.LUT(cov_u8, g_lut)
        return cv2.merge((g, g, g))
    lr, lg, lb = _make_plate_lut_channels(rgb_key, mono=False)
    return cv2.merge((cv2.LUT(cov_u8, lr), cv2.LUT(cov_u8, lg), cv2.LUT(cov_u8, lb)))


@lru_cache(maxsize=128)
def encode_uniform_plate_png(
    h: int,
    w: int,
    cov_val: int,
    display_rgb: tuple[int, int, int],
    mono: bool = False,
) -> bytes:
    """全面均一濃度の単版 PNG をサイズ・濃度・色別にキャッシュ生成する（縮小・再圧縮完全スキップ）。"""
    v = max(0, min(255, int(cov_val)))
    if mono:
        gray_val = int(_MONO_COV_LUT[v])
        return encode_fast_png(np.full((h, w), gray_val, dtype=np.uint8), color_type=0)
    rgb_key = (int(display_rgb[0]), int(display_rgb[1]), int(display_rgb[2]))
    if v == 0 or rgb_key == (255, 255, 255):
        return encode_fast_png(np.full((h, w), 255, dtype=np.uint8), color_type=0)
    lut = make_plate_lut(rgb_key, mono=False)
    return encode_fast_png(np.full((h, w), v, dtype=np.uint8), color_type=3, plte_rgb=lut.tobytes())


def encode_white_plate_png(h: int, w: int) -> bytes:
    """純白単版 PNG (255=紙白) をサイズ別にキャッシュ生成する（白版カラー表示用 0ms 応答）。"""
    return encode_uniform_plate_png(h, w, 0, (255, 255, 255), False)


def encode_single_plate_png(
    cov_u8: np.ndarray,
    display_rgb: tuple[int, int, int],
    *,
    mono: bool = False,
    known_binary: bool = False,
) -> bytes:
    """1版分の 0..255 網%配列を 3ch RGB 展開・filter 探索なしで高速 PNG エンコードする。

    - mono=True : 1ch グレースケール PNG（255=紙白 〜 20=ベタ黒）
    - mono=False: 8bit インデックスカラー PNG（IHDR type=3 + 768byte PLTE チャンク）
                  OpenCV / PIL / 全ブラウザで `render_single_plate_layer` と 0px 誤差で展開される。
    """
    h, w = cov_u8.shape
    min_v, max_v = cv2.minMaxLoc(cov_u8)[:2]
    if min_v == max_v:
        if int(min_v) == 0 and not mono:
            return encode_white_plate_png(h, w)
        return encode_uniform_plate_png(h, w, int(min_v), display_rgb, mono=mono)

    if mono:
        gray_u8 = cv2.LUT(cov_u8, _MONO_COV_LUT)
        return encode_fast_png(gray_u8, color_type=0)

    rgb_key = (int(display_rgb[0]), int(display_rgb[1]), int(display_rgb[2]))
    if rgb_key == (255, 255, 255):
        return encode_white_plate_png(h, w)

    # 純2値（0 / 255 のみ）の版は 1-bit indexed PNG (6-byte PLTE + Z_RLE) で高速・極小出力
    # np.packbits は 255 -> 1, 0 -> 0 のため冗長な cv2.threshold をスキップ
    if known_binary or cv2.countNonZero(cv2.inRange(cov_u8, 1, 254)) == 0:
        plte_2 = bytes([255, 255, 255, rgb_key[0], rgb_key[1], rgb_key[2]])
        return encode_fast_png(cov_u8, color_type=3, bit_depth=1, plte_rgb=plte_2)

    lut = make_plate_lut(rgb_key, mono=False)
    return encode_fast_png(cov_u8, color_type=3, plte_rgb=lut.tobytes())


def _parse_spot_names_from_gs(stderr: str) -> dict[int, str]:
    """Ghostscript の `%%SeparationName:` 出力から s0, s1... と特色名の対応を読む。"""
    mapping: dict[int, str] = {}
    idx = 0
    for line in stderr.splitlines():
        m = re.match(r"%%SeparationName:\s*(.+?)\s*$", line.strip())
        if m:
            mapping[idx] = m.group(1)
            idx += 1
    return mapping


def render_separations(
    pdf_path: Path,
    out_dir: Path,
    page_index: int = 0,
    dpi: int = 150,
    overprint: bool = True,
    known_spots: list[str] | None = None,
) -> SeparationSet:
    """Ghostscript tiffsep で指定ページの版別 TIFF を書き出す。"""
    gs = find_ghostscript()
    if not gs:
        raise RuntimeError("Ghostscript が見つかりません（TC_GS_BIN または tools/gs を確認してください）。")

    mode = "op" if overprint else "noop"
    target_dir = out_dir / f"p{page_index}_{dpi}dpi_{mode}"
    target_dir.mkdir(parents=True, exist_ok=True)
    out_prefix = target_dir / "sep.tif"

    cmd = [
        gs,
        "-dSAFER",
        "-dBATCH",
        "-dNOPAUSE",
        "-sDEVICE=tiffsep",
        f"-r{dpi}",
        f"-dFirstPage={page_index + 1}",
        f"-dLastPage={page_index + 1}",
        "-dOverprint=/enable" if overprint else "-dOverprint=/disable",
        "-dTextAlphaBits=4",
        "-dGraphicsAlphaBits=4",
        f"-sOutputFile={out_prefix}",
        str(pdf_path),
    ]
    run_kwargs: dict = {"capture_output": True, "text": True, "check": False}
    if sys.platform == "win32":
        run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    proc = subprocess.run(cmd, **run_kwargs)
    if proc.returncode != 0:
        raise RuntimeError(f"Ghostscript 実行エラー (code={proc.returncode}): {proc.stderr or proc.stdout}")

    plates: dict[str, Path] = {}
    for proc_ink in ("Cyan", "Magenta", "Yellow", "Black"):
        p = target_dir / f"sep({proc_ink}).tif"
        if p.exists():
            plates[proc_ink] = p

    # 特色版: Ghostscript 10.x は `sep(特色名).tif` または `sep.s0.tif` 形式で出力する
    spot_map = _parse_spot_names_from_gs(proc.stdout + "\n" + proc.stderr)
    for f in sorted(target_dir.glob("sep*.tif")):
        if f.name == "sep.tif":
            continue
        m_paren = re.match(r"^sep\((.+)\)\.tif$", f.name)
        if m_paren:
            ink_name = decode_gs_plate_name(m_paren.group(1))
            if ink_name not in plates:
                plates[ink_name] = f
            continue
        m_s = re.match(r"^sep\.s(\d+)\.tif$", f.name)
        if m_s:
            s_idx = int(m_s.group(1))
            ink_name = spot_map.get(s_idx)
            if not ink_name and known_spots and s_idx < len(known_spots):
                ink_name = known_spots[s_idx]
            ink_name = ink_name or f"Spot_{s_idx}"
            plates[ink_name] = f

    comp = out_prefix if out_prefix.exists() else None
    ref = comp or next(iter(plates.values()), None)
    if ref is None:
        raise RuntimeError("版別画像が1枚も生成されませんでした。")
    with Image.open(ref) as im:
        w, h = im.size

    return SeparationSet(
        page_index=page_index,
        dpi=dpi,
        overprint=overprint,
        width_px=w,
        height_px=h,
        plate_paths=plates,
        composite_path=comp,
    )


def _load_coverage(tif_path: Path) -> np.ndarray:
    """TIFF を 0.0(紙白) 〜 1.0(ベタ100%) の float32 配列で返す。"""
    with Image.open(tif_path) as im:
        arr = np.asarray(im.convert("L"), dtype=np.float32)
    return 1.0 - (arr / 255.0)


def compose_plates(
    sep: SeparationSet,
    inks: dict[str, InkInfo],
    enabled_plates: list[str] | None = None,
    single_grayscale: bool = False,
) -> Image.Image:
    """指定された版の組み合わせを合成し、RGB PIL.Image を返す。

    - enabled_plates が None の場合は全版を表示。
    - single_grayscale=True かつ有効版が1枚のときはグレースケール（黒=100%, 白=0%）で表示。
    """
    selected = list(sep.plate_paths.keys()) if enabled_plates is None else [p for p in enabled_plates if p in sep.plate_paths]

    if not selected:
        return Image.new("RGB", (sep.width_px, sep.height_px), (255, 255, 255))

    if single_grayscale:
        white_remain = np.ones((sep.height_px, sep.width_px), dtype=np.float32)
        for name in selected:
            cov = _load_coverage(sep.plate_paths[name])
            white_remain *= 1.0 - cov
            del cov
        gray = np.clip(white_remain * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(gray, mode="L").convert("RGB")

    # 減法混色（メモリ効率のためチャンネル単位でインプレース計算: 大判データで 512MB 枠に収める）
    canvas = np.ones((sep.height_px, sep.width_px, 3), dtype=np.float32)
    for name in selected:
        cov = _load_coverage(sep.plate_paths[name])
        info = inks.get(name)
        if info is not None:
            r, g, b = info.display_rgb
        elif is_white_ink_name(name):
            r, g, b = (255, 255, 255)
        else:
            r, g, b = (160, 160, 160)
        for ch, val in enumerate((r / 255.0, g / 255.0, b / 255.0)):
            canvas[:, :, ch] *= 1.0 - cov * (1.0 - val)
        del cov

    out = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def sample_ink_values(
    sep: SeparationSet,
    doc: DocumentModel,
    x_mm: float,
    y_mm: float,
) -> dict[str, float]:
    """指定座標 (表示座標 mm) の各版網% (0.0〜100.0) を返す。"""
    page = doc.pages[sep.page_index]
    if page.width_mm <= 0 or page.height_mm <= 0:
        return {}
    px = int(round((x_mm / page.width_mm) * (sep.width_px - 1)))
    py = int(round((y_mm / page.height_mm) * (sep.height_px - 1)))
    px = max(0, min(sep.width_px - 1, px))
    py = max(0, min(sep.height_px - 1, py))

    result: dict[str, float] = {}
    for name, path in sep.plate_paths.items():
        with Image.open(path) as im:
            val = im.convert("L").getpixel((px, py))
        pct = round((1.0 - (val / 255.0)) * 100.0, 1)
        result[name] = pct
    return result
