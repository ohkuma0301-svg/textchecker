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
import subprocess
import sys
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ..model import DocumentModel, InkInfo


def _app_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[3]


def find_ghostscript() -> str | None:
    env = os.environ.get("TC_GS_BIN")
    if env and Path(env).exists():
        return env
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
            return str(c)
    for name in ("gswin64c", "gswin32c", "gs"):
        found = shutil.which(name)
        if found:
            return found
    return None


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
        target_cov = _load_coverage(sep.plate_paths[plate_name])
        mask = target_cov >= 0.75
        if not np.any(mask):
            mask = target_cov >= 0.25
        if not np.any(mask):
            return (160, 160, 160)

        # 他の版が薄い箇所を優先して純粋な特色色をサンプリング
        clean_mask = mask.copy()
        for other_name, other_path in sep.plate_paths.items():
            if other_name == plate_name:
                continue
            other_cov = _load_coverage(other_path)
            clean_mask &= other_cov < 0.15
        use_mask = clean_mask if int(clean_mask.sum()) >= 16 else mask

        with Image.open(sep.composite_path) as comp_im:
            comp_rgb = np.asarray(comp_im.convert("RGB"), dtype=np.uint8)
        if comp_rgb.shape[:2] == use_mask.shape:
            pts = comp_rgb[use_mask]
            med = np.median(pts, axis=0)
            return (int(med[0]), int(med[1]), int(med[2]))
    except Exception:  # noqa: BLE001
        pass
    return (160, 160, 160)


def render_single_plate_layer(
    cov_u8: np.ndarray,
    display_rgb: tuple[int, int, int],
    *,
    mono: bool = False,
) -> np.ndarray:
    """1版分の 0..255 網%配列から、CSS mix-blend-mode: multiply 合成用の RGB 画像を生成する。

    - 0% (インキなし) = 白 (255, 255, 255) -> multiply で下層に一切影響しない
    - 100% (ベタ) = mono なら黒 (20, 22, 28)、color なら display_rgb
    """
    cov_f = cov_u8.astype(np.float32) * (1.0 / 255.0)
    if mono:
        r, g, b = 20.0, 22.0, 28.0
    else:
        r, g, b = float(display_rgb[0]), float(display_rgb[1]), float(display_rgb[2])
    h, w = cov_u8.shape
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[:, :, 0] = np.clip(255.0 - cov_f * (255.0 - r), 0.0, 255.0).astype(np.uint8)
    out[:, :, 1] = np.clip(255.0 - cov_f * (255.0 - g), 0.0, 255.0).astype(np.uint8)
    out[:, :, 2] = np.clip(255.0 - cov_f * (255.0 - b), 0.0, 255.0).astype(np.uint8)
    return out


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
