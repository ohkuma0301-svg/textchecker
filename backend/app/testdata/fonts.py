"""テストデータ生成用: フォントからアウトライン化文字（PDFパス）を作る。"""

from __future__ import annotations

import os
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from fontTools.pens.basePen import BasePen
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont

# フォント候補（Windows / Docker(Linux) 両対応）
FONT_CANDIDATES = {
    "gothic": [
        os.environ.get("TC_FONT_GOTHIC", ""),
        r"C:\Windows\Fonts\BIZ-UDGothicR.ttc",
        r"C:\Windows\Fonts\msgothic.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    ],
    "mincho": [
        os.environ.get("TC_FONT_MINCHO", ""),
        r"C:\Windows\Fonts\msmincho.ttc",
        r"C:\Windows\Fonts\yumin.ttf",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/fonts-japanese-mincho.ttf",
    ],
}


def find_font(kind: str) -> Path:
    for c in FONT_CANDIDATES[kind]:
        if c and Path(c).exists():
            return Path(c)
    raise FileNotFoundError(f"{kind} フォントが見つかりません。環境変数 TC_FONT_{kind.upper()} で指定してください。")


class _PdfPathPen(BasePen):
    """グリフ輪郭を PDF パス演算子（絶対座標 pt）に変換する。"""

    def __init__(self, glyphset, scale: float, tx: float, ty: float):
        super().__init__(glyphset)
        self.s = scale
        self.tx = tx
        self.ty = ty
        self.ops: list[str] = []

    def _p(self, pt) -> str:
        return f"{self.tx + pt[0] * self.s:.4f} {self.ty + pt[1] * self.s:.4f}"

    def _moveTo(self, pt):
        self.ops.append(f"{self._p(pt)} m")

    def _lineTo(self, pt):
        self.ops.append(f"{self._p(pt)} l")

    def _curveToOne(self, p1, p2, p3):
        self.ops.append(f"{self._p(p1)} {self._p(p2)} {self._p(p3)} c")

    def _closePath(self):
        self.ops.append("h")


def char_category(ch: str) -> str:
    """正解データ用の文字種分類。"""
    if ch in "一ー‐－—―-─━ｰ":
        return "bar"
    cp = ord(ch)
    if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0xF900 <= cp <= 0xFAFF:
        return "kanji"
    if 0x3040 <= cp <= 0x309F:
        return "hiragana"
    if 0x30A0 <= cp <= 0x30FF:
        return "katakana"
    n = unicodedata.normalize("NFKC", ch)
    if n.isascii() and n.isalpha():
        return "latin_upper" if n.isupper() else "latin_lower"
    if n.isascii() and n.isdigit():
        return "digit"
    if ch.isspace():
        return "space"
    return "symbol"


@dataclass
class GlyphOutline:
    ops: str  # PDF パス演算子
    bbox_pt: tuple[float, float, float, float] | None  # (x0,y0,x1,y1) PDF座標
    advance_pt: float


class Outliner:
    def __init__(self, kind: str = "gothic", font_number: int = 0):
        self.path = find_font(kind)
        self.font = TTFont(self.path, fontNumber=font_number, lazy=True)
        self.upem = self.font["head"].unitsPerEm
        self.cmap = self.font.getBestCmap()
        self.glyphset = self.font.getGlyphSet()
        self.hmtx = self.font["hmtx"]
        self.vert_map = self._vert_map()
        os2 = self.font["OS/2"]
        self.cap_height = getattr(os2, "sCapHeight", 0) or int(self.upem * 0.7)
        self.x_height = getattr(os2, "sxHeight", 0) or int(self.upem * 0.5)

    def _vert_map(self) -> dict[str, str]:
        out: dict[str, str] = {}
        if "GSUB" not in self.font:
            return out
        gsub = self.font["GSUB"].table
        if not gsub.FeatureList:
            return out
        lookup_idx = set()
        for fr in gsub.FeatureList.FeatureRecord:
            if fr.FeatureTag in ("vert", "vrt2"):
                lookup_idx.update(fr.Feature.LookupListIndex)
        for i in lookup_idx:
            lk = gsub.LookupList.Lookup[i]
            for st in lk.SubTable:
                if lk.LookupType == 7:
                    st = st.ExtSubTable
                mapping = getattr(st, "mapping", None)
                if mapping:
                    out.update(mapping)
        return out

    def glyph_name(self, ch: str, vertical: bool) -> str | None:
        g = self.cmap.get(ord(ch))
        if g is None:
            return None
        if vertical:
            g = self.vert_map.get(g, g)
        return g

    def outline(self, ch: str, size_pt: float, x_pt: float, baseline_pt: float, vertical: bool = False) -> GlyphOutline:
        s = size_pt / self.upem
        g = self.glyph_name(ch, vertical)
        if g is None:
            return GlyphOutline("", None, size_pt)
        adv = self.hmtx[g][0] * s
        pen = _PdfPathPen(self.glyphset, s, x_pt, baseline_pt)
        self.glyphset[g].draw(pen)
        bp = BoundsPen(self.glyphset)
        self.glyphset[g].draw(bp)
        bb = None
        if bp.bounds is not None:
            x0, y0, x1, y1 = bp.bounds
            bb = (x_pt + x0 * s, baseline_pt + y0 * s, x_pt + x1 * s, baseline_pt + y1 * s)
        return GlyphOutline(" ".join(pen.ops), bb, adv)


@lru_cache(maxsize=4)
def get_outliner(kind: str = "gothic") -> Outliner:
    return Outliner(kind)
