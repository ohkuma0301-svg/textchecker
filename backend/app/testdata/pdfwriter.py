"""テストデータ用 PDF ビルダー。

座標指定は「表示座標 mm（左上原点・y下向き、回転前）」。
各描画呼び出しは正解データ（truth）を返し、DocBuilder がまとめて JSON 出力する。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pikepdf

from .fonts import char_category, get_outliner

K = 25.4 / 72.0  # pt -> mm


@dataclass(frozen=True)
class CMYK:
    c: float = 0.0
    m: float = 0.0
    y: float = 0.0
    k: float = 0.0

    def inks(self) -> dict[str, float]:
        return {"Cyan": self.c, "Magenta": self.m, "Yellow": self.y, "Black": self.k}


@dataclass(frozen=True)
class Spot:
    name: str
    tint: float = 1.0
    alt: tuple[float, float, float, float] = (0.0, 0.5, 1.0, 0.0)

    def inks(self) -> dict[str, float]:
        return {self.name: self.tint}


@dataclass(frozen=True)
class DeviceN:
    """DeviceN 色（例: Cyan + 特色）。"""

    names: tuple[str, ...]
    tints: tuple[float, ...]
    alts: tuple[tuple[float, float, float, float], ...]

    def inks(self) -> dict[str, float]:
        return dict(zip(self.names, self.tints))


Color = CMYK | Spot | DeviceN


def _bbox_union(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


class PageBuilder:
    def __init__(self, doc: "DocBuilder", width_mm: float, height_mm: float, bleed_mm: float, rotate: int):
        self.doc = doc
        self.w_mm = width_mm
        self.h_mm = height_mm
        self.bleed = bleed_mm
        self.rotate = rotate
        self.w_pt = width_mm / K
        self.h_pt = height_mm / K
        self.ops: list[str] = []
        self.colorspaces: dict[str, Any] = {}
        self.properties: dict[str, Any] = {}
        self.fonts: dict[str, Any] = {}
        self.truth_objects: list[dict] = []
        self.truth_text: list[dict] = []
        self.live_text_count = 0
        self._layer: str | None = None
        self._cs_names: dict[Any, str] = {}

    # ----------------------------------------------------------- coords
    def pt(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        return x_mm / K, self.h_pt - y_mm / K

    def disp(self, u: float, v: float) -> tuple[float, float]:
        """回転前表示座標(mm) → 回転後の表示座標(mm)。解析器とは独立に計算する。"""
        if self.rotate == 0:
            return u, v
        if self.rotate == 90:
            return self.h_mm - v, u
        raise ValueError("generator supports rotate 0/90 only")

    def disp_bbox(self, b) -> list[float]:
        p0 = self.disp(b[0], b[1])
        p1 = self.disp(b[2], b[3])
        return [round(min(p0[0], p1[0]), 4), round(min(p0[1], p1[1]), 4),
                round(max(p0[0], p1[0]), 4), round(max(p0[1], p1[1]), 4)]

    def ptbbox_to_mm(self, b) -> list[float]:
        """PDF座標(pt) bbox → 回転前表示座標(mm)。"""
        x0, y0, x1, y1 = b
        return [x0 * K, (self.h_pt - y1) * K, x1 * K, (self.h_pt - y0) * K]

    # ----------------------------------------------------------- state
    def _cs_name(self, color: Color) -> str | None:
        if isinstance(color, CMYK):
            return None
        key = color.name if isinstance(color, Spot) else color.names
        if key in self._cs_names:
            return self._cs_names[key]
        name = f"CS{len(self._cs_names)}"
        self._cs_names[key] = name
        self.colorspaces[name] = self.doc.colorspace(color)
        return name

    def _fill_ops(self, color: Color) -> str:
        if isinstance(color, CMYK):
            return f"{color.c:g} {color.m:g} {color.y:g} {color.k:g} k"
        name = self._cs_name(color)
        if isinstance(color, Spot):
            return f"/{name} cs {color.tint:g} scn"
        return f"/{name} cs " + " ".join(f"{t:g}" for t in color.tints) + " scn"

    def _gs(self, overprint: bool) -> str:
        return "/GSop gs" if overprint else "/GSko gs"

    @contextmanager
    def layer(self, name: str):
        prop = self.doc.ocg(name)
        key = f"OC{list(self.doc.ocgs).index(name)}"
        self.properties[key] = prop
        self.ops.append(f"/OC /{key} BDC")
        prev = self._layer
        self._layer = name
        try:
            yield
        finally:
            self.ops.append("EMC")
            self._layer = prev

    # ----------------------------------------------------------- drawing
    def rect(self, x: float, y: float, w: float, h: float, color: Color, overprint: bool = False, label: str = "") -> dict:
        x0, y0 = self.pt(x, y + h)
        self.ops.append(f"q {self._gs(overprint)} {self._fill_ops(color)} {x0:.4f} {y0:.4f} {w / K:.4f} {h / K:.4f} re f Q")
        t = {
            "kind": "rect",
            "label": label,
            "bbox": self.disp_bbox([x, y, x + w, y + h]),
            "inks": {k: v for k, v in color.inks().items()},
            "overprint": overprint,
            "layer": self._layer,
        }
        self.truth_objects.append(t)
        return t

    def text_block(
        self,
        lines: list[str],
        x: float,
        y: float,
        size_pt: float,
        color: Color = CMYK(k=1.0),
        overprint: bool = False,
        direction: str = "h",
        font: str = "gothic",
        leading: float = 1.5,
        tracking_em: float = 0.0,
        label: str = "",
    ) -> dict:
        """テキストをアウトライン化して描画する。

        direction="h": (x, y) はブロック左上。
        direction="v": (x, y) はブロック右上（1列目が右端）。
        """
        ol = get_outliner(font)
        body: list[str] = []
        truth_lines = []
        size_mm = size_pt * K
        for li, text in enumerate(lines):
            chars = []
            line_bb = None
            if direction == "h":
                cur_x = x / K
                top_pt = self.h_pt - y / K - li * size_pt * leading
                baseline = top_pt - 0.88 * size_pt
            else:
                col_center_pt = x / K - size_pt / 2 - li * size_pt * leading
                cur_top = self.h_pt - y / K
            for ch in text:
                if direction == "h":
                    g = ol.outline(ch, size_pt, cur_x, baseline, vertical=False)
                    cur_x += g.advance_pt + tracking_em * size_pt
                else:
                    gname = ol.glyph_name(ch, True)
                    adv = (ol.hmtx[gname][0] * size_pt / ol.upem) if gname else size_pt
                    gx = col_center_pt - adv / 2
                    g = ol.outline(ch, size_pt, gx, cur_top - 0.88 * size_pt, vertical=True)
                    cur_top -= size_pt * (1 + tracking_em)
                if g.ops:
                    body.append(g.ops)
                cat = char_category(ch)
                if g.bbox_pt is None:
                    continue
                bb = self.ptbbox_to_mm(g.bbox_pt)
                line_bb = _bbox_union(line_bb, bb)
                chars.append({"char": ch, "category": cat, "bbox": self.disp_bbox(bb)})
            if line_bb is None:
                continue
            truth_lines.append({"text": text, "bbox": self.disp_bbox(line_bb), "chars": chars})
        self.ops.append(f"q {self._gs(overprint)} {self._fill_ops(color)}")
        # Illustrator のアウトライン文字と同様、1文字=1複合パスで塗る
        for b in body:
            self.ops.append(b + " f")
        self.ops.append("Q")
        block_bb = None
        for tl in truth_lines:
            block_bb = _bbox_union(block_bb, tl["bbox"])
        t = {
            "kind": "text",
            "label": label,
            "direction": direction if self.rotate == 0 else ("v" if direction == "h" else "h"),
            "font": font,
            "size_pt": size_pt,
            "size_mm": round(size_mm, 4),
            "cap_height_mm": round(ol.cap_height / ol.upem * size_mm, 4),
            "x_height_mm": round(ol.x_height / ol.upem * size_mm, 4),
            "bbox": block_bb,
            "lines": truth_lines,
            "inks": color.inks(),
            "overprint": overprint,
            "layer": self._layer,
        }
        self.truth_text.append(t)
        return t

    def live_text(self, x: float, y: float, text: str, size_pt: float = 10) -> None:
        """アウトライン化されていない文字（ASCII, Helvetica）。"""
        self.fonts["F1"] = self.doc.helvetica()
        px, py = self.pt(x, y)
        esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        self.ops.append(f"q 0 0 0 1 k BT /F1 {size_pt:g} Tf 1 0 0 1 {px:.4f} {py - size_pt:.4f} Tm ({esc}) Tj ET Q")
        self.live_text_count += 1

    # ----------------------------------------------------------- finish
    def build(self) -> pikepdf.Dictionary:
        pdf = self.doc.pdf
        b = self.bleed / K
        res = pikepdf.Dictionary(
            ExtGState=pikepdf.Dictionary(
                GSop=pikepdf.Dictionary(Type=pikepdf.Name.ExtGState, OP=True, op=True, OPM=1),
                GSko=pikepdf.Dictionary(Type=pikepdf.Name.ExtGState, OP=False, op=False, OPM=1),
            )
        )
        if self.colorspaces:
            res.ColorSpace = pikepdf.Dictionary({"/" + k: v for k, v in self.colorspaces.items()})
        if self.properties:
            res.Properties = pikepdf.Dictionary({"/" + k: v for k, v in self.properties.items()})
        if self.fonts:
            res.Font = pikepdf.Dictionary({"/" + k: v for k, v in self.fonts.items()})
        content = pdf.make_stream("\n".join(self.ops).encode("latin-1"))
        trim_margin = 10 / K  # MediaBox はトンボ領域込み
        page = pikepdf.Dictionary(
            Type=pikepdf.Name.Page,
            MediaBox=[0, 0, self.w_pt, self.h_pt],
            TrimBox=[trim_margin, trim_margin, self.w_pt - trim_margin, self.h_pt - trim_margin],
            BleedBox=[trim_margin - b, trim_margin - b, self.w_pt - trim_margin + b, self.h_pt - trim_margin + b],
            Resources=res,
            Contents=content,
        )
        if self.rotate:
            page.Rotate = self.rotate
        return page

    def truth(self) -> dict:
        dw, dh = (self.w_mm, self.h_mm) if self.rotate in (0, 180) else (self.h_mm, self.w_mm)
        return {
            "width_mm": round(dw, 4),
            "height_mm": round(dh, 4),
            "rotate": self.rotate,
            "objects": self.truth_objects,
            "text_blocks": self.truth_text,
            "live_text_count": self.live_text_count,
        }


class DocBuilder:
    def __init__(self) -> None:
        self.pdf = pikepdf.new()
        self.pages: list[PageBuilder] = []
        self.ocgs: dict[str, Any] = {}
        self._cs_cache: dict[Any, Any] = {}
        self._helv = None
        self.extra_truth: dict[str, Any] = {}

    def new_page(self, width_mm: float, height_mm: float, bleed_mm: float = 3.0, rotate: int = 0) -> PageBuilder:
        p = PageBuilder(self, width_mm, height_mm, bleed_mm, rotate)
        self.pages.append(p)
        return p

    def ocg(self, name: str):
        if name not in self.ocgs:
            self.ocgs[name] = self.pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.OCG, Name=pikepdf.String(name)))
        return self.ocgs[name]

    def helvetica(self):
        if self._helv is None:
            self._helv = self.pdf.make_indirect(
                pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica)
            )
        return self._helv

    def colorspace(self, color: Color):
        if isinstance(color, Spot):
            key = color.name
            if key not in self._cs_cache:
                fn = pikepdf.Dictionary(FunctionType=2, Domain=[0, 1], C0=[0, 0, 0, 0], C1=list(color.alt), N=1)
                self._cs_cache[key] = self.pdf.make_indirect(
                    pikepdf.Array([pikepdf.Name.Separation, pikepdf.Name("/" + color.name), pikepdf.Name.DeviceCMYK, fn])
                )
            return self._cs_cache[key]
        if isinstance(color, DeviceN):
            key = color.names
            if key not in self._cs_cache:
                n = len(color.names)
                # tint transform: CMYK = sum(t_i * alt_i) を Type4 関数で表現
                ps = []
                for ch in range(4):
                    # 既に積んだ出力 ch 個 + 途中和 (i>=1 のとき 1 個) を考慮して入力位置を求める
                    terms = []
                    for i in range(n):
                        coef = color.alts[i][ch]
                        idx = (n - 1 - i) + ch + (1 if i > 0 else 0)
                        terms.append(f"{idx} index {coef:g} mul" + (" add" if i > 0 else ""))
                    ps.append(" ".join(terms))
                # 単純化のため入力を保持したまま4出力を積み、最後に入力を捨てる
                prog = "{ " + " ".join(ps) + f" {4 + n} 4 roll " + " ".join(["pop"] * n) + " }"
                fn = self.pdf.make_stream(prog.encode("latin-1"))
                fn.FunctionType = 4
                fn.Domain = [0, 1] * n
                fn.Range = [0, 1] * 4
                colorants = pikepdf.Dictionary()
                for i, nm in enumerate(color.names):
                    if nm in ("Cyan", "Magenta", "Yellow", "Black"):
                        continue
                    colorants["/" + nm] = self.colorspace(Spot(nm, 1.0, color.alts[i]))
                attrs = pikepdf.Dictionary(Subtype=pikepdf.Name.NChannel, Colorants=colorants)
                self._cs_cache[key] = self.pdf.make_indirect(
                    pikepdf.Array(
                        [pikepdf.Name.DeviceN, pikepdf.Array([pikepdf.Name("/" + nm) for nm in color.names]),
                         pikepdf.Name.DeviceCMYK, fn, attrs]
                    )
                )
            return self._cs_cache[key]
        raise TypeError(color)

    def save(self, path: Path, *, producer: str = "textchecker testdata", creator: str = "textchecker",
             page_hook=None, root_hook=None) -> dict:
        for p in self.pages:
            page_dict = p.build()
            if page_hook:
                page_hook(self.pdf, page_dict)
            self.pdf.pages.append(pikepdf.Page(page_dict))
        if self.ocgs:
            ocgs = pikepdf.Array(list(self.ocgs.values()))
            self.pdf.Root.OCProperties = pikepdf.Dictionary(
                OCGs=ocgs, D=pikepdf.Dictionary(Order=ocgs, ON=ocgs, OFF=pikepdf.Array())
            )
        if root_hook:
            root_hook(self.pdf)
        self.pdf.docinfo["/Producer"] = producer
        self.pdf.docinfo["/Creator"] = creator
        path.parent.mkdir(parents=True, exist_ok=True)
        self.pdf.save(path)
        inks = {"Cyan", "Magenta", "Yellow", "Black"}
        spots = set()
        for p in self.pages:
            for o in p.truth_objects + p.truth_text:
                for n in o["inks"]:
                    if n not in inks:
                        spots.add(n)
        return {
            "file": path.name,
            "pages": [p.truth() for p in self.pages],
            "spot_inks": sorted(spots),
            "layers": list(self.ocgs),
            **self.extra_truth,
        }
