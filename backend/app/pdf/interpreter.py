"""PDF コンテンツストリーム解析器。

pikepdf でストリームをトークン化し、グラフィックス状態（CTM・色・ノセ属性・レイヤー）を
追跡しながらパス／画像／シェーディングを PathObj として抽出する。

アウトライン化済みデータが前提のため、テキスト描画演算子（Tj 等）の形状は扱わない
（ライブテキストの検出は PyMuPDF 側で行う）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import pikepdf

from ..model import PT_TO_MM, BBox, Paint, PathObj
from .colorspace import DEVICE, ColorSpace, ColorSpaceResolver, name_str

Matrix = tuple[float, float, float, float, float, float]
IDENTITY: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

# 曲線平坦化の許容誤差（mm）。線幅 0.01mm オーダーの計測に耐える精度
FLATTEN_TOL_MM = 0.002


def mat_mul(m1: Matrix, m2: Matrix) -> Matrix:
    """m1 を適用した後に m2 を適用する行列。"""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
        e1 * a2 + f1 * c2 + e2,
        e1 * b2 + f1 * d2 + f2,
    )


def apply(m: Matrix, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


def display_matrix(media: tuple[float, float, float, float], rotate: int) -> Matrix:
    """PDF ユーザー空間(pt) → 表示座標(mm, 左上原点, y 下向き)。"""
    x0, y0, x1, y1 = media
    k = PT_TO_MM
    r = rotate % 360
    if r == 0:
        return (k, 0.0, 0.0, -k, -x0 * k, y1 * k)
    if r == 90:
        return (0.0, k, k, 0.0, -y0 * k, -x0 * k)
    if r == 180:
        return (-k, 0.0, 0.0, k, x1 * k, -y0 * k)
    if r == 270:
        return (0.0, -k, -k, 0.0, y1 * k, x1 * k)
    raise ValueError(f"unsupported rotate {rotate}")


def bbox_union(a: BBox | None, b: BBox | None) -> BBox | None:
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def bbox_intersect(a: BBox | None, b: BBox | None) -> BBox | None:
    if a is None:
        return b
    if b is None:
        return a
    r = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    if r[0] > r[2] or r[1] > r[3]:
        return (r[0], r[1], r[0], r[1])
    return r


@dataclass
class GState:
    ctm: Matrix = IDENTITY
    fill_cs: ColorSpace = field(default_factory=lambda: DEVICE["/DeviceGray"])
    fill: tuple[float, ...] = (0.0,)
    fill_pattern: object | None = None
    stroke_cs: ColorSpace = field(default_factory=lambda: DEVICE["/DeviceGray"])
    stroke: tuple[float, ...] = (0.0,)
    stroke_pattern: object | None = None
    line_width: float = 1.0
    op_stroke: bool = False
    op_fill: bool = False
    opm: int = 0
    clip: BBox | None = None
    soft_mask: bool = False


@dataclass
class ExtractResult:
    objects: list[PathObj]
    spot_display: dict[str, tuple[int, int, int]]
    used_inks: set[str]
    used_layers: set[str]
    uses_transparency: bool
    unresolved_color_count: int


class ContentInterpreter:
    def __init__(self, page_index: int, page: pikepdf.Page, resolver: ColorSpaceResolver):
        self.page_index = page_index
        self.page = page
        self.resolver = resolver
        media = [float(v) for v in page.obj.get("/MediaBox", [0, 0, 595, 842])]
        rotate = int(page.obj.get("/Rotate", 0))
        self.base = display_matrix((media[0], media[1], media[2], media[3]), rotate)
        self.objects: list[PathObj] = []
        self.spot_display: dict[str, tuple[int, int, int]] = {}
        self.used_inks: set[str] = set()
        self.used_layers: set[str] = set()
        self.uses_transparency = False
        self.unresolved = 0
        self._order = 0
        self._form_depth = 0

    # ------------------------------------------------------------------ API
    def run(self) -> ExtractResult:
        gs = GState(ctm=self.base)
        resources = self.page.obj.get("/Resources", pikepdf.Dictionary())
        self._exec(self.page.obj, resources, gs, [])
        return ExtractResult(
            self.objects,
            self.spot_display,
            self.used_inks,
            self.used_layers,
            self.uses_transparency,
            self.unresolved,
        )

    # -------------------------------------------------------------- helpers
    def _note_cs(self, cs: ColorSpace) -> None:
        self.spot_display.update(cs.spot_display)

    def _paint(self, cs: ColorSpace, comps, pattern, overprint: bool, opm: int, resources) -> Paint:
        if cs.family == "Pattern":
            inks: dict[str, float] = {}
            if pattern is not None:
                inks = self._pattern_inks(pattern, resources)
            return Paint("Pattern", tuple(comps), inks, overprint, opm, unresolved=not inks)
        inks, unresolved = cs.to_inks(tuple(comps))
        if unresolved:
            self.unresolved += 1
        return Paint(cs.family, tuple(comps), inks, overprint, opm, unresolved)

    def _pattern_inks(self, pattern_name, resources) -> dict[str, float]:
        try:
            pats = resources.get("/Pattern")
            pat = pats[pattern_name] if pats is not None else None
            if pat is None:
                return {}
            sh = pat.get("/Shading")
            if sh is not None:
                cs = self.resolver.resolve(sh.get("/ColorSpace"), resources)
                self._note_cs(cs)
                return {n: 1.0 for n in cs.colorants if n != "None"}
        except Exception:  # noqa: BLE001
            pass
        return {}

    def _flatten_cubic(self, p0, p1, p2, p3) -> list[tuple[float, float]]:
        p = np.array([p0, p1, p2, p3], dtype=float)
        d1 = np.linalg.norm(p[0] - 2 * p[1] + p[2])
        d2 = np.linalg.norm(p[1] - 2 * p[2] + p[3])
        m = max(d1, d2)
        n = int(math.ceil(math.sqrt(0.75 * m / FLATTEN_TOL_MM))) if m > 0 else 1
        n = max(1, min(n, 256))
        t = np.linspace(0.0, 1.0, n + 1)[1:, None]
        mt = 1 - t
        pts = mt**3 * p[0] + 3 * mt**2 * t * p[1] + 3 * mt * t**2 * p[2] + t**3 * p[3]
        return [tuple(q) for q in pts]

    # ----------------------------------------------------------- execution
    def _exec(self, stream_owner, resources, gs: GState, oc_stack: list[str | None]) -> None:
        try:
            instructions = pikepdf.parse_content_stream(stream_owner)
        except Exception:  # noqa: BLE001
            return
        stack: list[GState] = []
        subpaths: list[list[tuple[float, float]]] = []
        closed: list[bool] = []
        current: list[tuple[float, float]] | None = None
        cur_pt_user = (0.0, 0.0)
        start_pt_user = (0.0, 0.0)
        pending_clip = False

        def tp(x, y):
            return apply(gs.ctm, x, y)

        def begin(x, y):
            nonlocal current, cur_pt_user, start_pt_user
            if current is not None and len(current) > 0:
                subpaths.append(current)
                closed.append(False)
            current = [tp(x, y)]
            cur_pt_user = (x, y)
            start_pt_user = (x, y)

        def close_current():
            nonlocal current, cur_pt_user
            if current is not None and len(current) > 0:
                subpaths.append(current)
                closed.append(True)
            current = None
            cur_pt_user = start_pt_user

        def finish_path():
            nonlocal current
            if current is not None and len(current) > 0:
                subpaths.append(current)
                closed.append(False)
            current = None

        def layer() -> str | None:
            for n in reversed(oc_stack):
                if n is not None:
                    return n
            return None

        def emit(fill: bool, stroke: bool, evenodd: bool, close: bool) -> None:
            nonlocal subpaths, closed, pending_clip
            if close:
                close_current()
            else:
                finish_path()
            rings = [np.asarray(sp, dtype=float) for sp in subpaths if len(sp) > 0]
            if rings and (fill or stroke):
                allpts = np.vstack(rings)
                x0, y0 = allpts.min(axis=0)
                x1, y1 = allpts.max(axis=0)
                scale = math.sqrt(abs(gs.ctm[0] * gs.ctm[3] - gs.ctm[1] * gs.ctm[2]))
                lw = gs.line_width * scale if stroke else 0.0
                if lw == 0 and stroke:
                    lw = 0.0  # ヘアライン
                bb = (x0 - lw / 2, y0 - lw / 2, x1 + lw / 2, y1 + lw / 2)
                lay = layer()
                if lay:
                    self.used_layers.add(lay)
                fp = (
                    self._paint(gs.fill_cs, gs.fill, gs.fill_pattern, gs.op_fill, gs.opm, resources)
                    if fill
                    else None
                )
                sp_ = (
                    self._paint(gs.stroke_cs, gs.stroke, gs.stroke_pattern, gs.op_stroke, gs.opm, resources)
                    if stroke
                    else None
                )
                for p in (fp, sp_):
                    if p is not None:
                        self.used_inks.update(k for k, v in p.inks.items() if v > 0)
                if gs.soft_mask:
                    self.uses_transparency = True
                self.objects.append(
                    PathObj(
                        id=len(self.objects),
                        page=self.page_index,
                        kind="path",
                        order=self._order,
                        bbox=bb,
                        rings=rings,
                        closed=[c for sp, c in zip(subpaths, closed) if len(sp) > 0],
                        fill=fp,
                        stroke=sp_,
                        stroke_width_mm=lw,
                        fill_rule="evenodd" if evenodd else "nonzero",
                        layer=lay,
                        clip_bbox=gs.clip,
                    )
                )
                self._order += 1
            if pending_clip and rings:
                allpts = np.vstack(rings)
                cb = (*allpts.min(axis=0), *allpts.max(axis=0))
                gs.clip = bbox_intersect(gs.clip, tuple(float(v) for v in cb))  # type: ignore[arg-type]
            pending_clip = False
            subpaths = []
            closed = []

        def emit_box(kind: str, bb: BBox, inks: list[str]) -> None:
            bb = bbox_intersect(bb, gs.clip) or bb
            lay = layer()
            if lay:
                self.used_layers.add(lay)
            self.used_inks.update(inks)
            if gs.soft_mask:
                self.uses_transparency = True
            self.objects.append(
                PathObj(
                    id=len(self.objects),
                    page=self.page_index,
                    kind=kind,  # type: ignore[arg-type]
                    order=self._order,
                    bbox=bb,
                    layer=lay,
                    clip_bbox=gs.clip,
                    image_inks=inks,
                    fill=Paint("Image", (), {n: 1.0 for n in inks}, gs.op_fill, gs.opm),
                )
            )
            self._order += 1

        def unit_square_bbox() -> BBox:
            pts = [tp(0, 0), tp(1, 0), tp(0, 1), tp(1, 1)]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            return (min(xs), min(ys), max(xs), max(ys))

        def image_inks(img_dict, is_mask: bool) -> list[str]:
            if is_mask:
                inks, _ = gs.fill_cs.to_inks(gs.fill)
                return [k for k, v in inks.items() if v > 0]
            csobj = img_dict.get("/ColorSpace") or img_dict.get("/CS")
            if csobj is None:
                return []
            cs = self.resolver.resolve(csobj, resources)
            self._note_cs(cs)
            if cs.family == "Indexed" and cs.base is not None:
                cs = cs.base
            return [n for n in cs.colorants if n != "None"]

        for operands, op in instructions:
            o = str(op)
            try:
                # --- graphics state
                if o == "q":
                    stack.append(replace(gs))
                elif o == "Q":
                    if stack:
                        gs = stack.pop()
                elif o == "cm":
                    m = tuple(float(v) for v in operands)
                    gs.ctm = mat_mul(m, gs.ctm)  # type: ignore[arg-type]
                elif o == "w":
                    gs.line_width = float(operands[0])
                elif o == "gs":
                    egs = resources.get("/ExtGState", {}).get(operands[0])
                    if egs is not None:
                        if "/OP" in egs:
                            gs.op_stroke = bool(egs["/OP"])
                            if "/op" not in egs:
                                gs.op_fill = gs.op_stroke
                        if "/op" in egs:
                            gs.op_fill = bool(egs["/op"])
                        if "/OPM" in egs:
                            gs.opm = int(egs["/OPM"])
                        sm = egs.get("/SMask")
                        if sm is not None and str(sm) != "/None":
                            gs.soft_mask = True
                        elif sm is not None:
                            gs.soft_mask = False
                        for key in ("/CA", "/ca"):
                            if key in egs and float(egs[key]) < 1.0:
                                self.uses_transparency = True
                        bm = egs.get("/BM")
                        if bm is not None and str(bm) not in ("/Normal", "/Compatible"):
                            self.uses_transparency = True
                # --- color
                elif o in ("CS", "cs"):
                    cs = self.resolver.resolve(operands[0], resources)
                    self._note_cs(cs)
                    if o == "CS":
                        gs.stroke_cs, gs.stroke, gs.stroke_pattern = cs, cs.initial(), None
                    else:
                        gs.fill_cs, gs.fill, gs.fill_pattern = cs, cs.initial(), None
                elif o in ("SC", "SCN", "sc", "scn"):
                    nums = tuple(float(v) for v in operands if not isinstance(v, pikepdf.Name))
                    names = [v for v in operands if isinstance(v, pikepdf.Name)]
                    if o in ("SC", "SCN"):
                        gs.stroke = nums
                        gs.stroke_pattern = names[0] if names else None
                    else:
                        gs.fill = nums
                        gs.fill_pattern = names[0] if names else None
                elif o in ("G", "g"):
                    cs = DEVICE["/DeviceGray"]
                    v = (float(operands[0]),)
                    if o == "G":
                        gs.stroke_cs, gs.stroke = cs, v
                    else:
                        gs.fill_cs, gs.fill = cs, v
                elif o in ("RG", "rg"):
                    cs = DEVICE["/DeviceRGB"]
                    v = tuple(float(x) for x in operands)
                    if o == "RG":
                        gs.stroke_cs, gs.stroke = cs, v
                    else:
                        gs.fill_cs, gs.fill = cs, v
                elif o in ("K", "k"):
                    cs = DEVICE["/DeviceCMYK"]
                    v = tuple(float(x) for x in operands)
                    if o == "K":
                        gs.stroke_cs, gs.stroke = cs, v
                    else:
                        gs.fill_cs, gs.fill = cs, v
                # --- path construction
                elif o == "m":
                    begin(float(operands[0]), float(operands[1]))
                elif o == "l":
                    x, y = float(operands[0]), float(operands[1])
                    if current is None:
                        begin(x, y)
                    else:
                        current.append(tp(x, y))
                        cur_pt_user = (x, y)
                elif o in ("c", "v", "y"):
                    vals = [float(v) for v in operands]
                    if current is None:
                        begin(*cur_pt_user)
                    p0 = tp(*cur_pt_user)
                    if o == "c":
                        u1, u2, u3 = (vals[0], vals[1]), (vals[2], vals[3]), (vals[4], vals[5])
                    elif o == "v":
                        u1, u2, u3 = cur_pt_user, (vals[0], vals[1]), (vals[2], vals[3])
                    else:
                        u1, u2, u3 = (vals[0], vals[1]), (vals[2], vals[3]), (vals[2], vals[3])
                    current.extend(self._flatten_cubic(p0, tp(*u1), tp(*u2), tp(*u3)))  # type: ignore[union-attr]
                    cur_pt_user = u3
                elif o == "h":
                    if current is not None:
                        close_current()
                elif o == "re":
                    x, y, w, h = (float(v) for v in operands)
                    finish_path()
                    subpaths.append([tp(x, y), tp(x + w, y), tp(x + w, y + h), tp(x, y + h)])
                    closed.append(True)
                    cur_pt_user = (x, y)
                    start_pt_user = (x, y)
                # --- painting
                elif o == "S":
                    emit(False, True, False, False)
                elif o == "s":
                    emit(False, True, False, True)
                elif o in ("f", "F"):
                    emit(True, False, False, False)
                elif o == "f*":
                    emit(True, False, True, False)
                elif o == "B":
                    emit(True, True, False, False)
                elif o == "B*":
                    emit(True, True, True, False)
                elif o == "b":
                    emit(True, True, False, True)
                elif o == "b*":
                    emit(True, True, True, True)
                elif o == "n":
                    emit(False, False, False, False)
                elif o in ("W", "W*"):
                    pending_clip = True
                # --- marked content (layers)
                elif o == "BDC":
                    tag = str(operands[0])
                    name = None
                    if tag == "/OC":
                        name = self._ocg_name(operands[1], resources)
                    oc_stack.append(name)
                elif o == "BMC":
                    oc_stack.append(None)
                elif o == "EMC":
                    if oc_stack:
                        oc_stack.pop()
                # --- xobjects
                elif o == "Do":
                    xobj = resources.get("/XObject", {}).get(operands[0])
                    if xobj is None:
                        continue
                    sub = str(xobj.get("/Subtype"))
                    if sub == "/Image":
                        is_mask = bool(xobj.get("/ImageMask", False))
                        oc_name = self._oc_of(xobj)
                        if oc_name:
                            oc_stack.append(oc_name)
                        emit_box("image", unit_square_bbox(), image_inks(xobj, is_mask))
                        if oc_name:
                            oc_stack.pop()
                    elif sub == "/Form" and self._form_depth < 32:
                        self._do_form(xobj, resources, gs, oc_stack)
                elif o == "INLINE IMAGE":
                    img = operands[0]
                    d = img.obj if hasattr(img, "obj") else pikepdf.Dictionary()
                    is_mask = bool(d.get("/ImageMask", d.get("/IM", False)))
                    emit_box("image", unit_square_bbox(), image_inks(d, is_mask))
                elif o == "sh":
                    shd = resources.get("/Shading", {}).get(operands[0])
                    inks: list[str] = []
                    if shd is not None:
                        cs = self.resolver.resolve(shd.get("/ColorSpace"), resources)
                        self._note_cs(cs)
                        inks = [n for n in cs.colorants if n != "None"]
                    emit_box("shading", gs.clip or (-1e6, -1e6, 1e6, 1e6), inks)
            except Exception:  # noqa: BLE001 - 1演算子の失敗で全体を止めない
                continue

    def _do_form(self, xobj, parent_resources, gs: GState, oc_stack) -> None:
        self._form_depth += 1
        try:
            sub_gs = replace(gs)
            m = tuple(float(v) for v in xobj.get("/Matrix", [1, 0, 0, 1, 0, 0]))
            sub_gs.ctm = mat_mul(m, gs.ctm)  # type: ignore[arg-type]
            bbox = xobj.get("/BBox")
            if bbox is not None:
                b = [float(v) for v in bbox]
                pts = [apply(sub_gs.ctm, b[0], b[1]), apply(sub_gs.ctm, b[2], b[1]),
                       apply(sub_gs.ctm, b[0], b[3]), apply(sub_gs.ctm, b[2], b[3])]
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                sub_gs.clip = bbox_intersect(gs.clip, (min(xs), min(ys), max(xs), max(ys)))
            if xobj.get("/Group") is not None:
                g = xobj["/Group"]
                if str(g.get("/S", "")) == "/Transparency":
                    # 透明グループ自体は合成結果に影響しない場合も多いが、注意として記録
                    pass
            own_res = xobj.get("/Resources")
            if own_res is None:
                res = parent_resources
            elif parent_resources is None:
                res = own_res
            else:
                # Form XObject が独自の /Resources を持つ場合も、親の /ColorSpace・/ExtGState 等を継承する
                merged = pikepdf.Dictionary()
                for sub_key in ("/ColorSpace", "/ExtGState", "/XObject", "/Pattern", "/Shading", "/Properties"):
                    p_sub = parent_resources.get(sub_key)
                    o_sub = own_res.get(sub_key)
                    if p_sub is not None and o_sub is not None:
                        d = pikepdf.Dictionary()
                        for k, v in p_sub.items():
                            d[k] = v
                        for k, v in o_sub.items():
                            d[k] = v
                        merged[sub_key] = d
                    elif o_sub is not None:
                        merged[sub_key] = o_sub
                    elif p_sub is not None:
                        merged[sub_key] = p_sub
                res = merged
            oc_name = self._oc_of(xobj)
            new_stack = list(oc_stack) + ([oc_name] if oc_name else [])
            self._exec(xobj, res, sub_gs, new_stack)
        finally:
            self._form_depth -= 1

    def _oc_of(self, xobj) -> str | None:
        oc = xobj.get("/OC")
        if oc is None:
            return None
        return self._ocg_dict_name(oc)

    def _ocg_name(self, prop, resources) -> str | None:
        if isinstance(prop, pikepdf.Name):
            props = resources.get("/Properties")
            if props is None or prop not in props:
                return None
            prop = props[prop]
        return self._ocg_dict_name(prop)

    @staticmethod
    def _ocg_dict_name(d) -> str | None:
        try:
            t = str(d.get("/Type", ""))
            if t == "/OCMD":
                ocgs = d.get("/OCGs")
                if isinstance(ocgs, pikepdf.Array):
                    ocgs = ocgs[0] if len(ocgs) else None
                d = ocgs
                if d is None:
                    return None
            n = d.get("/Name")
            if n is None:
                return None
            return str(n)
        except Exception:  # noqa: BLE001
            return None


__all__ = ["ContentInterpreter", "ExtractResult", "display_matrix", "name_str"]
