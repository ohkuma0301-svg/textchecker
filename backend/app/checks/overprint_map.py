"""チェック④: ノセ（オーバープリント）状態の可視化。

- 仕様: 合否は判定せず（severity="INFO"）、文字と下層オブジェクト（背景・絵柄・画像等）が
  重なる箇所について「文字側がノセかノックアウトか」「文字の版」「下にある版」を可視化する。
- 描画順（order）を考慮し、文字より下に描画されている非文字オブジェクトとの重なりを判定する。
"""

from __future__ import annotations

from shapely.geometry import Polygon, box

from ..model import BBox, DocumentModel, Finding, PathObj
from ..text_layout import GlyphCandidate, TextLine, extract_text_lines
from .base import CheckContext, CheckPlugin


def _bbox_intersects(a: BBox, b: BBox) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _bbox_union(a: BBox, b: BBox) -> BBox:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _obj_polygon(obj: PathObj):
    if obj.kind != "path" or not obj.rings:
        return box(*obj.bbox)
    outer = obj.rings[0]
    if len(outer) < 3:
        return box(*obj.bbox)
    try:
        holes = [r for r in obj.rings[1:] if len(r) >= 3]
        poly = Polygon(outer, holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly if not poly.is_empty else box(*obj.bbox)
    except Exception:  # noqa: BLE001
        return box(*obj.bbox)


def _format_inks(inks: dict[str, float]) -> str:
    nonzero = [(k, v) for k, v in inks.items() if v > 0.005]
    if not nonzero:
        return "白（インキ0%）"
    parts = []
    short = {"Cyan": "C", "Magenta": "M", "Yellow": "Y", "Black": "K"}
    for k, v in nonzero:
        parts.append(f"{short.get(k, k)}{int(round(v * 100))}%")
    return " ".join(parts)


class OverprintMapCheck(CheckPlugin):
    id = "overprint_map"
    name = "④ ノセ（オーバープリント）可視化"
    category = "overprint_map"
    color = "#8e24aa"
    description = "文字と背景の重なり箇所のノセ／ノックアウト状態を色分け表示（合否判定なし）"
    implemented = True
    phase = 4

    def run(self, doc: DocumentModel, ctx: CheckContext) -> list[Finding]:
        lines: list[TextLine] = ctx.shared.get("text_lines")
        if lines is None:
            lines = extract_text_lines(doc)
            ctx.shared["text_lines"] = lines

        findings: list[Finding] = []
        for page in doc.pages:
            page_lines = [ln for ln in lines if ln.page == page.index]
            if not page_lines:
                continue

            # 文字候補に属するオブジェクト ID 集合
            text_obj_ids = {oid for ln in page_lines for g in ln.glyphs for oid in g.object_ids}
            omap = {o.id: o for o in page.objects}

            # 下層候補: 文字以外の描画オブジェクト（色が付いているもの、または画像・シェーディング）
            bg_objs: list[tuple[PathObj, object, dict[str, float]]] = []
            for o in page.objects:
                if o.id in text_obj_ids:
                    continue
                paint = o.fill or o.stroke
                if o.kind == "path":
                    if paint is None:
                        continue
                    nonzero_inks = {k: v for k, v in paint.inks.items() if v > 0.005}
                    if not nonzero_inks and not paint.unresolved:
                        continue
                    bg_objs.append((o, _obj_polygon(o), nonzero_inks))
                else:
                    inks = {n: 1.0 for n in o.image_inks}
                    bg_objs.append((o, box(*o.bbox), inks))

            if not bg_objs:
                continue

            for line in page_lines:
                # 行内の文字を「(overprint, opm, 文字インキ表記, 下地版の集合)」でグルーピング
                buckets: dict[
                    tuple[bool, int, str, tuple[str, ...]],
                    list[tuple[GlyphCandidate, dict[str, float]]],
                ] = {}

                for g in line.glyphs:
                    g_objs = [omap[oid] for oid in g.object_ids if oid in omap]
                    if not g_objs:
                        continue
                    rep = g_objs[0]
                    paint = rep.fill or rep.stroke
                    if paint is None:
                        continue

                    g_box = box(*g.bbox)
                    min_text_order = min(o.order for o in g_objs)

                    under_inks: set[str] = set()
                    has_under = False
                    for bg, bg_poly, bg_inks in bg_objs:
                        if bg.order >= min_text_order:
                            continue
                        if not _bbox_intersects(g.bbox, bg.bbox):
                            continue
                        if bg_poly.intersects(g_box):
                            has_under = True
                            under_inks.update(bg_inks.keys())

                    if not has_under:
                        continue

                    text_inks_str = _format_inks(paint.inks)
                    under_tuple = tuple(sorted(under_inks))
                    key = (bool(paint.overprint), int(paint.opm), text_inks_str, under_tuple)
                    buckets.setdefault(key, []).append((g, dict(paint.inks)))

                for (is_op, opm, text_inks_str, under_tuple), items in buckets.items():
                    bb = items[0][0].bbox
                    obj_ids: list[int] = []
                    for g, _ in items:
                        bb = _bbox_union(bb, g.bbox)
                        obj_ids.extend(g.object_ids)

                    state = "overprint" if is_op else "knockout"
                    state_ja = "ノセ（オーバープリント）" if is_op else "ノックアウト（白抜き）"
                    under_str = " / ".join(under_tuple) if under_tuple else "画像・未解決色"

                    findings.append(
                        Finding(
                            check_id=self.id,
                            category=self.category,
                            severity="INFO",
                            page=page.index,
                            bbox=bb,
                            title=f"{state_ja}｜文字: {text_inks_str}",
                            reason=f"下地（{under_str}）の上に {text_inks_str} の文字が「{state_ja}」（OPM={opm}）で配置されています。",
                            measured=None,
                            threshold=None,
                            unit=None,
                            related_object_ids=obj_ids,
                            extra={
                                "state": state,
                                "overprint": is_op,
                                "opm": opm,
                                "text_inks": items[0][1],
                                "text_inks_label": text_inks_str,
                                "under_inks": list(under_tuple),
                                "glyph_count": len(items),
                                "line_id": line.id,
                            },
                        )
                    )
        return findings
