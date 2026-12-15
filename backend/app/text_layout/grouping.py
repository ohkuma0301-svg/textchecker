"""アウトライン化パスからの文字候補（GlyphCandidate）抽出と行・列グルーピング（TextLine）。

Phase 1〜6 の共通基盤として機能する:
- 背景矩形・帯・罫線・極大絵柄パスを除外し、文字らしいパスを抽出
- 偏旁や濁点・半濁点・i/j の点など近接パーツを 1 文字候補に統合
- 横組み（行）・縦組み（列）にグルーピング
- 各文字・行の和文／欧文／記号／横棒の形状推定（OCR なしでも単体動作、OCR あれば補正可能）
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..model import BBox, DocumentModel, Page, PathObj

GlyphScript = Literal["cjk", "latin", "symbol", "bar", "unknown"]
LineDirection = Literal["h", "v"]
LineScript = Literal["cjk", "latin", "mixed", "latin_lower_only", "unknown"]


@dataclass
class GlyphCandidate:
    """文字と推定されたパス群（1文字相当）。"""

    id: int
    page: int
    object_ids: list[int]
    bbox: BBox
    ink_signature: tuple[tuple[str, int], ...]
    ring_count: int
    vertex_count: int
    fill_area_ratio: float
    script: GlyphScript = "unknown"
    is_small_symbol: bool = False
    is_bar: bool = False
    symbol_subtype: Literal["bar", "punctuation", "colon_like", "bracket", "other_symbol"] | None = None
    # OCR 結果で後から補正された場合の文字
    ocr_char: str | None = None

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def cx(self) -> float:
        return (self.bbox[0] + self.bbox[2]) * 0.5

    @property
    def cy(self) -> float:
        return (self.bbox[1] + self.bbox[3]) * 0.5


@dataclass
class TextLine:
    """行（横組み）または列（縦組み）。"""

    id: int
    page: int
    direction: LineDirection
    glyphs: list[GlyphCandidate]
    bbox: BBox
    script: LineScript = "unknown"
    # 基準字高 (mm): 和文は漢字高さ、欧文は大文字高さ、混植は厳しい（小さい）方
    measured_height_mm: float | None = None
    cjk_height_mm: float | None = None
    latin_cap_height_mm: float | None = None
    is_lower_only: bool = False
    ocr_text: str | None = None


def _ink_sig(obj: PathObj) -> tuple[tuple[str, int], ...]:
    paint = obj.fill or obj.stroke
    if paint is None:
        return ()
    # 1% 単位で丸めて同一色判定
    return tuple(sorted((k, int(round(v * 100))) for k, v in paint.inks.items() if v > 0.005))


def _bbox_union(a: BBox, b: BBox) -> BBox:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _polygon_area(rings: list[np.ndarray]) -> float:
    total = 0.0
    for r in rings:
        if len(r) < 3:
            continue
        x = r[:, 0]
        y = r[:, 1]
        area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        total += area
    return total


def _is_rectangle_like(obj: PathObj) -> bool:
    """単純な 1 リング・4 頂点の塗りつぶし矩形かどうか。"""
    if len(obj.rings) != 1:
        return False
    pts = obj.rings[0]
    # 始点=終点の重複を除いて 4〜5 点
    n = len(pts)
    if n > 5:
        return False
    w = obj.bbox[2] - obj.bbox[0]
    h = obj.bbox[3] - obj.bbox[1]
    if w <= 0 or h <= 0:
        return False
    area = _polygon_area(obj.rings)
    return abs(area / (w * h) - 1.0) < 0.03


def _is_text_like_path(obj: PathObj, page: Page) -> bool:
    """背景・絵柄・罫線を除外し、文字パーツ候補のパスかを判定する。"""
    if obj.kind != "path" or not obj.rings:
        return False
    # 塗りなし・極細線のみは通常罫線や抜型（アウトライン文字は塗りがある）
    if obj.fill is None:
        return False
    w = obj.bbox[2] - obj.bbox[0]
    h = obj.bbox[3] - obj.bbox[1]
    if w < 0.05 or h < 0.05:
        return False
    # ページ幅・高さの大部分を占める巨大パスは背景・枠
    if w > page.width_mm * 0.45 or h > page.height_mm * 0.45:
        return False
    # 一般的なパッケージ文字サイズの上限（60mm 超は絵柄・帯扱い）
    if w > 60.0 or h > 60.0:
        return False
    # 大きい単純矩形は背景・帯・色面
    if _is_rectangle_like(obj):
        max_dim = max(w, h)
        min_dim = min(w, h)
        aspect = max_dim / min_dim if min_dim > 0 else 999.0
        # 縦横ともに 12mm 超の矩形は背景
        if w > 12.0 and h > 12.0:
            return False
        # ページ幅の 15% 超の細い罫線・帯
        if max_dim > 25.0 and aspect > 6.0:
            return False
        # 中規模の帯（例: 20mm x 8mm）
        if w * h > 80.0 and aspect < 8.0:
            return False
    return True


def _overlap_1d(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _merge_glyph_parts(objs: list[PathObj], page_index: int) -> list[GlyphCandidate]:
    """同一文字を構成する分離パーツ（i の点、濁点、：、＝、！など）を 1 文字候補に統合する。"""
    raw: list[GlyphCandidate] = []
    for idx, obj in enumerate(objs):
        w = obj.bbox[2] - obj.bbox[0]
        h = obj.bbox[3] - obj.bbox[1]
        area = _polygon_area(obj.rings)
        ratio = min(1.0, area / (w * h)) if (w * h) > 0 else 0.0
        verts = sum(len(r) for r in obj.rings)
        raw.append(
            GlyphCandidate(
                id=idx,
                page=page_index,
                object_ids=[obj.id],
                bbox=obj.bbox,
                ink_signature=_ink_sig(obj),
                ring_count=len(obj.rings),
                vertex_count=verts,
                fill_area_ratio=ratio,
            )
        )

    if len(raw) <= 1:
        return raw

    # Union-Find で「明らかに同一文字のパーツ」だけを結合する
    parent = list(range(len(raw)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    # x0 でソートして近傍だけ探索（O(N log N) 的に高速化）
    order = sorted(range(len(raw)), key=lambda i: raw[i].bbox[0])
    for pos_a, i in enumerate(order):
        a = raw[i]
        max_dim_a = max(a.width, a.height)
        for pos_b in range(pos_a + 1, len(order)):
            j = order[pos_b]
            b = raw[j]
            if b.bbox[0] - a.bbox[2] > max(max_dim_a, 2.0) * 0.4:
                break
            if a.ink_signature != b.ink_signature:
                continue
            ov_x = _overlap_1d(a.bbox[0], a.bbox[2], b.bbox[0], b.bbox[2])
            ov_y = _overlap_1d(a.bbox[1], a.bbox[3], b.bbox[1], b.bbox[3])
            min_w = min(a.width, b.width)
            min_h = min(a.height, b.height)
            # 1) バウンディングボックスが実質的に重なっている（包含・交差）
            if ov_x > 0 and ov_y > 0:
                if (ov_x / min_w > 0.35 and ov_y / min_h > 0.35):
                    union(i, j)
                    continue
            # 2) 上下に並んだパーツ（i, j の点、！、？、：、；、＝）
            #    縦組みの「漢字＋句読点（、。）」を誤結合しないよう、大きい側のパーツが細身（w/h < 0.75）
            #    かつ水平方向におおむね中央揃えの場合のみ統合する
            gap_y = max(0.0, max(a.bbox[1] - b.bbox[3], b.bbox[1] - a.bbox[3]))
            if min_w > 0 and ov_x / min_w >= 0.55 and gap_y <= max(a.height, b.height) * 0.55:
                u = _bbox_union(a.bbox, b.bbox)
                uw, uh = u[2] - u[0], u[3] - u[1]
                larger = a if a.height >= b.height else b
                smaller_h = min(a.height, b.height)
                larger_h = max(a.height, b.height)
                larger_narrow = (larger.width / max(larger.height, 1e-6)) < 0.75
                centered_x = abs(a.cx - b.cx) <= max(a.width, b.width) * 0.35
                if centered_x and (
                    (larger_narrow and smaller_h < larger_h * 0.45)
                    or (uh <= uw * 2.2 and smaller_h < 1.2 and larger_narrow)
                ):
                    union(i, j)
                    continue

    groups: dict[int, list[GlyphCandidate]] = {}
    for i, g in enumerate(raw):
        groups.setdefault(find(i), []).append(g)

    merged: list[GlyphCandidate] = []
    for gid, items in enumerate(groups.values()):
        bb = items[0].bbox
        obj_ids: list[int] = []
        rings = 0
        verts = 0
        area_weighted = 0.0
        for it in items:
            bb = _bbox_union(bb, it.bbox)
            obj_ids.extend(it.object_ids)
            rings += it.ring_count
            verts += it.vertex_count
            area_weighted += it.fill_area_ratio * (it.width * it.height)
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        merged.append(
            GlyphCandidate(
                id=gid,
                page=page_index,
                object_ids=obj_ids,
                bbox=bb,
                ink_signature=items[0].ink_signature,
                ring_count=rings,
                vertex_count=verts,
                fill_area_ratio=min(1.0, area_weighted / (bw * bh)) if (bw * bh) > 0 else 0.0,
            )
        )
    return merged


def _classify_glyph_shapes(glyphs: list[GlyphCandidate]) -> None:
    """文字単体の形状から横棒・記号・和文/欧文の初期分類を行う。"""
    for g in glyphs:
        w, h = g.width, g.height
        aspect = w / h if h > 0 else 999.0
        # 横棒・縦棒（「一」「ー」「—」「｜」など）
        if aspect >= 2.6 or aspect <= 0.22:
            # ただし欧文の I / l / 1 は細い縦棒だが、頂点数や行内比較で後補正する
            if aspect >= 2.6:
                g.is_bar = True
                g.script = "bar"
                continue
        # 初期は複雑さ・縦横比で推定
        if g.ring_count >= 3 or g.vertex_count >= 45:
            g.script = "cjk"
        elif 0.80 <= aspect <= 1.25 and g.vertex_count >= 24:
            g.script = "cjk"
        elif aspect < 0.78 and g.ring_count <= 2:
            g.script = "latin"
        else:
            g.script = "unknown"


def _group_into_lines(glyphs: list[GlyphCandidate], page_index: int) -> list[TextLine]:
    """近接する文字候補を行（横組み）または列（縦組み）にグルーピングする。"""
    if not glyphs:
        return []

    n = len(glyphs)
    # 各文字の「代表スケール」
    scales = [max(g.width, g.height) for g in glyphs]

    # 横方向・縦方向の隣接ペアを構築し、どちらの方向性が強いかを連結成分ごとに決定する
    h_adj: list[list[int]] = [[] for _ in range(n)]
    v_adj: list[list[int]] = [[] for _ in range(n)]

    for i in range(n):
        a = glyphs[i]
        sa = scales[i]
        for j in range(i + 1, n):
            b = glyphs[j]
            if a.ink_signature != b.ink_signature:
                continue
            sb = scales[j]
            ref = max(sa, sb)
            # スケール差が大きすぎるものは別行（ただし句読点・横棒・ハイフンは高さが小さいので許容）
            min_h = min(a.height, b.height)
            max_h = max(a.height, b.height)
            small_involved = (
                min(sa, sb) < ref * 0.45
                or min_h < max_h * 0.45
                or a.is_bar
                or b.is_bar
            )

            # 横隣接チェック
            gap_x = max(0.0, max(a.bbox[0] - b.bbox[2], b.bbox[0] - a.bbox[2]))
            ov_y = _overlap_1d(a.bbox[1], a.bbox[3], b.bbox[1], b.bbox[3])
            # ベースライン揃え（小文字・句読点・大文字）も考慮
            y_close = (
                (min_h > 0 and ov_y / min_h >= 0.30)
                or abs(a.bbox[3] - b.bbox[3]) <= ref * 0.35
                or abs(a.cy - b.cy) <= ref * 0.45
            )
            max_gap_x = ref * (1.35 if not small_involved else 1.25)
            # 極端に背が違う通常文字（タイトルと本文など）は結合しない
            height_ratio = max_h / max(min_h, 1e-6)
            if gap_x <= max_gap_x and y_close and (small_involved or height_ratio <= 2.0):
                # 縦方向にズレすぎていないこと（別行の真下を誤結合しない）
                if abs(a.cy - b.cy) <= ref * 0.65:
                    h_adj[i].append(j)
                    h_adj[j].append(i)

            # 縦隣接チェック（縦組み用）
            gap_y = max(0.0, max(a.bbox[1] - b.bbox[3], b.bbox[1] - a.bbox[3]))
            ov_x = _overlap_1d(a.bbox[0], a.bbox[2], b.bbox[0], b.bbox[2])
            min_w = min(a.width, b.width)
            max_w = max(a.width, b.width)
            v_small_involved = small_involved or (min_w < max_w * 0.45)
            x_close = (min_w > 0 and ov_x / min_w >= 0.45) or abs(a.cx - b.cx) <= ref * 0.45
            max_gap_y = ref * (0.85 if not v_small_involved else 1.05)
            width_ratio = max_w / max(min_w, 1e-6)
            if gap_y <= max_gap_y and x_close and (v_small_involved or width_ratio <= 1.8):
                if abs(a.cx - b.cx) <= ref * 0.50:
                    v_adj[i].append(j)
                    v_adj[j].append(i)

    # 各文字が横組みか縦組みかを判定:
    # 横方向リンクがある文字は横優先（横組みの複数行は行間 < 文字幅の場合に縦リンクも生え得るため、
    # 行方向を明確に分離する）
    is_vertical_node = [False] * n
    for i in range(n):
        if len(v_adj[i]) > 0 and len(h_adj[i]) == 0:
            is_vertical_node[i] = True

    # 縦組みの連結成分を抽出
    visited = [False] * n
    lines: list[TextLine] = []

    def bfs(start: int, adj: list[list[int]], allowed: list[bool]) -> list[int]:
        comp = [start]
        visited[start] = True
        head = 0
        while head < len(comp):
            u = comp[head]
            head += 1
            for w in adj[u]:
                if not visited[w] and allowed[w]:
                    visited[w] = True
                    comp.append(w)
        return comp

    # まず縦組み成分
    for i in range(n):
        if is_vertical_node[i] and not visited[i]:
            comp = bfs(i, v_adj, is_vertical_node)
            if len(comp) >= 2:
                comp.sort(key=lambda idx: glyphs[idx].bbox[1])
                gs = [glyphs[idx] for idx in comp]
                bb = gs[0].bbox
                for g in gs[1:]:
                    bb = _bbox_union(bb, g.bbox)
                lines.append(TextLine(id=len(lines), page=page_index, direction="v", glyphs=gs, bbox=bb))
            else:
                # 孤立点は横組み側へ戻す
                visited[i] = False

    # 残りを横組み成分として抽出
    horiz_allowed = [not v for v in visited]
    for i in range(n):
        if not visited[i]:
            comp = bfs(i, h_adj, horiz_allowed)
            # 横方向に極端に離れすぎたり、2行がブリッジで繋がった場合は y 中心で再分割
            sub_comps = _split_by_y_bands(comp, glyphs)
            for sc in sub_comps:
                sc.sort(key=lambda idx: glyphs[idx].bbox[0])
                gs = [glyphs[idx] for idx in sc]
                bb = gs[0].bbox
                for g in gs[1:]:
                    bb = _bbox_union(bb, g.bbox)
                lines.append(TextLine(id=len(lines), page=page_index, direction="h", glyphs=gs, bbox=bb))

    # 読み順（上から下、左から右）にソートして ID を振り直す
    lines.sort(key=lambda ln: (round(ln.bbox[1], 1), round(ln.bbox[0], 1)))
    for idx, ln in enumerate(lines):
        ln.id = idx
    return lines


def _split_by_y_bands(comp: list[int], glyphs: list[GlyphCandidate]) -> list[list[int]]:
    """ブリッジで複数行が誤結合された場合に y 中心のギャップで再分割する。"""
    if len(comp) <= 2:
        return [comp]
    hs = sorted(glyphs[i].height for i in comp)
    med_h = hs[len(hs) // 2]
    if med_h <= 0:
        return [comp]
    by_y = sorted(comp, key=lambda i: glyphs[i].cy)
    bands: list[list[int]] = [[by_y[0]]]
    for idx in by_y[1:]:
        prev_band = bands[-1]
        prev_cy = sum(glyphs[k].cy for k in prev_band) / len(prev_band)
        if abs(glyphs[idx].cy - prev_cy) > med_h * 0.85:
            bands.append([idx])
        else:
            prev_band.append(idx)
    return bands


def _analyze_line_metrics(line: TextLine) -> None:
    """行・列内の文字種（和文／欧文／混植／小文字のみ）と基準字高（mm）を算出する。"""
    gs = line.glyphs
    if not gs:
        return

    # 行内の代表スケール（上位 75% の高さ）を使って小記号（句読点・ピリオド等）をマーク
    heights = sorted(g.height for g in gs)
    p75_h = heights[min(len(heights) - 1, int(len(heights) * 0.75))]
    widths = sorted(g.width for g in gs)
    p75_w = widths[min(len(widths) - 1, int(len(widths) * 0.75))]

    body_glyphs: list[GlyphCandidate] = []
    for g in gs:
        # 1) 縦横棒の判定（横組みでは横棒、縦組みでは縦棒: 一・ー・—・―・- など）
        if line.direction == "h" and g.width / max(g.height, 1e-6) >= 2.5:
            g.is_bar = True
            g.script = "bar"
            g.symbol_subtype = "bar"
            continue
        if line.direction == "v" and g.height / max(g.width, 1e-6) >= 2.5:
            g.is_bar = True
            g.script = "bar"
            g.symbol_subtype = "bar"
            continue
        # 2) 小記号（句読点「、」「。」、中黒「・」、ピリオド「.」、カンマ「,」等）
        if g.height < p75_h * 0.50 and g.width < p75_w * 0.65:
            g.is_small_symbol = True
            g.script = "symbol"
            g.symbol_subtype = "punctuation"
            continue
        # 3) コロン・セミコロン類（複数リングで幅が極端に狭く、高さも行の8割未満）
        if (
            line.direction == "h"
            and g.ring_count == 2
            and g.width < p75_w * 0.35
            and g.height < p75_h * 0.80
            and g.fill_area_ratio < 0.60
        ):
            g.is_small_symbol = True
            g.script = "symbol"
            g.symbol_subtype = "colon_like"
            continue
        body_glyphs.append(g)

    if not body_glyphs:
        line.script = "unknown"
        # 横棒・小記号だけの孤立要素は字高判定（チェック①）の対象外（チェック②で判定）
        line.measured_height_mm = None
        return

    # 1) OCR 結果が既に入っていればそれを最優先で使う
    has_ocr = any(g.ocr_char for g in body_glyphs)
    if has_ocr:
        _analyze_line_with_ocr(line, body_glyphs)
        return

    # 2) 形状特徴による和文 / 欧文 / 混植 / 小文字のみ欧文 の判定
    cjk_glyphs: list[GlyphCandidate] = []
    latin_glyphs: list[GlyphCandidate] = []

    for g in body_glyphs:
        aspect = g.width / max(g.height, 1e-6)
        # 漢字・全角かな: ほぼ正方形で、輪郭リング数が多い（3以上）か、または正方形に近い中空/複雑形状
        # ※曲線平坦化で欧文 o/e/p も頂点数は多くなるため、aspect < 0.78 & ring_count <= 2 は欧文優先
        is_cjk_shape = (
            (g.ring_count >= 3 and aspect >= 0.72)
            or (0.85 <= aspect <= 1.25 and g.ring_count >= 2 and g.fill_area_ratio < 0.85)
        )
        # 欧文・数字: 縦長（aspect < 0.78）かつリング数3以下（B, 8 も含む）
        is_latin_shape = (
            (aspect < 0.78 and g.ring_count <= 3)
            or (aspect >= 0.78 and g.ring_count == 1 and g.fill_area_ratio < 0.55)
        )
        if is_cjk_shape and not is_latin_shape:
            g.script = "cjk"
            cjk_glyphs.append(g)
        elif is_latin_shape:
            g.script = "latin"
            latin_glyphs.append(g)
        else:
            g.script = "unknown"

    # 連続する欧文区間（長さ2以上）を特定
    # 和文行内の「：」「（」「）」「し」「て」「い」等の全角文字を誤って欧文区間にしないよう、
    # 半角ピッチ（隣接中心距離 <= p75_h * 0.85）のペアを含む区間のみを欧文区間とみなす
    latin_run_indices: set[int] = set()
    i = 0
    while i < len(body_glyphs):
        if body_glyphs[i].script == "latin":
            j = i
            while j < len(body_glyphs) and body_glyphs[j].script == "latin":
                j += 1
            if j - i >= 2:
                # 隣接する文字間のピッチ（スペース相当の広い空きは除く）を確認
                pitches = [
                    body_glyphs[k + 1].cx - body_glyphs[k].cx
                    for k in range(i, j - 1)
                    if (body_glyphs[k + 1].cx - body_glyphs[k].cx) < p75_h * 1.3
                ]
                if not pitches or min(pitches) <= p75_h * 0.85:
                    latin_run_indices.update(range(i, j))
            i = j
        else:
            i += 1

    if len(cjk_glyphs) >= 2 and not latin_run_indices:
        # 実質和文のみの行
        cjk_glyphs.extend(g for g in body_glyphs if g.script == "unknown")
        latin_glyphs = []
    elif len(cjk_glyphs) == 0 and len(latin_glyphs) >= 1:
        # 欧文のみの行（unknown の w, m 等も欧文側へ）
        latin_glyphs.extend(g for g in body_glyphs if g.script == "unknown")
    elif len(latin_glyphs) >= 3 and len(cjk_glyphs) <= 2 and all(g.ring_count <= 2 for g in cjk_glyphs):
        # ほぼ欧文行（幅広の小文字 o/e/a 等が 1〜2 個だけ cjk 候補に入った場合を欧文へ統合）
        latin_glyphs.extend(cjk_glyphs)
        latin_glyphs.extend(g for g in body_glyphs if g.script == "unknown")
        cjk_glyphs = []
    else:
        # 混植行: 欧文側は2文字以上の連続区間のみを採用（単発の記号・かなの混入を防ぐ）
        latin_glyphs = [body_glyphs[idx] for idx in sorted(latin_run_indices)]
        cjk_glyphs.extend(g for g in body_glyphs if g.script == "unknown")

    # 各文字種の基準字高を計算
    if cjk_glyphs:
        # 和文: 漢字の外接高さ（上位90パーセンタイルで、促音・かなより大きい漢字の高さを代表値とする）
        ch_vals = sorted(float(g.height) for g in cjk_glyphs)
        idx90 = min(len(ch_vals) - 1, int(math.floor((len(ch_vals) - 1) * 0.90)))
        line.cjk_height_mm = round(float(ch_vals[idx90]), 4)

    if latin_glyphs:
        latin_glyphs.sort(key=lambda g: g.bbox[0])
        # 小文字のみの欧文行かどうかの判定（横組みのみ対象）
        if not cjk_glyphs and line.direction == "h" and _is_latin_lowercase_only(line, latin_glyphs):
            line.script = "latin_lower_only"
            line.is_lower_only = True
            line.latin_cap_height_mm = None
            line.measured_height_mm = None
            return

        # 欧文: 大文字高さ（キャップハイト）＝上位90パーセンタイル
        lh_vals = sorted(float(v) for v in _cap_height_estimates(latin_glyphs))
        idx90 = min(len(lh_vals) - 1, int(math.floor((len(lh_vals) - 1) * 0.90)))
        line.latin_cap_height_mm = round(float(lh_vals[idx90]), 4)

    if cjk_glyphs and latin_glyphs:
        line.script = "mixed"
        # 仕様: 和欧混植の行は、行内で最も厳しい（小さい）結果を行の判定とする
        vals = [v for v in (line.cjk_height_mm, line.latin_cap_height_mm) if v is not None]
        line.measured_height_mm = min(vals) if vals else None
    elif cjk_glyphs:
        line.script = "cjk"
        line.measured_height_mm = line.cjk_height_mm
    elif latin_glyphs:
        line.script = "latin"
        line.measured_height_mm = line.latin_cap_height_mm


def _cap_height_estimates(latin_glyphs: list[GlyphCandidate]) -> list[float]:
    """ベースラインを推定し、ディセンダー分を除いた上端高さ（キャップハイト相当）を返す。"""
    bottoms = sorted(g.bbox[3] for g in latin_glyphs)
    # 多くの文字の下端が揃う位置がベースライン（中央値）
    baseline = bottoms[len(bottoms) // 2]
    est: list[float] = []
    for g in latin_glyphs:
        # ベースラインより大きく下に飛び出ているディセンダーはベースライン基準で測る
        if g.bbox[3] - baseline > g.height * 0.12:
            est.append(max(0.0, baseline - g.bbox[1]))
        else:
            est.append(g.height)
    return est


def _is_latin_lowercase_only(line: TextLine, latin_glyphs: list[GlyphCandidate]) -> bool:
    """欧文行が「小文字のみ」（例: www.example.co.jp, net wt）かを形状特徴から推定する。

    手がかり:
    1) ベースラインより下に飛び出すディセンダー文字（p, j, g, q, y）が存在する
       → かつディセンダー文字の上端（x-height）と、他の大部分の文字の上端が揃っている
       → かつアセンダー/大文字高さ（x-height の 1.25倍超）の文字が少ない（l, b, d 等は細い1本棒）
    2) または、ピリオド等の小記号を含み、大部分の文字が正方形〜横長寄り（小文字 x-height 比率）で
       頂点上端が低く揃っている（例: www.example.co.jp の 'l' は極細アセンダーのみ）
    """
    if len(latin_glyphs) < 3:
        return False

    bottoms = sorted(g.bbox[3] for g in latin_glyphs)
    baseline = bottoms[len(bottoms) // 2]
    med_h = sorted(g.height for g in latin_glyphs)[len(latin_glyphs) // 2]
    if med_h <= 0:
        return False

    # 1) ディセンダー検出（p, j, g, q, y など下端がベースラインより明確に下。丸文字のオーバーシュート1-2%と区別し 10% 以上）
    #    かつ「小文字のみの行」ではディセンダー文字の上端（x-height）が大多数（med_above）と揃う（>= 0.88）。
    #    大文字主体の行（例: "MATCHA COOKIES 120g"）では 'g' の上端は med_above（cap-height）より明確に低い（~0.74）ため除外される。
    above_heights = [max(0.0, baseline - g.bbox[1]) for g in latin_glyphs]
    med_above = sorted(above_heights)[len(above_heights) // 2]
    descenders = [
        g
        for g, ah in zip(latin_glyphs, above_heights)
        if (g.bbox[3] - baseline) > med_h * 0.10 and ah >= med_above * 0.88
    ]

    # 大文字候補: ベースライン上の高さが中央値の 1.22 倍以上
    tall_indices = [idx for idx, ah in enumerate(above_heights) if ah > med_above * 1.22]
    tall_wide = [
        latin_glyphs[idx]
        for idx in tall_indices
        if (latin_glyphs[idx].width / max(latin_glyphs[idx].height, 1e-6)) >= 0.35
    ]
    # 行頭文字が背が高い（大文字始まり）かどうか
    first_is_tall = 0 in tall_indices

    if descenders and len(tall_wide) == 0:
        return True

    # ディセンダーがあり、行頭が小文字（x-height）かつ背の高い文字（b,d,h,k,l 等のアセンダー）が少数派
    if descenders and not first_is_tall and len(tall_indices) <= len(latin_glyphs) * 0.35:
        return True

    # ディセンダーが無い小文字のみの行（例: "net wt" 等）
    tall_any = [g for g, ah in zip(latin_glyphs, above_heights) if ah > med_above * 1.20]
    if tall_any and len(tall_wide) == 0 and not first_is_tall and len(tall_any) <= len(latin_glyphs) * 0.45:
        return True

    return False


def _analyze_line_with_ocr(line: TextLine, body_glyphs: list[GlyphCandidate]) -> None:
    """OCR 結果（各文字の unicode）がある場合の厳密分類。"""
    cjk_h: list[float] = []
    upper_h: list[float] = []
    lower_count = 0
    for g in body_glyphs:
        ch = g.ocr_char or ""
        if not ch:
            continue
        cp = ord(ch[0])
        if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x3040 <= cp <= 0x30FF:
            g.script = "cjk"
            cjk_h.append(g.height)
        elif ch.isascii() and ch.isupper():
            g.script = "latin"
            upper_h.append(g.height)
        elif ch.isascii() and ch.isdigit():
            g.script = "latin"
            upper_h.append(g.height)
        elif ch.isascii() and ch.islower():
            g.script = "latin"
            lower_count += 1

    if cjk_h:
        cjk_h.sort()
        line.cjk_height_mm = round(cjk_h[int((len(cjk_h) - 1) * 0.90)], 4)
    if upper_h:
        upper_h.sort()
        line.latin_cap_height_mm = round(upper_h[int((len(upper_h) - 1) * 0.90)], 4)
    elif lower_count > 0 and not cjk_h:
        line.script = "latin_lower_only"
        line.is_lower_only = True
        line.measured_height_mm = None
        return

    if cjk_h and upper_h:
        line.script = "mixed"
        line.measured_height_mm = min(line.cjk_height_mm, line.latin_cap_height_mm)  # type: ignore[arg-type]
    elif cjk_h:
        line.script = "cjk"
        line.measured_height_mm = line.cjk_height_mm
    elif upper_h:
        line.script = "latin"
        line.measured_height_mm = line.latin_cap_height_mm


def extract_text_lines(doc: DocumentModel) -> list[TextLine]:
    """ドキュメント全ページから文字候補を抽出し、行・列にグルーピングして返す。"""
    all_lines: list[TextLine] = []
    for page in doc.pages:
        text_objs = [o for o in page.objects if _is_text_like_path(o, page)]
        glyphs = _merge_glyph_parts(text_objs, page.index)
        _classify_glyph_shapes(glyphs)
        lines = _group_into_lines(glyphs, page.index)
        for ln in lines:
            _analyze_line_metrics(ln)
        all_lines.extend(lines)
    return all_lines
