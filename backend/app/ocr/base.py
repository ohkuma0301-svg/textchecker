"""社内ローカル OCR 基盤の共通インターフェースとベクター行画像ラスタライザ。

画像は一切外部に送信せず、すべてローカル（CPU / ONNX Runtime）で認識する。
ベクター抽出済みの TextLine から「背景なし・白地黒文字・均一サイズ」の行画像を直接生成することで、
白抜き文字・特色・極小文字・縦組みでも高い認識精度を実現する。
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np

from ..model import DocumentModel, PathObj
from ..text_layout import TextLine

_SHIFT = 4
_MUL = 1 << _SHIFT


@dataclass
class OcrLineResult:
    line_id: int
    page: int
    text: str
    confidence: float
    bbox: tuple[float, float, float, float]


def render_line_image(
    line: TextLine,
    obj_map: dict[int, PathObj],
    target_height_px: int = 56,
    pad_px: int = 16,
) -> np.ndarray:
    """TextLine のベクターパスから、背景なしの鮮明な白地黒文字 RGB 画像を生成する。

    - 横組み（h）: そのままの相対配置で行全体をターゲット高さにスケーリングして描画。
    - 縦組み（v）: 各文字候補（上から下）を横並び（左から右）に再配置して描画することで、
      横書き特化の日本語 OCR モデルでも縦組みを高精度に認識できるようにする。
    """
    if line.direction == "v":
        return _render_vertical_as_horizontal(line, obj_map, target_height_px, pad_px)

    x0, y0, x1, y1 = line.bbox
    w_mm = max(x1 - x0, 0.1)
    h_mm = max(y1 - y0, 0.1)
    scale = target_height_px / h_mm
    w_px = int(math.ceil(w_mm * scale)) + pad_px * 2
    h_px = int(math.ceil(h_mm * scale)) + pad_px * 2

    canvas = np.full((h_px, w_px), 255, dtype=np.uint8)
    for g in line.glyphs:
        for oid in g.object_ids:
            obj = obj_map.get(oid)
            if obj is None:
                continue
            _draw_path(canvas, obj, x0, y0, scale, pad_px, pad_px)
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


def _render_vertical_as_horizontal(
    line: TextLine,
    obj_map: dict[int, PathObj],
    target_height_px: int,
    pad_px: int,
) -> np.ndarray:
    """縦組み列の各文字候補を左から右へ横並びに再配置して描画する。"""
    glyphs = line.glyphs
    if not glyphs:
        return np.full((target_height_px + pad_px * 2, target_height_px + pad_px * 2, 3), 255, dtype=np.uint8)

    cell_mm = max(max(g.width, g.height) for g in glyphs)
    scale = target_height_px / max(cell_mm, 0.1)
    step_px = int(math.ceil(cell_mm * scale * 1.12))
    w_px = step_px * len(glyphs) + pad_px * 2
    h_px = int(math.ceil(cell_mm * scale)) + pad_px * 2
    canvas = np.full((h_px, w_px), 255, dtype=np.uint8)

    for idx, g in enumerate(glyphs):
        gx0, gy0, gx1, gy1 = g.bbox
        gw = gx1 - gx0
        gh = gy1 - gy0
        # セル中央へ配置
        ox = pad_px + idx * step_px + int((step_px - gw * scale) * 0.5)
        oy = pad_px + int((cell_mm * scale - gh * scale) * 0.5)

        if g.is_bar and gh > gw * 2.0:
            # 縦棒「ー」を横棒に 90° 回転して描画
            bar_w = int(round(gh * scale))
            bar_h = max(2, int(round(gw * scale)))
            bx = pad_px + idx * step_px + int((step_px - bar_w) * 0.5)
            by = pad_px + int((cell_mm * scale - bar_h) * 0.5)
            cv2.rectangle(canvas, (bx, by), (bx + bar_w, by + bar_h), 0, -1)
            continue

        for oid in g.object_ids:
            obj = obj_map.get(oid)
            if obj is None:
                continue
            _draw_path(canvas, obj, gx0, gy0, scale, ox, oy)

    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


def _draw_path(
    canvas: np.ndarray,
    obj: PathObj,
    origin_x: float,
    origin_y: float,
    scale: float,
    offset_x: int,
    offset_y: int,
) -> None:
    polys = []
    for ring in obj.rings:
        if len(ring) < 2:
            continue
        pts = np.empty((len(ring), 2), dtype=np.int32)
        pts[:, 0] = np.rint(((ring[:, 0] - origin_x) * scale + offset_x) * _MUL).astype(np.int32)
        pts[:, 1] = np.rint(((ring[:, 1] - origin_y) * scale + offset_y) * _MUL).astype(np.int32)
        polys.append(pts)
    if not polys:
        return
    if obj.fill is not None:
        cv2.fillPoly(canvas, polys, 0, shift=_SHIFT)
    if obj.stroke is not None and obj.stroke_width_mm > 0:
        thick = max(1, int(round(obj.stroke_width_mm * scale)))
        cv2.polylines(canvas, polys, isClosed=False, color=0, thickness=thick, shift=_SHIFT)


class OcrAdapter(ABC):
    """OCR エンジンの抽象アダプタ（RapidOCR / NDLOCR 等を差し替え可能）。"""

    name: str = "base"

    @abstractmethod
    def recognize_line(self, image_bgr: np.ndarray) -> tuple[str, float]:
        """1行分の画像（BGR）から (認識テキスト, 信頼度 0.0-1.0) を返す。"""
        ...

    def recognize_document(self, doc: DocumentModel, lines: list[TextLine]) -> list[OcrLineResult]:
        obj_maps = [{o.id: o for o in p.objects} for p in doc.pages]
        results: list[OcrLineResult] = []
        for line in lines:
            img = render_line_image(line, obj_maps[line.page])
            text, conf = self.recognize_line(img)
            line.ocr_text = text
            results.append(
                OcrLineResult(
                    line_id=line.id,
                    page=line.page,
                    text=text,
                    confidence=conf,
                    bbox=line.bbox,
                )
            )
        return results
