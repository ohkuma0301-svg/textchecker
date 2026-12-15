"""共通データモデル（DocumentModel）。

すべてのチェックはこのモデルを入力として受け取り、Finding のリストを返す。
座標系は「表示座標（mm）」で統一する:
  - 原点: MediaBox の左上
  - x: 右方向が正, y: 下方向が正
  - 単位: mm
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

PT_TO_MM = 25.4 / 72.0

BBox = tuple[float, float, float, float]  # (x0, y0, x1, y1) in mm, y-down

PROCESS_INKS = ("Cyan", "Magenta", "Yellow", "Black")


@dataclass
class InkInfo:
    """版（インキ）の情報。"""

    name: str
    kind: Literal["process", "spot"]
    # 画面表示用の近似色 (sRGB 0-255)
    display_rgb: tuple[int, int, int]


@dataclass
class Paint:
    """塗り／線の色指定（版ごとの網%に解決済み）。"""

    colorspace: str  # DeviceCMYK / DeviceGray / DeviceRGB / Separation / DeviceN / Pattern / Lab / Indexed / Unknown
    components: tuple[float, ...]
    # 版名 -> 網% (0.0-1.0)。DeviceCMYK の 0 成分も明示的に含む（OPM判定のため）
    inks: dict[str, float]
    overprint: bool = False
    opm: int = 0
    # DeviceRGB 等、版に直接解決できない色
    unresolved: bool = False

    def painted_inks(self) -> dict[str, float]:
        """実際に版へ描画される成分（ノセ時に 0 成分が透過するかを考慮）。

        PDF仕様: overprint=true かつ DeviceCMYK かつ OPM=1 の場合、0 の成分は描画されない。
        Separation / DeviceN の場合、ノセ時は指定された colorant 以外の版は描画されない。
        ノックアウト時はすべての版が描画される（指定外の版は 0 で塗りつぶし＝白抜き）。
        """
        if not self.overprint:
            return dict(self.inks)
        if self.colorspace == "DeviceCMYK" and self.opm == 1:
            return {k: v for k, v in self.inks.items() if v > 0}
        return dict(self.inks)


@dataclass
class PathObj:
    """ページ上の描画オブジェクト（パス・画像・シェーディング）。"""

    id: int
    page: int
    kind: Literal["path", "image", "shading"]
    order: int
    bbox: BBox
    # パス形状: 閉じたサブパスを平坦化した点列（mm, 表示座標）
    rings: list[np.ndarray] = field(default_factory=list)
    closed: list[bool] = field(default_factory=list)
    fill: Paint | None = None
    stroke: Paint | None = None
    stroke_width_mm: float = 0.0
    fill_rule: Literal["nonzero", "evenodd"] = "nonzero"
    layer: str | None = None
    clip_bbox: BBox | None = None
    # 画像・シェーディングの場合、関与する版
    image_inks: list[str] = field(default_factory=list)


@dataclass
class LiveTextSpan:
    """アウトライン化されていないライブテキスト（検出のみ。判定には使わない）。"""

    page: int
    bbox: BBox
    text: str
    font: str


@dataclass
class Layer:
    name: str
    visible: bool = True


@dataclass
class Page:
    index: int
    width_mm: float
    height_mm: float
    # 各種ボックス（表示座標 mm）
    media_box: BBox
    trim_box: BBox | None
    bleed_box: BBox | None
    rotate: int
    objects: list[PathObj] = field(default_factory=list)
    live_text: list[LiveTextSpan] = field(default_factory=list)


@dataclass
class Alert:
    """解析時の警告・案内（UI でアラート表示）。"""

    level: Literal["error", "warning", "info"]
    code: str
    message: str


@dataclass
class DocumentModel:
    source_name: str
    source_format: Literal["pdf", "ai", "esko_pdf"]
    producer: str | None
    pages: list[Page] = field(default_factory=list)
    inks: dict[str, InkInfo] = field(default_factory=dict)
    layers: list[Layer] = field(default_factory=list)
    alerts: list[Alert] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "source_name": self.source_name,
            "source_format": self.source_format,
            "producer": self.producer,
            "pages": [
                {
                    "index": p.index,
                    "width_mm": round(p.width_mm, 3),
                    "height_mm": round(p.height_mm, 3),
                    "trim_box": p.trim_box,
                    "bleed_box": p.bleed_box,
                    "object_count": len(p.objects),
                    "live_text_count": len(p.live_text),
                }
                for p in self.pages
            ],
            "inks": [
                {"name": i.name, "kind": i.kind, "display_rgb": list(i.display_rgb)}
                for i in self.inks.values()
            ],
            "layers": [{"name": l.name, "visible": l.visible} for l in self.layers],
            "alerts": [{"level": a.level, "code": a.code, "message": a.message} for a in self.alerts],
        }
