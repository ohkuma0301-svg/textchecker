"""チェック結果（指摘）のモデル。全チェック共通。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Severity = Literal["NG", "WARN", "REVIEW", "INFO"]


class Finding(BaseModel):
    """1件の指摘。

    measured / threshold は比較可能な数値（mm 等）を入れ、UI で差分表示に使う。
    """

    id: str = ""
    check_id: str
    category: str = Field(description="UI の色分け・レイヤー切替単位")
    severity: Severity
    page: int
    bbox: tuple[float, float, float, float] = Field(description="mm, 表示座標 (x0,y0,x1,y1)")
    title: str
    reason: str
    measured: float | None = None
    threshold: float | None = None
    unit: str | None = "mm"
    # ルーペで矢印を表示する注目点など (mm)
    focus_point: tuple[float, float] | None = None
    related_object_ids: list[int] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
