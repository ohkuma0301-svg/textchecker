"""チェックプラグインの共通インターフェース。

将来の塗り足し・抜型チェック等も同じ CheckPlugin を継承し、
DocumentModel -> list[Finding] の形で追加できる。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import threading
from typing import Any, Callable

from ..model import DocumentModel, Finding


class CheckCancelled(Exception):
    """ユーザー操作により検査がキャンセルされたときに送出する例外。"""


@dataclass(frozen=True)
class ParamSpec:
    key: str
    label: str
    unit: str = "mm"
    default: float = 0.0
    min_value: float = 0.0
    max_value: float = 100.0
    step: float = 0.05


@dataclass
class CheckContext:
    """チェック実行時の共有コンテキスト（パラメータ・原稿テキスト・キャンセル通知等）。"""

    params: dict[str, Any] = field(default_factory=dict)
    manuscript_text: str = ""
    shared: dict[str, Any] = field(default_factory=dict)
    cancel_event: threading.Event | None = None
    progress_cb: Callable[[int, int, int, str], None] | None = None

    def check_cancelled(self) -> None:
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise CheckCancelled()

    def report_progress(self, percent: int, done: int = 0, total: int = 0, stage: str = "") -> None:
        if self.progress_cb is not None:
            try:
                self.progress_cb(max(0, min(100, int(percent))), int(done), int(total), stage)
            except Exception:  # noqa: BLE001
                pass


class CheckPlugin(ABC):
    id: str
    name: str
    category: str
    color: str  # UI の枠色 (hex)
    description: str
    implemented: bool = False
    phase: int = 0
    param_specs: tuple[ParamSpec, ...] = ()

    @abstractmethod
    def run(self, doc: DocumentModel, ctx: CheckContext) -> list[Finding]:
        ...

    def metadata(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "color": self.color,
            "description": self.description,
            "implemented": self.implemented,
            "phase": self.phase,
            "params": [
                {
                    "key": p.key,
                    "label": p.label,
                    "unit": p.unit,
                    "default": p.default,
                    "min": p.min_value,
                    "max": p.max_value,
                    "step": p.step,
                }
                for p in self.param_specs
            ],
        }
