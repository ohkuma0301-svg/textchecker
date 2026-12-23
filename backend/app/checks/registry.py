"""チェックプラグインの登録レジストリ。

登録チェック:
1. print_sim: 印刷結果シミュレーション判定（Before vs After 3基準比較）
"""

from __future__ import annotations

import threading
from typing import Callable

from ..model import DocumentModel, Finding
from .base import CheckContext, CheckPlugin
from .print_sim import PrintSimCheck


class CheckRegistry:
    def __init__(self) -> None:
        self._plugins: dict[str, CheckPlugin] = {}

    def register(self, plugin: CheckPlugin) -> None:
        self._plugins[plugin.id] = plugin

    def all(self) -> list[CheckPlugin]:
        return list(self._plugins.values())

    def get(self, check_id: str) -> CheckPlugin | None:
        return self._plugins.get(check_id)

    def run_selected(
        self,
        doc: DocumentModel,
        enabled_ids: list[str],
        params_by_check: dict[str, dict],
        manuscript_text: str = "",
        cancel_event: threading.Event | None = None,
        progress_cb: Callable[[int, int, int, str], None] | None = None,
        initial_shared: dict | None = None,
    ) -> list[Finding]:
        shared: dict = dict(initial_shared) if initial_shared else {}
        findings: list[Finding] = []
        seq = 1
        for cid in enabled_ids:
            plugin = self._plugins.get(cid)
            if plugin is None or not plugin.implemented:
                continue
            ctx = CheckContext(
                params=params_by_check.get(cid, {}),
                manuscript_text=manuscript_text,
                shared=shared,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
            )
            ctx.check_cancelled()
            for f in plugin.run(doc, ctx):
                f.id = f"{cid}-{seq}"
                seq += 1
                findings.append(f)
        return findings


def build_default_registry() -> CheckRegistry:
    reg = CheckRegistry()
    reg.register(PrintSimCheck())
    return reg
