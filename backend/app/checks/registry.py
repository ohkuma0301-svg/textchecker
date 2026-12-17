"""チェックプラグインの登録レジストリ。

登録チェック:
1. stroke_gap: 線幅・白抜き部分の計測判定（mm）
2. dakuten_punct: 半濁点・句読点・濁点の異常検出
3. manuscript_diff: 元原稿とのテキスト照合
"""

from __future__ import annotations

import threading

from ..model import DocumentModel, Finding
from .base import CheckContext, CheckPlugin
from .dakuten_punct import DakutenPunctCheck
from .manuscript_diff import ManuscriptDiffCheck
from .stroke_gap import StrokeGapCheck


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
    ) -> list[Finding]:
        shared: dict = {}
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
            )
            ctx.check_cancelled()
            for f in plugin.run(doc, ctx):
                f.id = f"{cid}-{seq}"
                seq += 1
                findings.append(f)
        return findings


def build_default_registry() -> CheckRegistry:
    reg = CheckRegistry()
    reg.register(StrokeGapCheck())
    reg.register(DakutenPunctCheck())
    reg.register(ManuscriptDiffCheck())
    return reg
