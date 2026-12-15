"""チェックプラグインの登録レジストリ。

Phase 0 では6つのチェック定義（メタデータ・閾値パラメータ・色分け）を登録し、
Phase 1〜7 で順次実装を差し替える。
"""

from __future__ import annotations

from ..model import DocumentModel, Finding
from .base import CheckContext, CheckPlugin, ParamSpec
from .glyph_height import GlyphHeightCheck
from .manuscript_diff import ManuscriptDiffCheck
from .overprint_map import OverprintMapCheck
from .stroke_gap import StrokeGapCheck
from .symbol_class import SymbolClassCheck
from .typo_context import TypoContextCheck


class _PlaceholderCheck(CheckPlugin):
    implemented = False

    def __init__(
        self,
        *,
        check_id: str,
        name: str,
        category: str,
        color: str,
        description: str,
        phase: int,
        param_specs: tuple[ParamSpec, ...] = (),
    ) -> None:
        self.id = check_id
        self.name = name
        self.category = category
        self.color = color
        self.description = description
        self.phase = phase
        self.param_specs = param_specs

    def run(self, doc: DocumentModel, ctx: CheckContext) -> list[Finding]:
        return []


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
            )
            for f in plugin.run(doc, ctx):
                f.id = f"{cid}-{seq}"
                seq += 1
                findings.append(f)
        return findings


def build_default_registry() -> CheckRegistry:
    reg = CheckRegistry()
    reg.register(GlyphHeightCheck())
    reg.register(SymbolClassCheck())
    reg.register(StrokeGapCheck())
    reg.register(OverprintMapCheck())
    reg.register(TypoContextCheck())
    reg.register(ManuscriptDiffCheck())
    return reg
