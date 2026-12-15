"""チェック②: 横棒・記号の分類と別閾値判定（mm）。

- 横棒・縦棒（「一」「ー」「—」「-」等）および小記号（句読点「、」「。」・中黒・ピリオド・コロン等）を
  字高判定から分離し、記号専用の最小径閾値（NG / 要注意）で判定する。
- 基準内の横棒・記号も INFO として分類結果を出力し、UI 上のグレー枠オーバーレイ（ON/OFF切替可）で確認できる。
"""

from __future__ import annotations

from ..model import DocumentModel, Finding
from ..text_layout import GlyphCandidate, TextLine, extract_text_lines
from .base import CheckContext, CheckPlugin, ParamSpec

SUBTYPE_LABEL = {
    "bar": "横棒・縦棒",
    "punctuation": "句読点・小記号",
    "colon_like": "コロン・記号",
    "bracket": "括弧類",
    "other_symbol": "記号",
}


def _symbol_metric_mm(g: GlyphCandidate) -> tuple[float, str]:
    """記号種別に応じた代表サイズ（mm）と計測項目名を返す。"""
    if g.symbol_subtype == "bar":
        # 横棒・縦棒の太さ（線幅）は Phase 3（線幅チェック）で計測するため、
        # 記号サイズとしては長さ（長辺）を評価する
        return float(max(g.width, g.height)), "長さ"
    if g.symbol_subtype == "colon_like":
        # コロン・セミコロンは点の幅（短辺）が潰れやすいため短辺を評価
        return float(min(g.width, g.height)), "点径"
    # 句読点・中黒・ピリオド等は外接最大径
    return float(max(g.width, g.height)), "最大径"


class SymbolClassCheck(CheckPlugin):
    id = "symbol_class"
    name = "② 横棒・記号の分類と別閾値"
    category = "symbol_class"
    color = "#757575"
    description = "句読点・記号・横棒を分類し、記号専用の最小径閾値で判定"
    implemented = True
    phase = 2
    param_specs = (
        ParamSpec("ng_mm", "記号 NG 最小径（未満）", "mm", default=0.3, min_value=0.05, max_value=5.0, step=0.05),
        ParamSpec("warn_mm", "記号 要注意 最小径（未満）", "mm", default=0.4, min_value=0.05, max_value=5.0, step=0.05),
    )

    def run(self, doc: DocumentModel, ctx: CheckContext) -> list[Finding]:
        ng_mm = float(ctx.params.get("ng_mm", 0.3))
        warn_mm = float(ctx.params.get("warn_mm", 0.4))
        if warn_mm < ng_mm:
            warn_mm = ng_mm

        lines: list[TextLine] = ctx.shared.get("text_lines")
        if lines is None:
            lines = extract_text_lines(doc)
            ctx.shared["text_lines"] = lines

        findings: list[Finding] = []
        for line in lines:
            for g in line.glyphs:
                if not (g.is_bar or g.is_small_symbol or g.script in ("bar", "symbol")):
                    continue
                subtype = g.symbol_subtype or ("bar" if g.is_bar else "other_symbol")
                label = SUBTYPE_LABEL.get(subtype, "記号")
                metric, metric_name = _symbol_metric_mm(g)

                if metric < ng_mm:
                    severity = "NG"
                    title = f"{label}サイズ不足（{metric:.2f}mm < {ng_mm:.2f}mm）"
                    reason = f"{label}の{metric_name}が記号 NG 閾値 {ng_mm:.2f}mm を下回っています。"
                    threshold = ng_mm
                elif metric < warn_mm:
                    severity = "WARN"
                    title = f"{label}サイズ要注意（{metric:.2f}mm < {warn_mm:.2f}mm）"
                    reason = f"{label}の{metric_name}が記号要注意閾値 {warn_mm:.2f}mm を下回っています。"
                    threshold = warn_mm
                else:
                    severity = "INFO"
                    title = f"{label}（基準内 {metric:.2f}mm）"
                    reason = f"字高判定から分離された{label}です（{metric_name} {metric:.2f}mm ≧ {warn_mm:.2f}mm）。"
                    threshold = ng_mm

                findings.append(
                    Finding(
                        check_id=self.id,
                        category=self.category,
                        severity=severity,
                        page=g.page,
                        bbox=g.bbox,
                        title=title,
                        reason=reason,
                        measured=round(metric, 3),
                        threshold=threshold,
                        unit="mm",
                        related_object_ids=list(g.object_ids),
                        extra={
                            "subtype": subtype,
                            "width_mm": round(float(g.width), 3),
                            "height_mm": round(float(g.height), 3),
                            "line_id": line.id,
                        },
                    )
                )
        return findings
