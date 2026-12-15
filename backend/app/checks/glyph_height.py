"""チェック①: 行・列単位の字高判定（mm）。

- 横組みは行、縦組みは列単位でグルーピングし、基準字高を算出
- 和文は漢字高さ、欧文は大文字高さ（キャップハイト）、和欧混植は最も厳しい（小さい）方を採用
- 小文字のみの欧文行は判定対象外とし、「要目視 (REVIEW)」として出力
- 閾値は NG / 要注意 の2段階（mm 単位で画面から変更可能）
"""

from __future__ import annotations

from ..model import DocumentModel, Finding
from ..text_layout import TextLine, extract_text_lines
from .base import CheckContext, CheckPlugin, ParamSpec

SCRIPT_LABEL = {
    "cjk": "和文（漢字高さ基準）",
    "latin": "欧文（大文字高さ基準）",
    "mixed": "和欧混植（厳しい方を採用）",
    "latin_lower_only": "欧文（小文字のみ）",
    "unknown": "不明",
}


class GlyphHeightCheck(CheckPlugin):
    id = "glyph_height"
    name = "① 行・列単位の字高判定"
    category = "glyph_height"
    color = "#e53935"
    description = "和文は漢字高さ、欧文は大文字高さ（キャップハイト）で行・列単位に判定"
    implemented = True
    phase = 1
    param_specs = (
        ParamSpec("ng_mm", "NG 閾値（未満）", "mm", default=1.5, min_value=0.2, max_value=20.0, step=0.1),
        ParamSpec("warn_mm", "要注意 閾値（未満）", "mm", default=1.8, min_value=0.2, max_value=20.0, step=0.1),
    )

    def run(self, doc: DocumentModel, ctx: CheckContext) -> list[Finding]:
        ng_mm = float(ctx.params.get("ng_mm", 1.5))
        warn_mm = float(ctx.params.get("warn_mm", 1.8))
        if warn_mm < ng_mm:
            warn_mm = ng_mm

        lines: list[TextLine] = ctx.shared.get("text_lines")
        if lines is None:
            lines = extract_text_lines(doc)
            ctx.shared["text_lines"] = lines

        findings: list[Finding] = []
        for line in lines:
            dir_label = "横組み行" if line.direction == "h" else "縦組み列"
            obj_ids = [oid for g in line.glyphs for oid in g.object_ids]

            if line.is_lower_only or line.script == "latin_lower_only":
                findings.append(
                    Finding(
                        check_id=self.id,
                        category=self.category,
                        severity="REVIEW",
                        page=line.page,
                        bbox=line.bbox,
                        title=f"小文字のみの欧文{dir_label}（要目視）",
                        reason="大文字を含まない欧文行のため自動判定の対象外です。目視で文字サイズを確認してください。",
                        measured=None,
                        threshold=ng_mm,
                        unit="mm",
                        related_object_ids=obj_ids,
                        extra={
                            "direction": line.direction,
                            "script": line.script,
                            "glyph_count": len(line.glyphs),
                        },
                    )
                )
                continue

            if line.measured_height_mm is None:
                continue

            h = line.measured_height_mm
            script_desc = SCRIPT_LABEL.get(line.script, line.script)
            if h < ng_mm:
                findings.append(
                    Finding(
                        check_id=self.id,
                        category=self.category,
                        severity="NG",
                        page=line.page,
                        bbox=line.bbox,
                        title=f"字高不足（{h:.2f}mm < {ng_mm:.2f}mm）",
                        reason=f"{dir_label}・{script_desc}の基準字高が NG 閾値 {ng_mm:.2f}mm を下回っています。",
                        measured=round(h, 3),
                        threshold=ng_mm,
                        unit="mm",
                        related_object_ids=obj_ids,
                        extra={
                            "direction": line.direction,
                            "script": line.script,
                            "cjk_height_mm": line.cjk_height_mm,
                            "latin_cap_height_mm": line.latin_cap_height_mm,
                            "glyph_count": len(line.glyphs),
                        },
                    )
                )
            elif h < warn_mm:
                findings.append(
                    Finding(
                        check_id=self.id,
                        category=self.category,
                        severity="WARN",
                        page=line.page,
                        bbox=line.bbox,
                        title=f"字高要注意（{h:.2f}mm < {warn_mm:.2f}mm）",
                        reason=f"{dir_label}・{script_desc}の基準字高が要注意閾値 {warn_mm:.2f}mm を下回っています。",
                        measured=round(h, 3),
                        threshold=warn_mm,
                        unit="mm",
                        related_object_ids=obj_ids,
                        extra={
                            "direction": line.direction,
                            "script": line.script,
                            "cjk_height_mm": line.cjk_height_mm,
                            "latin_cap_height_mm": line.latin_cap_height_mm,
                            "glyph_count": len(line.glyphs),
                        },
                    )
                )
        return findings
