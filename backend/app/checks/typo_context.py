"""チェック⑤: 文脈・内容の分析による誤字脱字判定。

- 社内ローカル OCR で抽出したテキストをブロック単位にまとめ、テキストのみを LLM（Gemini 等）へ送信
- 返却された指摘をブロック内の該当行（bbox）へマッピングして青枠表示する
- API キー未設定時はクラッシュせず、設定案内の INFO を返す
"""

from __future__ import annotations

from ..llm import GeminiProofreadProvider, ProofreadProvider
from ..model import DocumentModel, Finding
from ..ocr import OcrAdapter, get_default_ocr
from ..text_layout import TextLine, extract_text_lines
from .base import CheckContext, CheckPlugin
from .manuscript_diff import TextBlock, _group_lines_into_blocks, strip_whitespace


def _locate_issue_bbox(blk: TextBlock, wrong_text: str) -> tuple[tuple[float, float, float, float], list[int]]:
    """指摘語句 wrong_text が含まれる行を特定し、その行の bbox とオブジェクト ID 群を返す。"""
    key = strip_whitespace(wrong_text)
    if key:
        for ln in blk.lines:
            if key in strip_whitespace(ln.ocr_text or ""):
                return ln.bbox, [oid for g in ln.glyphs for oid in g.object_ids]
    return blk.bbox, [oid for ln in blk.lines for g in ln.glyphs for oid in g.object_ids]


class TypoContextCheck(CheckPlugin):
    id = "typo_context"
    name = "⑤ 文脈・内容による誤字脱字判定"
    category = "typo_context"
    color = "#1e88e5"
    description = "社内 OCR のテキストのみを Gemini API に送信して誤字脱字・変換ミスを検出"
    implemented = True
    phase = 7

    def __init__(
        self,
        provider: ProofreadProvider | None = None,
        ocr_adapter: OcrAdapter | None = None,
    ) -> None:
        self._provider = provider
        self._ocr = ocr_adapter

    def _get_provider(self, ctx: CheckContext) -> ProofreadProvider:
        if "proofread_provider" in ctx.shared:
            return ctx.shared["proofread_provider"]
        if self._provider is not None:
            return self._provider
        return GeminiProofreadProvider()

    def _get_ocr(self, ctx: CheckContext) -> OcrAdapter:
        if "ocr_adapter" in ctx.shared:
            return ctx.shared["ocr_adapter"]
        if self._ocr is not None:
            return self._ocr
        return get_default_ocr()

    def run(self, doc: DocumentModel, ctx: CheckContext) -> list[Finding]:
        provider = self._get_provider(ctx)
        if not provider.is_configured():
            page0_w = doc.pages[0].width_mm if doc.pages else 100.0
            return [
                Finding(
                    check_id=self.id,
                    category=self.category,
                    severity="INFO",
                    page=0,
                    bbox=(2.0, 2.0, min(page0_w - 2.0, 50.0), 10.0),
                    title="Gemini API キー未設定のためスキップ",
                    reason="環境変数 GEMINI_API_KEY を設定すると、ローカル OCR で抽出したテキストのみを送信して誤字脱字を判定できます。",
                    measured=None,
                    threshold=None,
                    unit=None,
                    extra={"skipped": True, "provider": provider.name},
                )
            ]

        lines: list[TextLine] = ctx.shared.get("text_lines")
        if lines is None:
            lines = extract_text_lines(doc)
            ctx.shared["text_lines"] = lines

        if any(ln.ocr_text is None for ln in lines):
            ocr = self._get_ocr(ctx)
            ocr.recognize_document(doc, lines)

        blocks = _group_lines_into_blocks(lines)
        if not blocks:
            return []

        # テキストのみを抽出してプロバイダへ渡す（画像は一切送信しない）
        text_only_blocks = [b.raw_text for b in blocks]
        try:
            issues = provider.proofread_blocks(text_only_blocks)
        except Exception as e:  # noqa: BLE001 - 外部API失敗時に他のチェック結果まで落とさない
            page0_w = doc.pages[0].width_mm if doc.pages else 100.0
            return [
                Finding(
                    check_id=self.id,
                    category=self.category,
                    severity="WARN",
                    page=0,
                    bbox=(2.0, 2.0, min(page0_w - 2.0, 50.0), 10.0),
                    title="⑤ 誤字脱字 AI 呼び出しエラー",
                    reason=f"Gemini API の呼び出しに失敗しました（APIキーの種類・権限・モデル名を確認してください）: {type(e).__name__}",
                    measured=None,
                    threshold=None,
                    unit=None,
                    extra={"error": True, "provider": provider.name},
                )
            ]

        findings: list[Finding] = []
        for iss in issues:
            if iss.block_index < 0 or iss.block_index >= len(blocks):
                continue
            blk = blocks[iss.block_index]
            bbox, obj_ids = _locate_issue_bbox(blk, iss.wrong_text)
            sugg_part = f" → 候補「{iss.suggestion}」" if iss.suggestion else ""
            findings.append(
                Finding(
                    check_id=self.id,
                    category=self.category,
                    severity=iss.severity,
                    page=blk.page,
                    bbox=bbox,
                    title=f"誤字・表記の疑い「{iss.wrong_text}」{sugg_part}",
                    reason=iss.reason,
                    measured=None,
                    threshold=None,
                    unit=None,
                    related_object_ids=obj_ids,
                    extra={
                        "wrong_text": iss.wrong_text,
                        "suggestion": iss.suggestion,
                        "provider": provider.name,
                        "block_text": blk.raw_text,
                    },
                )
            )
        return findings
