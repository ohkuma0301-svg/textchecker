"""Phase 7 合格基準テスト（⑤ 文脈・内容による誤字脱字判定）。

検証項目:
- 外部プロバイダへ送信されるのは純粋なテキスト（list[str]）のみで、画像は一切送信されないこと
- 実ローカル OCR で読み取った誤字入り PDF のテキストから、指摘が該当行の正確な bbox にマッピングされること
- Gemini JSON レスポンスパーサーがコードフェンス付き・素 JSON・空配列を正しく解釈できること
- GEMINI_API_KEY 未設定時にクラッシュせず INFO を返すこと
"""

from __future__ import annotations

from pathlib import Path

from app.checks.base import CheckContext
from app.checks.typo_context import TypoContextCheck
from app.ingest import load
from app.llm import GeminiProofreadProvider, ProofreadProvider, TypoIssue, parse_gemini_issues
from app.testdata import CMYK, DocBuilder


class _StubProofreadProvider(ProofreadProvider):
    """テスト用の決定論的校正プロバイダ（受信した入力が str のみであることも検証）。"""

    name = "stub"

    def __init__(self) -> None:
        self.received_blocks: list[str] = []

    def is_configured(self) -> bool:
        return True

    def proofread_blocks(self, blocks: list[str]) -> list[TypoIssue]:
        assert all(isinstance(b, str) for b in blocks), "テキスト以外が送信されました"
        self.received_blocks = list(blocks)
        issues: list[TypoIssue] = []
        for idx, txt in enumerate(blocks):
            if "高音多湿" in txt:
                issues.append(TypoIssue(idx, "高音多湿", "高温多湿", "変換ミス（高音→高温）の疑いがあります。", "NG"))
            if "小麦紛" in txt:
                issues.append(TypoIssue(idx, "小麦紛", "小麦粉", "誤字（紛→粉）の疑いがあります。", "NG"))
        return issues


def test_parse_gemini_json_responses():
    raw = '```json\n[{"block_index": 1, "wrong_text": "高音多湿", "suggestion": "高温多湿", "reason": "変換ミス", "severity": "NG"}]\n```'
    issues = parse_gemini_issues(raw)
    assert len(issues) == 1
    assert issues[0].block_index == 1
    assert issues[0].wrong_text == "高音多湿"
    assert issues[0].suggestion == "高温多湿"
    assert parse_gemini_issues("[]") == []


def test_typo_check_e2e_with_real_ocr_and_bbox_mapping(tmp_path: Path):
    """実ローカル OCR + スタブ校正プロバイダで誤字2件を100%検出し、該当行の座標へマッピングできること。"""
    db = DocBuilder()
    p = db.new_page(180.0, 100.0)
    p.rect(5, 5, 170, 90, CMYK(0, 0, 0.05, 0))
    t_ok = p.text_block(["特選抹茶クッキー"], x=15, y=15, size_pt=12.0)
    t_err1 = p.text_block(["原材料名：小麦紛、砂糖、抹茶"], x=15, y=40, size_pt=9.0)
    t_err2 = p.text_block(["直射日光・高音多湿を避けて保存してください。"], x=15, y=65, size_pt=9.0)

    pdf_path = tmp_path / "phase7_typo.pdf"
    db.save(pdf_path)

    doc = load(pdf_path, pdf_path.name)
    stub = _StubProofreadProvider()
    check = TypoContextCheck(provider=stub)
    findings = check.run(doc, CheckContext())

    # 3ブロックのテキストのみがプロバイダへ渡されていること
    assert len(stub.received_blocks) == 3
    assert len(findings) == 2

    # 各指摘の bbox が該当行（t_err1 / t_err2）に一致すること
    f_by_wrong = {f.extra["wrong_text"]: f for f in findings}
    assert "小麦紛" in f_by_wrong
    assert "高音多湿" in f_by_wrong
    assert abs(f_by_wrong["小麦紛"].bbox[1] - t_err1["bbox"][1]) < 2.0
    assert abs(f_by_wrong["高音多湿"].bbox[1] - t_err2["bbox"][1]) < 2.0
    assert abs(f_by_wrong["小麦紛"].bbox[1] - t_ok["bbox"][1]) > 10.0


def test_typo_check_unconfigured_api_key_returns_info(tmp_path: Path):
    """GEMINI_API_KEY 未設定時はエラーにならず INFO を返すこと。"""
    db = DocBuilder()
    p = db.new_page(100.0, 60.0)
    p.text_block(["テスト"], x=10, y=15, size_pt=10.0)
    pdf_path = tmp_path / "phase7_nokey.pdf"
    db.save(pdf_path)

    doc = load(pdf_path, pdf_path.name)
    check = TypoContextCheck(provider=GeminiProofreadProvider(api_key=""))
    findings = check.run(doc, CheckContext())
    assert len(findings) == 1
    assert findings[0].severity == "INFO"
    assert findings[0].extra["skipped"] is True
