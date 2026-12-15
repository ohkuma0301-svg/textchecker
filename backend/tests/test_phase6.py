"""Phase 6 合格基準テスト（⑥ 元原稿とのテキスト照合）。

合格基準（design_spec.md）:
- 埋め込んだ差分（抜け・追加・変化・旧字体/異体字）の検出率 100%
- 改行・空白・ブロック配置順の入れ替わりでは誤検出 0 件
- 全角／半角の違いは低優先度（INFO）として別表示
- 旧字体・異体字の差分は「要確認（REVIEW）」として指摘
- txt / docx / pdf 原稿パーサーおよび API が正常動作する
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from app.api import create_app
from app.checks import build_default_registry
from app.checks.base import CheckContext
from app.checks.manuscript_diff import ManuscriptDiffCheck
from app.ingest import load
from app.ingest.manuscript import parse_manuscript_bytes
from app.testdata import CMYK, DocBuilder
from app.text_layout import extract_text_lines


def test_manuscript_diff_all_cases_and_reordered_blocks(tmp_path: Path):
    """ブロック順入れ替わり・改行変更・抜け・追加・変化・異体字・全角半角の 100% 検証。"""
    # 5 ブロックを持つ簡易 PDF を作成し、OCR テキストを直接注入して照合ロジックを厳密検証
    db = DocBuilder()
    p = db.new_page(180.0, 140.0)
    p.text_block(["テスト行一"], x=15, y=15, size_pt=8.0)
    p.text_block(["テスト行二"], x=15, y=35, size_pt=8.0)
    p.text_block(["テスト行三"], x=15, y=55, size_pt=8.0)
    p.text_block(["テスト行四"], x=15, y=75, size_pt=8.0)
    p.text_block(["テスト行五"], x=15, y=95, size_pt=8.0)
    pdf_path = tmp_path / "phase6_logic.pdf"
    db.save(pdf_path)

    doc = load(pdf_path, pdf_path.name)
    lines = extract_text_lines(doc)
    assert len(lines) == 5

    # 製版側（原稿と順番が逆＆改行あり＆各差分を埋め込み）
    lines[0].ocr_text = "製造者：高橋製菓株式会社"  # 異体字差分（原稿は「髙橋」）
    lines[1].ocr_text = "内容量：100g"  # 全角半角の違い（原稿は「１００ｇ」）
    lines[2].ocr_text = "原材料名：小麦粉、砂糖、抹茶"  # 抜け（原稿の「、バター」が抜け）
    lines[3].ocr_text = "保存方法：直射日光・高温多湿を避けて冷蔵保存してください。"  # 追加（「冷蔵」）
    lines[4].ocr_text = "賞味期限：枠外上部に記載"  # 変化（原稿は「下部」→「上部」）

    # 元原稿（配置順バラバラ、改行・スペース込み）
    manuscript = (
        "賞味期限：枠外下部に記載\n\n"
        "保存方法：直射日光・高温多湿を\n避けて保存してください。\n"
        "原材料名：小麦粉、砂糖、バター、抹茶\n"
        "内容量：１００ｇ\n"
        "製造者：髙橋製菓株式会社\n"
    )

    check = ManuscriptDiffCheck()
    ctx = CheckContext(manuscript_text=manuscript, shared={"text_lines": lines})
    findings = check.run(doc, ctx)

    by_kind = {}
    for f in findings:
        by_kind.setdefault(f.extra["diff_kind"], []).append(f)

    # 1) 異体字（髙 vs 高）-> REVIEW
    assert len(by_kind.get("variant", [])) == 1
    assert by_kind["variant"][0].severity == "REVIEW"
    assert by_kind["variant"][0].extra["expected_text"] == "髙"
    assert by_kind["variant"][0].extra["actual_text"] == "高"

    # 2) 全角/半角（１００ｇ vs 100g）-> INFO
    assert len(by_kind.get("width_style", [])) == 1
    assert by_kind["width_style"][0].severity == "INFO"

    # 3) 抜け（、バター）-> NG
    assert len(by_kind.get("missing", [])) == 1
    assert by_kind["missing"][0].severity == "NG"
    assert "バター" in by_kind["missing"][0].extra["expected_text"]

    # 4) 追加（冷蔵）-> NG
    assert len(by_kind.get("extra", [])) == 1
    assert by_kind["extra"][0].severity == "NG"
    assert "冷蔵" in by_kind["extra"][0].extra["actual_text"]

    # 5) 変化（下 -> 上）-> NG
    assert len(by_kind.get("replace", [])) == 1
    assert by_kind["replace"][0].severity == "NG"
    assert by_kind["replace"][0].extra["expected_text"] == "下"
    assert by_kind["replace"][0].extra["actual_text"] == "上"


def test_manuscript_diff_e2e_with_real_ocr(tmp_path: Path):
    """実ローカル OCR を通して、埋め込んだ抜け・変化が 100% 検出され、一致ブロックは誤検出 0 件であること。"""
    db = DocBuilder()
    p = db.new_page(180.0, 100.0)
    p.rect(5, 5, 170, 90, CMYK(0, 0, 0.05, 0))
    # ブロック1: 原稿と完全一致（ただし原稿側には改行・空白あり）
    p.text_block(["特選抹茶クッキー"], x=15, y=15, size_pt=12.0)
    # ブロック2: 「砂糖」→「食塩」に変化
    p.text_block(["原材料名：小麦粉、食塩、抹茶"], x=15, y=45, size_pt=8.0)

    pdf_path = tmp_path / "phase6_e2e.pdf"
    db.save(pdf_path)

    manuscript = "原材料名：小麦粉、砂糖、抹茶\n\n特選　抹茶\nクッキー"
    doc = load(pdf_path, pdf_path.name)
    reg = build_default_registry()
    findings = reg.run_selected(doc, enabled_ids=["manuscript_diff"], params_by_check={}, manuscript_text=manuscript)

    ng = [f for f in findings if f.severity == "NG"]
    assert len(ng) == 1, f"期待は1件（砂糖→食塩）のみ: {ng}"
    assert ng[0].extra["expected_text"] == "砂糖"
    assert ng[0].extra["actual_text"] == "食塩"


def test_manuscript_file_parsers_and_api(tmp_path: Path):
    """txt (UTF-8 / CP932) / docx / pdf の原稿読み込みと API エンドポイント検証。"""
    sample = "特選抹茶クッキー\n原材料名：小麦粉、砂糖"
    assert "特選抹茶クッキー" in parse_manuscript_bytes(sample.encode("utf-8"), "a.txt")
    assert "特選抹茶クッキー" in parse_manuscript_bytes(sample.encode("cp932"), "b.txt")

    # 最小構成の .docx をメモリ上で作成
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>特選抹茶クッキー</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>内容量：12個</w:t></w:r></w:p></w:body></w:document>"
        )
        zf.writestr("word/document.xml", xml.encode("utf-8"))
    docx_bytes = buf.getvalue()
    parsed_docx = parse_manuscript_bytes(docx_bytes, "manuscript.docx")
    assert "特選抹茶クッキー" in parsed_docx
    assert "内容量：12個" in parsed_docx

    # API 経由のアップロード確認
    app = create_app(storage_root=tmp_path / "jobs")
    client = TestClient(app)
    r = client.post(
        "/api/manuscript/parse",
        files={"file": ("manuscript.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert r.status_code == 200
    assert "内容量：12個" in r.json()["text"]
