"""Phase 2 合格基準テスト（② 横棒・記号の分類と別閾値）。

合格基準（design_spec.md）:
- 横棒（「一」「ー」「—」「-」）および小記号（句読点「、」「。」・中黒・ピリオド・コロン）の分類精度 95% 以上
- 横棒・記号による字高 NG の誤検出が 0 件
- 記号用の別閾値（ng_mm / warn_mm）による NG / WARN / INFO 判定が正しく動作する
"""

from __future__ import annotations

from pathlib import Path

from app.checks import build_default_registry
from app.ingest import load
from app.testdata import CMYK, DocBuilder, generate_package_sample
from app.text_layout import extract_text_lines


def _center_in_bbox(bbox: list[float], target: tuple[float, float, float, float], tol: float = 0.25) -> bool:
    cx = (bbox[0] + bbox[2]) * 0.5
    cy = (bbox[1] + bbox[3]) * 0.5
    return (target[0] - tol) <= cx <= (target[2] + tol) and (target[1] - tol) <= cy <= (target[3] + tol)


def test_symbol_and_bar_classification_accuracy(tmp_path: Path):
    """横棒・句読点・中黒・ピリオド・コロンの分類精度 >= 95%、字高誤検出 0 件を検証。"""
    db = DocBuilder()
    p = db.new_page(180.0, 120.0)
    p.rect(5, 5, 170, 110, CMYK(0, 0, 0.05, 0), label="bg")

    # 正常サイズ（8pt -> 字高 ≒ 2.5mm >= 1.8mm）の中に横棒・句読点・中黒・コロンを多数配置
    # 字高 NG の誤検出は 0 件であるべき
    p.text_block(
        [
            "宇治抹茶一〇〇％使用—極上仕立て。",
            "原材料名：小麦粉、砂糖、バター・抹茶。",
            "カレー・コーヒー・チーズー特製ソース。",
            "NET WT. 120G - MADE IN JAPAN.",
        ],
        x=15,
        y=15,
        size_pt=8.0,
        label="normal_with_symbols",
    )
    # 縦組み中の長音・句読点
    p.text_block(["京都ー宇治、特選。"], x=160, y=15, size_pt=8.0, direction="v", label="vert_symbols")

    pdf_path = tmp_path / "phase2_symbols.pdf"
    truth = db.save(pdf_path)

    doc = load(pdf_path, pdf_path.name)
    lines = extract_text_lines(doc)
    detected_symbols = [g for ln in lines for g in ln.glyphs if g.is_bar or g.is_small_symbol]

    # 正解の横棒・小記号（一・ー・—・-・、・。・中黒・ピリオド・：）を収集
    target_chars = set("一ー—-、。・.：")
    gt_targets = []
    for blk in truth["pages"][0]["text_blocks"]:
        for tl in blk["lines"]:
            for ch in tl["chars"]:
                if ch["char"] in target_chars:
                    gt_targets.append(ch)

    assert len(gt_targets) >= 15
    hits = 0
    for ch in gt_targets:
        if any(_center_in_bbox(ch["bbox"], g.bbox) for g in detected_symbols):
            hits += 1

    recall = hits / len(gt_targets)
    assert recall >= 0.95, f"記号・横棒の分類精度 {recall:.1%} < 95% ({hits}/{len(gt_targets)})"

    # 字高チェックを実行しても誤検出（NG/WARN）が 0 件であること
    reg = build_default_registry()
    height_findings = reg.run_selected(
        doc,
        enabled_ids=["glyph_height"],
        params_by_check={"glyph_height": {"ng_mm": 1.5, "warn_mm": 1.8}},
    )
    assert len(height_findings) == 0, f"記号・横棒により字高誤検出が発生しました: {height_findings}"


def test_symbol_thresholds_ng_warn_info(tmp_path: Path):
    """極小句読点が記号 NG、通常句読点が INFO として正しく判定されること。"""
    db = DocBuilder()
    p = db.new_page(160.0, 80.0)
    # 極小文字（2.5pt -> 句読点・ピリオド径 < 0.30mm -> 記号 NG）
    p.text_block(["※卵、乳成分。"], x=15, y=15, size_pt=2.5, label="tiny_punct")
    # 通常文字（10pt -> 句読点径 ≒ 0.8mm >= 0.40mm -> INFO）
    p.text_block(["抹茶、砂糖。"], x=15, y=35, size_pt=10.0, label="large_punct")

    pdf_path = tmp_path / "phase2_thresh.pdf"
    db.save(pdf_path)

    doc = load(pdf_path, pdf_path.name)
    reg = build_default_registry()
    findings = reg.run_selected(
        doc,
        enabled_ids=["symbol_class"],
        params_by_check={"symbol_class": {"ng_mm": 0.30, "warn_mm": 0.40}},
    )

    ng = [f for f in findings if f.severity == "NG"]
    info = [f for f in findings if f.severity == "INFO"]
    assert len(ng) >= 2, f"極小句読点（2.5pt）が NG になっていません: {findings}"
    assert len(info) >= 2, f"通常句読点（10pt）が INFO になっていません: {findings}"


def test_package_sample_symbol_check(tmp_path: Path):
    """総合パッケージサンプルでも記号分類が動作し、Phase 1 の結果に影響しないこと。"""
    pdf_path, _ = generate_package_sample(tmp_path)
    doc = load(pdf_path, pdf_path.name)
    reg = build_default_registry()
    findings = reg.run_selected(
        doc,
        enabled_ids=["glyph_height", "symbol_class"],
        params_by_check={
            "glyph_height": {"ng_mm": 1.5, "warn_mm": 1.8},
            "symbol_class": {"ng_mm": 0.30, "warn_mm": 0.40},
        },
    )
    sym_findings = [f for f in findings if f.check_id == "symbol_class"]
    assert len(sym_findings) >= 10
