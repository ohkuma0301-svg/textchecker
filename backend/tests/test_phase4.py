"""Phase 4 合格基準テスト（④ ノセ（オーバープリント）の可視化）。

合格基準（design_spec.md）:
- ノセ属性（overprint=True / False）の読み取り 100% 一致
- 下地と重なる文字のみを検出し、紙白（背景なし）の文字は対象外
- 下地の版（CMYK・特色・DeviceN）を正しく特定
- 合否判定は行わず severity="INFO" で状態のみ可視化
"""

from __future__ import annotations

from pathlib import Path

from app.checks import build_default_registry
from app.ingest import load
from app.testdata import CMYK, DocBuilder, Spot, generate_package_sample


def _center_inside(bbox: tuple[float, float, float, float], target: list[float]) -> bool:
    cx = (bbox[0] + bbox[2]) * 0.5
    cy = (bbox[1] + bbox[3]) * 0.5
    return target[0] <= cx <= target[2] and target[1] <= cy <= target[3]


def test_overprint_attribute_100_percent_accuracy(tmp_path: Path):
    """ノセあり／ノックアウト／紙白上（重なりなし）／特色背景の 100% 一致検証。"""
    db = DocBuilder()
    p = db.new_page(180.0, 120.0)
    gold = Spot("PANTONE 871 C", 1.0, alt=(0.15, 0.30, 0.70, 0.20))

    # 背景1: 紺色帯 (y=10..35)
    bg1 = p.rect(10, 10, 160, 25, CMYK(0.9, 0.6, 0.0, 0.3), label="bg_navy")
    # 背景2: 特色（金）帯 (y=45..70)
    bg2 = p.rect(10, 45, 160, 25, gold, label="bg_gold")
    # y=85..110 は紙白（背景なし）

    # 1. 白文字・ノックアウト（紺色上）
    t1 = p.text_block(["白抜きタイトル"], x=15, y=16, size_pt=10, color=CMYK(0, 0, 0, 0), overprint=False, label="white_ko")
    # 2. 白文字・ノセ（紺色上）
    t2 = p.text_block(["白文字ノセ確認"], x=100, y=16, size_pt=10, color=CMYK(0, 0, 0, 0), overprint=True, label="white_op")
    # 3. K100・ノセ（金特色上）
    t3 = p.text_block(["墨ノセ文字"], x=15, y=52, size_pt=10, color=CMYK(0, 0, 0, 1), overprint=True, label="k_op_on_gold")
    # 4. K100・ノックアウト（金特色上）
    t4 = p.text_block(["墨白抜き文字"], x=100, y=52, size_pt=10, color=CMYK(0, 0, 0, 1), overprint=False, label="k_ko_on_gold")
    # 5. 紙白上の文字（下地なし -> 検出されないこと）
    t5 = p.text_block(["紙白上の文字"], x=15, y=90, size_pt=10, color=CMYK(0, 0, 0, 1), overprint=True, label="on_paper")

    pdf_path = tmp_path / "phase4_overprint.pdf"
    db.save(pdf_path)

    doc = load(pdf_path, pdf_path.name)
    reg = build_default_registry()
    findings = reg.run_selected(doc, enabled_ids=["overprint_map"], params_by_check={})

    # 合否判定はしないため全件 INFO
    assert all(f.severity == "INFO" for f in findings)
    # 紙白上の t5 は除外され、背景上の 4 ブロックが検出される
    assert len(findings) == 4, f"検出件数不一致: {findings}"

    def find_for(truth_blk: dict):
        matches = [f for f in findings if _center_inside(f.bbox, truth_blk["bbox"])]
        assert len(matches) == 1, f"{truth_blk['label']} に対する検出が一意ではありません: {matches}"
        return matches[0]

    f1 = find_for(t1)
    assert f1.extra["overprint"] is False
    assert f1.extra["state"] == "knockout"
    assert {"Cyan", "Magenta", "Black"}.issubset(set(f1.extra["under_inks"]))

    f2 = find_for(t2)
    assert f2.extra["overprint"] is True
    assert f2.extra["state"] == "overprint"

    f3 = find_for(t3)
    assert f3.extra["overprint"] is True
    assert "PANTONE 871 C" in f3.extra["under_inks"]

    f4 = find_for(t4)
    assert f4.extra["overprint"] is False
    assert "PANTONE 871 C" in f4.extra["under_inks"]

    # 紙白上の t5 に該当する指摘がないこと
    assert not any(_center_inside(f.bbox, t5["bbox"]) for f in findings)


def test_package_sample_overprint_visualization(tmp_path: Path):
    """総合パッケージサンプルで白文字ノセ・白文字ノックアウト・特色上ノセがすべて可視化されること。"""
    pdf_path, truth = generate_package_sample(tmp_path)
    doc = load(pdf_path, pdf_path.name)
    reg = build_default_registry()
    findings = reg.run_selected(doc, enabled_ids=["overprint_map"], params_by_check={})

    op_items = [f for f in findings if f.extra["overprint"] is True]
    ko_items = [f for f in findings if f.extra["overprint"] is False]
    assert len(op_items) >= 5
    assert len(ko_items) >= 2
    # 特色下地（PANTONE 871 C や WHITE）が含まれること
    all_under = {ink for f in findings for ink in f.extra["under_inks"]}
    assert "PANTONE 871 C" in all_under
    assert "WHITE" in all_under
