"""Phase 1 合格基準テスト（① 行・列単位の字高判定）。

合格基準（design_spec.md）:
- 行・列のグルーピング一致率 95% 以上
- 字高の測定誤差 ±0.05mm 以内
- 和文（漢字高さ）／欧文（大文字高さ）／和欧混植（厳しい方）／小文字のみ欧文（要目視 REVIEW）の判定
- 閾値（NG / 要注意）の2段階判定が画面入力パラメータに従って動作する
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.checks import CheckContext, build_default_registry
from app.ingest import load
from app.testdata import CMYK, DocBuilder, generate_package_sample
from app.text_layout import extract_text_lines


def _iou(a: tuple[float, float, float, float], b: list[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _expected_line_height(block: dict, truth_line: dict) -> float | None:
    """正解データから行の期待基準字高（和文=漢字高さ90%ile, 欧文=大文字/数字高さ90%ile）を計算。"""
    chars = truth_line["chars"]
    kanji_h = [c["bbox"][3] - c["bbox"][1] for c in chars if c["category"] == "kanji"]
    cjk_h = kanji_h or [
        c["bbox"][3] - c["bbox"][1] for c in chars if c["category"] in ("hiragana", "katakana")
    ]
    latin_upper_h = [
        c["bbox"][3] - c["bbox"][1] for c in chars if c["category"] in ("latin_upper", "digit")
    ]
    latin_lower_cnt = sum(1 for c in chars if c["category"] == "latin_lower")

    vals: list[float] = []
    if cjk_h:
        cjk_h.sort()
        vals.append(cjk_h[int(math.floor((len(cjk_h) - 1) * 0.90))])
    if latin_upper_h:
        latin_upper_h.sort()
        vals.append(latin_upper_h[int(math.floor((len(latin_upper_h) - 1) * 0.90))])
    elif latin_lower_cnt > 0 and not cjk_h:
        return None  # 小文字のみ欧文
    return min(vals) if vals else None


def test_package_sample_grouping_and_height_accuracy(tmp_path: Path):
    """総合パッケージサンプルで行グルーピング一致率 >= 95%、字高誤差 <= 0.05mm を検証。"""
    pdf_path, truth = generate_package_sample(tmp_path)
    doc = load(pdf_path, pdf_path.name)
    detected = extract_text_lines(doc)

    # 正解の全行を列挙
    gt_lines: list[tuple[dict, dict]] = []
    for blk in truth["pages"][0]["text_blocks"]:
        for tl in blk["lines"]:
            gt_lines.append((blk, tl))

    matched = 0
    errors_mm: list[tuple[str, float, float, float]] = []

    for blk, tl in gt_lines:
        # 最も IoU の高い検出行を探す
        best = max(detected, key=lambda ln: _iou(ln.bbox, tl["bbox"]))
        iou = _iou(best.bbox, tl["bbox"])
        if iou >= 0.70 and best.direction == blk["direction"]:
            matched += 1
        exp_h = _expected_line_height(blk, tl)
        if exp_h is None:
            # 小文字のみ欧文は is_lower_only が True になること
            assert best.is_lower_only, f"小文字のみ行 '{tl['text']}' が要目視と判定されませんでした (script={best.script})"
        else:
            assert best.measured_height_mm is not None, f"行 '{tl['text']}' の字高が None です"
            err = abs(best.measured_height_mm - exp_h)
            errors_mm.append((tl["text"], best.measured_height_mm, exp_h, err))

    match_rate = matched / len(gt_lines)
    assert match_rate >= 0.95, f"行グルーピング一致率 {match_rate:.1%} < 95% ({matched}/{len(gt_lines)})"

    for text, got, exp, err in errors_mm:
        assert err <= 0.05, f"字高誤差超過: '{text}' 実測={got:.3f}mm 正解={exp:.3f}mm 誤差={err:.3f}mm"


def test_glyph_height_thresholds_and_mixed_script(tmp_path: Path):
    """NG / WARN / OK / 混植 / 小文字のみ欧文 / 縦組みの境界判定テスト。"""
    doc_builder = DocBuilder()
    p = doc_builder.new_page(180.0, 140.0)
    p.rect(5, 5, 170, 130, CMYK(0, 0, 0.05, 0), label="bg")

    # 1. 和文 NG (4.0pt -> 漢字高さ ≒ 1.2mm < 1.5mm)
    p.text_block(["保存方法：直射日光を避けてください"], x=15, y=15, size_pt=4.0, label="cjk_ng")
    # 2. 和文 WARN (5.2pt -> 漢字高さ ≒ 1.6mm, 1.5 <= h < 1.8)
    p.text_block(["製造所固有記号は枠外に記載"], x=15, y=30, size_pt=5.2, label="cjk_warn")
    # 3. 和文 OK (8.0pt -> 漢字高さ ≒ 2.4mm >= 1.8mm)
    p.text_block(["国産小麦の焼き菓子"], x=15, y=45, size_pt=8.0, label="cjk_ok")
    # 4. 欧文 ALL CAPS NG (5.0pt -> cap height ≒ 1.25mm < 1.5mm)
    p.text_block(["BEST BEFORE 2027"], x=15, y=65, size_pt=5.0, label="latin_ng")
    # 5. 欧文 小文字のみ -> REVIEW
    p.text_block(["www.bakery-example.jp"], x=15, y=80, size_pt=6.0, label="latin_lower")
    # 6. 和欧混植 (5.8pt: 漢字高さ ≒ 1.85mm >= 1.8mm だが、欧文大文字 ≒ 1.73mm < 1.8mm -> 厳しい方で WARN)
    p.text_block(["内容量 NET WT 150G"], x=15, y=95, size_pt=5.8, label="mixed_warn")
    # 7. 縦組み NG (4.0pt)
    p.text_block(["特選京都宇治"], x=160, y=15, size_pt=4.0, direction="v", label="vert_ng")

    pdf_path = tmp_path / "phase1_cases.pdf"
    doc_builder.save(pdf_path)

    doc = load(pdf_path, pdf_path.name)
    reg = build_default_registry()
    findings = reg.run_selected(
        doc,
        enabled_ids=["glyph_height"],
        params_by_check={"glyph_height": {"ng_mm": 1.5, "warn_mm": 1.8}},
    )

    by_sev = {"NG": 0, "WARN": 0, "REVIEW": 0}
    for f in findings:
        by_sev[f.severity] = by_sev.get(f.severity, 0) + 1

    # NG: cjk_ng, latin_ng, vert_ng の 3 件
    assert by_sev["NG"] == 3, f"NG件数不一致: {findings}"
    # WARN: cjk_warn, mixed_warn の 2 件
    assert by_sev["WARN"] == 2, f"WARN件数不一致: {findings}"
    # REVIEW: latin_lower の 1 件
    assert by_sev["REVIEW"] == 1, f"REVIEW件数不一致: {findings}"


def test_api_runs_glyph_height_on_sample(tmp_path: Path):
    """FastAPI 経由でサンプルデータに対して字高チェックが実行され、NG/REVIEW が返ること。"""
    app = create_app(storage_root=tmp_path / "jobs")
    client = TestClient(app)

    r_sample = client.post("/api/jobs/sample")
    assert r_sample.status_code == 200
    job_id = r_sample.json()["job_id"]

    r_run = client.post(
        f"/api/jobs/{job_id}/run",
        json={"enabled_checks": ["glyph_height"], "params": {"glyph_height": {"ng_mm": 1.5, "warn_mm": 1.8}}},
    )
    assert r_run.status_code == 200
    findings = r_run.json()["findings"]
    # サンプルには極小文字2行（NG）と小文字のみ欧文1行（REVIEW）が含まれる
    ng_items = [f for f in findings if f["severity"] == "NG"]
    review_items = [f for f in findings if f["severity"] == "REVIEW"]
    assert len(ng_items) >= 2
    assert len(review_items) >= 1
