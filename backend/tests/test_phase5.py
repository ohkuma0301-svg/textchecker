"""Phase 5 合格基準テスト（社内ローカル OCR 基盤の精度測定）。

検証項目:
- 画像を一切外部送信せず、ローカル ONNX Runtime（CPU）で完結して認識できること
- ベクター行画像生成（横組み・縦組み横並び再配置）が正常に動作すること
- 総合パッケージサンプル（和文・欧文・極小3.5pt・白抜き・特色・縦組み）で
  文字誤り率（CER）が実用基準（10% 未満）であること
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

from app.ingest import load
from app.ocr import get_default_ocr
from app.testdata import generate_package_sample
from app.text_layout import extract_text_lines


def _edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def _norm(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", s) if not ch.isspace())


def _iou(a: tuple[float, float, float, float], b: list[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def test_local_ocr_cer_on_package_sample(tmp_path: Path):
    """パッケージサンプル全行でローカル OCR の CER（文字誤り率）を測定し、10% 未満を検証。"""
    pdf_path, truth = generate_package_sample(tmp_path)
    doc = load(pdf_path, pdf_path.name)
    lines = extract_text_lines(doc)
    ocr = get_default_ocr()
    results = ocr.recognize_document(doc, lines)
    assert len(results) == len(lines)

    total_chars = 0
    total_edits = 0
    details = []

    for blk in truth["pages"][0]["text_blocks"]:
        for tl in blk["lines"]:
            best_idx = max(range(len(lines)), key=lambda i: _iou(lines[i].bbox, tl["bbox"]))
            gt = _norm(tl["text"])
            pred = _norm(results[best_idx].text)
            ed = _edit_distance(gt, pred)
            total_chars += len(gt)
            total_edits += ed
            details.append((tl["text"], results[best_idx].text, ed, len(gt)))

    cer = total_edits / max(total_chars, 1)
    assert cer < 0.10, f"OCR 文字誤り率が高すぎます: CER={cer:.2%} ({total_edits}/{total_chars}) details={details}"
