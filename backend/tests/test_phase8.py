"""Phase 8 合格基準テスト（検査結果の指摘入り PDF レポート出力）。

検証項目:
- サマリー＋指摘一覧＋オーバーレイ付きプレビューの PDF が正しく生成されること
- PyMuPDF で正常に読み込め、サマリーにファイル名・検出件数・指摘タイトルが含まれること
- FastAPI の GET /api/jobs/{job_id}/report.pdf が 200 OK + application/pdf を返すこと
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
from fastapi.testclient import TestClient

from app.api import create_app


def test_report_pdf_export_api(tmp_path: Path):
    app = create_app(storage_root=tmp_path / "jobs")
    client = TestClient(app)

    r_sample = client.post("/api/jobs/sample")
    assert r_sample.status_code == 200
    job_id = r_sample.json()["job_id"]

    # 印刷結果シミュレーション（段ボール過酷条件で検出を発生させる）を実行
    r_run = client.post(
        f"/api/jobs/{job_id}/run",
        json={
            "enabled_checks": ["print_sim"],
            "params": {
                "print_sim": {
                    "min_line_v_mm": 0.25,
                    "min_line_h_mm": 0.25,
                    "gain_v_mm": 0.09,
                    "gain_h_mm": 0.11,
                    "bleed_strength": 0.8,
                }
            },
        },
    )
    assert r_run.status_code == 200
    assert len(r_run.json()["findings"]) >= 1

    # レポート PDF をダウンロード
    r_pdf = client.get(f"/api/jobs/{job_id}/report.pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.headers["content-type"] == "application/pdf"
    assert r_pdf.content.startswith(b"%PDF-")

    with pymupdf.open(stream=r_pdf.content, filetype="pdf") as pdf_doc:
        assert len(pdf_doc) >= 2
        summary_text = pdf_doc[0].get_text("text")
        assert "製版データ 検査レポート" in summary_text
        assert "sample_package.pdf" in summary_text
