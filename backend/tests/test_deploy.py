"""本番公開用機能（Basic認証・単一ポート静的配信）のテスト。"""

from __future__ import annotations

import base64
from pathlib import Path

from fastapi.testclient import TestClient

from app.api import create_app


def test_basic_auth_protects_ui_and_api_except_health(tmp_path: Path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html><body>OK</body></html>", encoding="utf-8")

    app = create_app(
        storage_root=tmp_path / "jobs",
        basic_auth_user="tester",
        basic_auth_pass="secret123",
        frontend_dist=dist,
    )
    client = TestClient(app)

    # /api/health はクラウドのヘルスチェック用に認証不要
    assert client.get("/api/health").status_code == 200

    # 認証なしは 401
    assert client.get("/").status_code == 401
    assert client.get("/api/checks").status_code == 401

    # 誤パスワードは 401
    bad = base64.b64encode(b"tester:wrong").decode("ascii")
    assert client.get("/api/checks", headers={"Authorization": f"Basic {bad}"}).status_code == 401

    # 正しい認証で UI・API ともに 200
    good = base64.b64encode(b"tester:secret123").decode("ascii")
    r_ui = client.get("/", headers={"Authorization": f"Basic {good}"})
    assert r_ui.status_code == 200
    assert "OK" in r_ui.text

    r_api = client.get("/api/checks", headers={"Authorization": f"Basic {good}"})
    assert r_api.status_code == 200
    assert [c["id"] for c in r_api.json()] == ["print_sim"]
