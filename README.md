# 製版データ 文字・組版・原稿照合チェッカー

製版用データ（PDF / Illustrator `.ai` / PackEdge 正規化PDF）のアウトライン済み文字を解析し、字高・記号・線幅/白場・ノセ・誤字脱字・原稿差分を段階的に検査・可視化する Web アプリケーションです。

## 構成

- `backend/` — FastAPI + pikepdf + PyMuPDF + Ghostscript (`tiffsep`) + OpenCV
- `frontend/` — React + TypeScript + Vite
- `Dockerfile.backend` / `docker-compose.yml` — 社内サーバー配備用 Docker 構成

## ローカル起動方法（Windows / uv）

バックエンド:
```powershell
cd backend
.\.venv\Scripts\uvicorn.exe app.api.main:app --reload --port 8000
```

フロントエンド:
```powershell
cd frontend
npm.cmd run dev
```

ブラウザで `http://localhost:5173` を開きます。

## テスト実行

```powershell
cd backend
.\.venv\Scripts\pytest.exe -v
```
