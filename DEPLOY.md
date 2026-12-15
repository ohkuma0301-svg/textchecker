# クラウド公開・デプロイ手順

このプロジェクトはルート直下の `Dockerfile` 1 つでフロントエンド＋バックエンド＋Ghostscript＋ローカル日本語 OCR がすべて動く **単一コンテナ構成** になっています。

## 推奨スペック
- **メモリ**: 2GB 以上（Ghostscript の版別レンダリング + RapidOCR + 大容量 PDF 解析のため）
- **CPU**: 1〜2 vCPU 以上（GPU 不要）

## 環境変数（公開前に必ず設定）

| 環境変数 | 必須 | 説明 |
|---|---|---|
| `BASIC_AUTH_USER` | 推奨 | Basic認証のユーザー名（例: `checkuser`） |
| `BASIC_AUTH_PASS` | 推奨 | Basic認証のパスワード（任意の強固な文字列） |
| `GEMINI_API_KEY` | 任意 | ⑤誤字脱字判定を使う場合に設定（未設定時はスキップ） |
| `GEMINI_MODEL` | 任意 | 省略時は `gemini-2.5-flash` |

※ `BASIC_AUTH_USER` と `BASIC_AUTH_PASS` を設定すると、`/api/health` 以外の全画面・全 API にパスワード認証が掛かります。

---

## デプロイ手順（例 1: Render — 一番簡単）

1. このフォルダを GitHub のプライベートリポジトリへ push します。
2. [Render](https://render.com/) にログインし、**New + → Blueprint**（または **Web Service**）でリポジトリを選択します（`render.yaml` が自動認識されます）。
3. Environment Variables で `BASIC_AUTH_USER`・`BASIC_AUTH_PASS`（必要なら `GEMINI_API_KEY`）を設定して **Deploy** を押します。
4. 完了後に発行される `https://xxxx.onrender.com` と、設定した ID・パスワードを相手へ共有します。

## デプロイ手順（例 2: Railway / Fly.io / Google Cloud Run / 社内VPS）

- **Railway**: GitHub リポジトリを連携するだけでルート `Dockerfile` を自動ビルド・公開（環境変数に `BASIC_AUTH_USER` / `BASIC_AUTH_PASS` を設定）。
- **Google Cloud Run**:
  ```bash
  gcloud run deploy textchecker --source . --region asia-northeast1 --memory 2Gi --allow-unauthenticated \
    --set-env-vars BASIC_AUTH_USER=demo,BASIC_AUTH_PASS=YOUR_STRONG_PASSWORD
  ```
- **自社 VPS / 社内 Linux サーバー（Docker）**:
  ```bash
  docker build -t textchecker .
  docker run -d --name textchecker -p 8000:8000 \
    -e BASIC_AUTH_USER=demo \
    -e BASIC_AUTH_PASS=YOUR_STRONG_PASSWORD \
    --restart unless-stopped textchecker
  ```
