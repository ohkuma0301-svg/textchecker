#!/usr/bin/env bash
set -euo pipefail

# TextChecker macOS ネイティブアプリ（TextChecker.app + 配布ZIP）自動ビルダー
# 使い方（Mac の「ターミナル」に1行コピペして Enter）:
#   curl -fsSL https://raw.githubusercontent.com/ohkuma0301-svg/textchecker/main/build_mac.sh | bash

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "[ERROR] このスクリプトは macOS 上で実行してください。"
  exit 1
fi

ARCH="$(uname -m)"
WORK_DIR="${TMPDIR:-/tmp}/textchecker-mac-build"
REPO_TAR_URL="https://github.com/ohkuma0301-svg/textchecker/archive/refs/heads/main.tar.gz"
FRONTEND_ZIP_URL="https://github.com/ohkuma0301-svg/textchecker/releases/download/latest-desktop/frontend-dist.zip"

echo "============================================================"
echo " TextChecker macOS 版（${ARCH}）自動ビルドを開始します"
echo "============================================================"

rm -rf "$WORK_DIR"
mkdir -p "$WORK_DIR"

echo "[1/5] 最新ソースコードを取得中..."
curl -fsSL "$REPO_TAR_URL" -o "$WORK_DIR/src.tar.gz"
tar -xzf "$WORK_DIR/src.tar.gz" -C "$WORK_DIR"
SRC_DIR="$WORK_DIR/textchecker-main"

echo "[2/5] フロントエンド（ビルド済み UI）を取得中..."
mkdir -p "$SRC_DIR/frontend/dist"
if curl -fsSL "$FRONTEND_ZIP_URL" -o "$WORK_DIR/frontend-dist.zip"; then
  unzip -qo "$WORK_DIR/frontend-dist.zip" -d "$SRC_DIR/frontend/dist"
elif command -v npm >/dev/null 2>&1; then
  echo "  Release の UI 取得をスキップし、ローカル npm でビルドします..."
  (cd "$SRC_DIR/frontend" && npm ci && npm run build)
else
  echo "[ERROR] frontend-dist.zip の取得に失敗し、npm も見つかりませんでした。"
  exit 1
fi

echo "[3/5] Python 環境マネージャ (uv) を準備中..."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

echo "[4/5] Python 3.12 と依存ライブラリをセットアップ中（初回は 1〜2 分）..."
(cd "$SRC_DIR/backend" && uv sync --python 3.12 --group dev)

echo "[5/5] macOS ネイティブアプリ (.app / .zip) をビルド＆動作検証中..."
(cd "$SRC_DIR" && backend/.venv/bin/python build_desktop.py)

# 簡易実機起動検証（フォークボム防止・/api/health 200 確認）
(
  cd "$SRC_DIR"
  backend/.venv/bin/python - <<'PY'
import json, os, subprocess, time, urllib.request

exe = "dist/TextChecker.app/Contents/MacOS/TextChecker"
assert os.path.isfile(exe), f"Missing: {exe}"
env = os.environ.copy()
env["TC_NO_BROWSER"] = "1"
proc = subprocess.Popen([exe], env=env)
try:
    t0 = time.monotonic()
    ok = False
    while time.monotonic() - t0 < 25.0:
        assert proc.poll() is None, f"App exited early: {proc.poll()}"
        try:
            with urllib.request.urlopen("http://127.0.0.1:8765/api/health", timeout=1.0) as r:
                if r.status == 200 and json.loads(r.read().decode("utf-8")).get("status") == "ok":
                    ok = True
                    break
        except Exception:
            time.sleep(0.3)
    assert ok, "Health check timed out"
    time.sleep(2.0)
    ps_out = subprocess.check_output(["pgrep", "-f", "TextChecker.app/Contents/MacOS/TextChecker"], text=True)
    pids = [p for p in ps_out.strip().splitlines() if p.strip()]
    assert 1 <= len(pids) <= 10, f"Unexpected process count: {len(pids)}"
    print(f"[OK] 実機起動検証パス ({time.monotonic()-t0:.1f}秒, プロセス数={len(pids)})")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=6.0)
    except subprocess.TimeoutExpired:
        proc.kill()
    subprocess.run(["pkill", "-f", "TextChecker.app/Contents/MacOS/TextChecker"], check=False)
PY
)

OUT_APP="$HOME/Desktop/TextChecker.app"
OUT_ZIP="$HOME/Desktop/TextChecker-macos-${ARCH}.zip"
rm -rf "$OUT_APP" "$OUT_ZIP"
cp -R "$SRC_DIR/dist/TextChecker.app" "$OUT_APP"
cp "$SRC_DIR/dist/TextChecker-macos-${ARCH}.zip" "$OUT_ZIP"
xattr -dr com.apple.quarantine "$OUT_APP" 2>/dev/null || true

rm -rf "$WORK_DIR"

echo ""
echo "============================================================"
echo " 完了しました！デスクトップに配置済みです："
echo "   アプリ本体 : $OUT_APP"
echo "   配布用 ZIP : $OUT_ZIP"
echo " ※ TextChecker.app をダブルクリックして起動してください。"
echo "============================================================"
open -R "$OUT_APP" 2>/dev/null || true
