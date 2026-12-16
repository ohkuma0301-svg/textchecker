"""Windows PC インストール型（スタンドアロン実行）エントリポイント。

- 空きポートで FastAPI サーバー（ビルド済み React UI 同梱）を起動
- Edge のアプリモード（専用ウィンドウ）または標準ブラウザで画面を開く
- 小さな管理ウィンドウから再表示・Gemini API キー設定・終了が可能
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn

from app.api.main import create_app


def _find_free_port(preferred: int = 8765) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _frontend_dist_dir() -> Path:
    if getattr(sys, "frozen", False):
        base = Path(sys.executable).resolve().parent
        for cand in (base / "_internal" / "frontend" / "dist", base / "frontend" / "dist"):
            if (cand / "index.html").is_file():
                return cand
    return Path(__file__).resolve().parents[2].parent / "frontend" / "dist"


def _open_app_window(url: str) -> None:
    """Windows の Edge / Chrome があればアプリモード（専用ウィンドウ）で開く。"""
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge") or "",
        shutil.which("chrome") or "",
    ]
    for exe in candidates:
        if exe and Path(exe).exists():
            try:
                subprocess.Popen([exe, f"--app={url}", "--new-window"])
                return
            except OSError:
                continue
    webbrowser.open(url)


def _wait_ready(url: str, timeout: float = 15.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(0.25)
    return False


def _ensure_stdio() -> None:
    """PyInstaller --windowed 環境では sys.stdout / sys.stderr が None になるため、ログファイルへ退避する。"""
    if sys.stdout is None or sys.stderr is None:
        log_path = Path(os.environ.get("TEMP", ".")) / "textchecker_desktop.log"
        stream = open(log_path, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        if sys.stdout is None:
            sys.stdout = stream
        if sys.stderr is None:
            sys.stderr = stream


def main() -> None:
    _ensure_stdio()
    os.environ["TC_DESKTOP_MODE"] = "1"
    port = _find_free_port(8765)
    url = f"http://127.0.0.1:{port}"
    dist_dir = _frontend_dist_dir()

    app = create_app(frontend_dist=dist_dir)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None)
    server = uvicorn.Server(config)

    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    _wait_ready(url)
    _open_app_window(url)

    # 小さなランチャー管理ウィンドウ（終了するとローカルサーバーも確実に停止）
    try:
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.title("製版文字チェッカー（稼働中）")
        root.geometry("380x210")
        root.resizable(False, False)

        tk.Label(root, text="製版データ 文字・組版チェッカー", font=("Meiryo UI", 11, "bold")).pack(pady=(12, 4))
        tk.Label(root, text=f"ローカル稼働中: {url}", fg="#1565c0").pack(pady=2)
        tk.Label(root, text="※このウィンドウを閉じるとアプリが終了します。", fg="#555").pack(pady=(2, 8))

        key_frame = tk.Frame(root)
        key_frame.pack(fill="x", padx=16, pady=4)
        tk.Label(key_frame, text="Gemini APIキー（任意）:").pack(side="left")
        key_var = tk.StringVar(value=os.environ.get("GEMINI_API_KEY", ""))
        tk.Entry(key_frame, textvariable=key_var, show="*", width=22).pack(side="left", padx=4)

        def save_key() -> None:
            os.environ["GEMINI_API_KEY"] = key_var.get().strip()
            messagebox.showinfo("設定完了", "Gemini API キーを反映しました（⑤誤字脱字判定で使用されます）。")

        tk.Button(key_frame, text="反映", command=save_key).pack(side="left")

        btn_frame = tk.Frame(root)
        btn_frame.pack(pady=14)
        tk.Button(btn_frame, text="画面を開く", width=14, command=lambda: _open_app_window(url)).pack(side="left", padx=6)

        def on_close() -> None:
            server.should_exit = True
            root.destroy()

        tk.Button(btn_frame, text="アプリ終了", width=14, command=on_close).pack(side="left", padx=6)
        root.protocol("WM_DELETE_WINDOW", on_close)
        root.mainloop()
    except Exception:  # noqa: BLE001
        # Tkinter が使えない環境ではサーバーをそのまま待機
        try:
            while t.is_alive():
                time.sleep(1.0)
        except KeyboardInterrupt:
            server.should_exit = True


if __name__ == "__main__":
    main()
