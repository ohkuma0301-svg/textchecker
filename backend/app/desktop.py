"""Windows / macOS スタンドアロン実行（デスクトップアプリ）エントリポイント。

- 空きポートで FastAPI サーバー（ビルド済み React UI 同梱）を起動
- Edge / Chrome のアプリモード（専用ウィンドウ）または標準ブラウザで画面を開く
- 小さな管理ウィンドウから再表示・終了が可能
"""

from __future__ import annotations

import multiprocessing
import os
import sys

# PyInstaller frozen 環境のマルチプロセス子ワーカーは desktop.py を先頭から実行するため、
# 重いモジュール（uvicorn / FastAPI / app.api.main 等）を一切 import する前に最優先で分岐・終了させる。
if __name__ == "__main__":
    multiprocessing.freeze_support()
    if "--multiprocessing-fork" in sys.argv or os.environ.get("TC_IS_WORKER_PROCESS") == "1":
        sys.exit(0)

import shutil
import socket
import subprocess
import tempfile
import threading
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path


def _find_free_port(preferred: int = 8765) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _frontend_dist_dir() -> Path:
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            cand = Path(meipass) / "frontend" / "dist"
            if (cand / "index.html").is_file():
                return cand
        base = Path(sys.executable).resolve().parent
        for cand in (
            base / "_internal" / "frontend" / "dist",
            base / "frontend" / "dist",
            base.parent / "Resources" / "frontend" / "dist",
            base.parent / "Frameworks" / "frontend" / "dist",
        ):
            if (cand / "index.html").is_file():
                return cand
    return Path(__file__).resolve().parents[2].parent / "frontend" / "dist"


def _open_app_window(url: str) -> None:
    """Chrome / Edge があればアプリモード（専用ウィンドウ）で開き、なければ標準ブラウザで開く。"""
    if sys.platform == "darwin":
        mac_candidates = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ]
        for exe in mac_candidates:
            if Path(exe).exists():
                try:
                    subprocess.Popen([exe, f"--app={url}", "--new-window"])
                    return
                except OSError:
                    continue
        webbrowser.open(url)
        return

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
        log_path = Path(tempfile.gettempdir()) / "textchecker_desktop.log"
        stream = open(log_path, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
        if sys.stdout is None:
            sys.stdout = stream
        if sys.stderr is None:
            sys.stderr = stream


def main() -> None:
    _ensure_stdio()
    # 子ワーカープロセスでは絶対にアプリ本体を起動しない（二重安全弁）
    if "--multiprocessing-fork" in sys.argv or os.environ.get("TC_IS_WORKER_PROCESS") == "1":
        return

    import uvicorn

    from app.api.main import create_app
    from app.sim.worker_pool import get_worker_pool, shutdown_worker_pool

    os.environ["TC_DESKTOP_MODE"] = "1"
    port = _find_free_port(8765)
    url = f"http://127.0.0.1:{port}"
    dist_dir = _frontend_dist_dir()

    # UI を即座に立ち上げるため create_app では同期ブロックせず、サーバー起動後に裏でワーカープールをウォーム
    app = create_app(frontend_dist=dist_dir, warm_workers=False)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_config=None)
    server = uvicorn.Server(config)

    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    if os.environ.get("TC_DISABLE_WORKER_POOL") != "1":
        threading.Thread(target=get_worker_pool, name="tc-pool-warmup", daemon=True).start()

    _wait_ready(url)

    no_browser = os.environ.get("TC_NO_BROWSER") == "1"
    if not no_browser:
        _open_app_window(url)

    try:
        if no_browser:
            while t.is_alive():
                time.sleep(0.5)
            return

        # 小さなランチャー管理ウィンドウ（終了するとローカルサーバーと全ワーカーを確実に停止）
        try:
            import tkinter as tk

            root = tk.Tk()
            root.title("印刷結果シミュレーター（稼働中）")
            root.geometry("380x160")
            root.resizable(False, False)

            title_font = ("Helvetica", 13, "bold") if sys.platform == "darwin" else ("Meiryo UI", 11, "bold")
            tk.Label(root, text="印刷結果シミュレーター (TextChecker)", font=title_font).pack(pady=(14, 4))
            tk.Label(root, text=f"ローカル稼働中: {url}", fg="#1565c0").pack(pady=2)
            tk.Label(root, text="※このウィンドウを閉じるとアプリが終了します。", fg="#555").pack(pady=(2, 10))

            btn_frame = tk.Frame(root)
            btn_frame.pack(pady=8)
            tk.Button(btn_frame, text="画面を開く / Open", width=16, command=lambda: _open_app_window(url)).pack(
                side="left", padx=6
            )

            def on_close() -> None:
                server.should_exit = True
                shutdown_worker_pool()
                root.destroy()

            tk.Button(btn_frame, text="アプリ終了 / Quit", width=16, command=on_close).pack(side="left", padx=6)
            root.protocol("WM_DELETE_WINDOW", on_close)
            root.mainloop()
        except Exception:  # noqa: BLE001
            try:
                while t.is_alive():
                    time.sleep(1.0)
            except KeyboardInterrupt:
                server.should_exit = True
    finally:
        server.should_exit = True
        shutdown_worker_pool()


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        _ensure_stdio()
        traceback.print_exc()
        raise
