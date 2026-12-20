"""Windows 配布用スタンドアロンアプリ（dist/TextChecker/TextChecker.exe & ZIP）のビルドスクリプト。"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"
FRONTEND_DIST = ROOT / "frontend" / "dist"
TOOLS_GS = ROOT / "tools" / "gs"
DIST_DIR = ROOT / os.environ.get("TC_DIST_DIR", "dist")
BUILD_DIR = ROOT / "build"


def main() -> None:
    if not (FRONTEND_DIST / "index.html").is_file():
        raise SystemExit("frontend/dist が見つかりません。先に frontend で npm run build を実行してください。")
    if not (TOOLS_GS / "bin" / "gswin64c.exe").is_file():
        raise SystemExit("tools/gs/bin/gswin64c.exe が見つかりません。")

    pyinstaller = BACKEND / ".venv" / "Scripts" / "pyinstaller.exe"
    if not pyinstaller.is_file():
        raise SystemExit("PyInstaller が見つかりません。backend で uv add --dev pyinstaller を実行してください。")

    # rapidocr のモデル・設定ファイルをすべて同梱
    import rapidocr

    rapidocr_dir = Path(rapidocr.__file__).resolve().parent

    cmd = [
        str(pyinstaller),
        "--noconfirm",
        "--onedir",
        "--windowed",
        "--name",
        "TextChecker",
        "--distpath",
        str(DIST_DIR),
        "--workpath",
        str(BUILD_DIR),
        "--paths",
        str(BACKEND),
        "--add-data",
        f"{FRONTEND_DIST};frontend/dist",
        "--add-data",
        f"{TOOLS_GS};tools/gs",
        "--add-data",
        f"{rapidocr_dir};rapidocr",
        "--collect-all",
        "pikepdf",
        "--collect-all",
        "pymupdf",
        "--collect-all",
        "shapely",
        "--collect-all",
        "onnxruntime",
        "--collect-all",
        "uvicorn",
        "--hidden-import",
        "uvicorn.logging",
        "--hidden-import",
        "uvicorn.loops.auto",
        "--hidden-import",
        "uvicorn.protocols.http.auto",
        "--hidden-import",
        "uvicorn.lifespan.on",
        str(BACKEND / "app" / "desktop.py"),
    ]

    print("Running PyInstaller...")
    subprocess.run(cmd, check=True)

    app_folder = DIST_DIR / "TextChecker"
    zip_base = DIST_DIR / "TextChecker-win64"
    print(f"Creating distributable ZIP: {zip_base}.zip ...")
    shutil.make_archive(str(zip_base), "zip", root_dir=DIST_DIR, base_dir="TextChecker")
    print(f"DONE! Executable: {app_folder / 'TextChecker.exe'}")
    print(f"DONE! ZIP archive: {zip_base}.zip")


if __name__ == "__main__":
    main()
