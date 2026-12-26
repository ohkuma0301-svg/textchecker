"""Windows / macOS 配布用スタンドアロンアプリのクロスプラットフォームビルドスクリプト。"""

from __future__ import annotations

import os
import platform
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


def _find_pyinstaller() -> str:
    if sys.platform == "win32":
        cand = BACKEND / ".venv" / "Scripts" / "pyinstaller.exe"
    else:
        cand = BACKEND / ".venv" / "bin" / "pyinstaller"
    if cand.is_file():
        return str(cand)
    found = shutil.which("pyinstaller")
    if found:
        return found
    raise SystemExit("PyInstaller が見つかりません。backend で uv sync --dev を実行してください。")


def main() -> None:
    if not (FRONTEND_DIST / "index.html").is_file():
        raise SystemExit("frontend/dist が見つかりません。先に frontend で npm run build を実行してください。")

    pyinstaller = _find_pyinstaller()
    sep = os.pathsep  # Windows=';', macOS/Linux=':'
    bundle_ocr = os.environ.get("TC_BUNDLE_OCR") == "1"

    cmd = [
        pyinstaller,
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
        f"{FRONTEND_DIST}{sep}frontend/dist",
    ]

    if bundle_ocr:
        import rapidocr

        rapidocr_dir = Path(rapidocr.__file__).resolve().parent
        cmd.extend(["--add-data", f"{rapidocr_dir}{sep}rapidocr"])
    else:
        # 本番の 2400 dpi 版別ラスター判定は OCR 不要のため、軽量・高速起動パッケージとして除外
        for mod in ("rapidocr", "onnxruntime", "pyclipper", "shapely.tests"):
            cmd.extend(["--exclude-module", mod])

    if sys.platform == "win32" and (TOOLS_GS / "bin" / "gswin64c.exe").is_file():
        cmd.extend(["--add-data", f"{TOOLS_GS}{sep}tools/gs"])

    if sys.platform == "darwin":
        cmd.extend(["--osx-bundle-identifier", "com.textchecker.printsim"])

    cmd.extend(
        [
            "--collect-all",
            "pikepdf",
            "--collect-all",
            "pymupdf",
            "--collect-all",
            "shapely",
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
    )
    if bundle_ocr:
        cmd[-1:-1] = ["--collect-all", "onnxruntime"]

    print("Running PyInstaller...")
    subprocess.run(cmd, check=True)

    if sys.platform == "darwin":
        arch = platform.machine().lower()  # arm64 or x86_64
        zip_path = DIST_DIR / f"TextChecker-macos-{arch}.zip"
        if zip_path.exists():
            zip_path.unlink()
        print(f"Creating macOS app archive: {zip_path} ...")
        # macOS .app 内のシンボリックリンクと実行権限を保持するため ditto / zip -r -y を使用
        subprocess.run(
            ["ditto", "-c", "-k", "--sequesterRsrc", "--keepParent", "TextChecker.app", str(zip_path)],
            cwd=str(DIST_DIR),
            check=True,
        )
        print(f"DONE! App bundle: {DIST_DIR / 'TextChecker.app'}")
        print(f"DONE! ZIP archive: {zip_path}")
    else:
        app_folder = DIST_DIR / "TextChecker"
        zip_base = DIST_DIR / "TextChecker-win64"
        print(f"Creating distributable ZIP: {zip_base}.zip ...")
        shutil.make_archive(str(zip_base), "zip", root_dir=DIST_DIR, base_dir="TextChecker")
        print(f"DONE! Executable: {app_folder / 'TextChecker.exe'}")
        print(f"DONE! ZIP archive: {zip_base}.zip")


if __name__ == "__main__":
    main()
