"""印刷条件パラメータと標準／ユーザー定義プリセット管理。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any


@dataclass
class SimParams:
    """印刷結果シミュレーションの物理条件パラメータ（単位: mm / 0..1）。"""

    min_line_v_mm: float = 0.05       # 最小再現線幅（縦画線 = X方向幅）
    min_line_h_mm: float = 0.05       # 最小再現線幅（横画線 = Y方向高さ）
    min_knockout_v_mm: float = 0.08   # 最小再現抜き幅（縦白抜き = X方向幅）
    min_knockout_h_mm: float = 0.08   # 最小再現抜き幅（横白抜き = Y方向高さ）
    gain_v_mm: float = 0.015          # 印刷太り量（縦画線の片側太り = X方向）
    gain_h_mm: float = 0.015          # 印刷太り量（横画線の片側太り = Y方向）
    bleed_strength: float = 0.35      # 滲みの強さ（角丸め度: 0.0〜1.0）

    def clamped(self) -> SimParams:
        return SimParams(
            min_line_v_mm=max(0.0, min(5.0, float(self.min_line_v_mm))),
            min_line_h_mm=max(0.0, min(5.0, float(self.min_line_h_mm))),
            min_knockout_v_mm=max(0.0, min(5.0, float(self.min_knockout_v_mm))),
            min_knockout_h_mm=max(0.0, min(5.0, float(self.min_knockout_h_mm))),
            gain_v_mm=max(0.0, min(2.0, float(self.gain_v_mm))),
            gain_h_mm=max(0.0, min(2.0, float(self.gain_h_mm))),
            bleed_strength=max(0.0, min(1.0, float(self.bleed_strength))),
        )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> SimParams:
        if not data:
            return cls()
        defaults = cls()
        return cls(
            min_line_v_mm=float(data.get("min_line_v_mm", defaults.min_line_v_mm)),
            min_line_h_mm=float(data.get("min_line_h_mm", defaults.min_line_h_mm)),
            min_knockout_v_mm=float(data.get("min_knockout_v_mm", defaults.min_knockout_v_mm)),
            min_knockout_h_mm=float(data.get("min_knockout_h_mm", defaults.min_knockout_h_mm)),
            gain_v_mm=float(data.get("gain_v_mm", defaults.gain_v_mm)),
            gain_h_mm=float(data.get("gain_h_mm", defaults.gain_h_mm)),
            bleed_strength=float(data.get("bleed_strength", defaults.bleed_strength)),
        ).clamped()


@dataclass
class PrintPreset:
    id: str
    name: str
    description: str
    params: SimParams
    builtin: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "builtin": self.builtin,
            "params": self.params.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PrintPreset:
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            description=str(data.get("description", "")),
            builtin=bool(data.get("builtin", False)),
            params=SimParams.from_dict(data.get("params")),
        )


BUILTIN_PRESETS: tuple[PrintPreset, ...] = (
    PrintPreset(
        id="offset",
        name="オフセット",
        description="商業印刷・紙器一般（標準的な高精度再現）",
        builtin=True,
        params=SimParams(
            min_line_v_mm=0.05,
            min_line_h_mm=0.05,
            min_knockout_v_mm=0.08,
            min_knockout_h_mm=0.08,
            gain_v_mm=0.015,
            gain_h_mm=0.015,
            bleed_strength=0.35,
        ),
    ),
    PrintPreset(
        id="gravure",
        name="グラビア",
        description="軟包装フィルム（版胴方向の滲みあり）",
        builtin=True,
        params=SimParams(
            min_line_v_mm=0.08,
            min_line_h_mm=0.08,
            min_knockout_v_mm=0.12,
            min_knockout_h_mm=0.12,
            gain_v_mm=0.025,
            gain_h_mm=0.030,
            bleed_strength=0.50,
        ),
    ),
    PrintPreset(
        id="flexo",
        name="フレキソ（樹脂版）",
        description="樹脂版・ラベル・フィルム（インキ太り大）",
        builtin=True,
        params=SimParams(
            min_line_v_mm=0.12,
            min_line_h_mm=0.12,
            min_knockout_v_mm=0.18,
            min_knockout_h_mm=0.18,
            gain_v_mm=0.045,
            gain_h_mm=0.055,
            bleed_strength=0.65,
        ),
    ),
    PrintPreset(
        id="corrugated",
        name="段ボール直刷り",
        description="段ボールフレキソ（フルート方向の潰れ・カスレ大）",
        builtin=True,
        params=SimParams(
            min_line_v_mm=0.25,
            min_line_h_mm=0.25,
            min_knockout_v_mm=0.35,
            min_knockout_h_mm=0.35,
            gain_v_mm=0.090,
            gain_h_mm=0.110,
            bleed_strength=0.80,
        ),
    ),
)

_BUILTIN_MAP: dict[str, PrintPreset] = {p.id: p for p in BUILTIN_PRESETS}


def _default_presets_path() -> Path:
    env_path = os.environ.get("TEXTCHECKER_PRESETS_PATH")
    if env_path:
        return Path(env_path)
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home())
        return Path(base) / "TextChecker" / "print_presets.json"
    return Path.home() / ".config" / "textchecker" / "print_presets.json"


def _slugify_id(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    if cleaned:
        return f"custom_{cleaned[:32]}"
    return f"custom_{abs(hash(name)) % 1000000:06d}"


@dataclass
class PresetStore:
    """標準プリセット＋ユーザー定義プリセットの永続化ストア。"""

    path: Path = field(default_factory=_default_presets_path)
    _custom: dict[str, PrintPreset] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self._load()

    def _load(self) -> None:
        self._custom.clear()
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict) and "id" in item and "name" in item:
                        p = PrintPreset.from_dict(item)
                        p.builtin = p.id in _BUILTIN_MAP
                        self._custom[p.id] = p
        except Exception:
            # 破損ファイルでも標準プリセットで起動を継続する
            self._custom.clear()

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = [p.to_dict() for p in self._custom.values()]
            self.path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            # 読み取り専用環境ではメモリ上のみ保持
            pass

    def list_presets(self) -> list[PrintPreset]:
        result: list[PrintPreset] = []
        for bp in BUILTIN_PRESETS:
            result.append(self._custom.get(bp.id, bp))
        for pid, cp in self._custom.items():
            if pid not in _BUILTIN_MAP:
                result.append(cp)
        return result

    def get_preset(self, preset_id: str) -> PrintPreset | None:
        if preset_id in self._custom:
            return self._custom[preset_id]
        return _BUILTIN_MAP.get(preset_id)

    def save_preset(
        self,
        *,
        name: str,
        params: SimParams,
        description: str = "",
        preset_id: str | None = None,
    ) -> PrintPreset:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("プリセット名を入力してください。")

        pid = (preset_id or "").strip()
        if not pid:
            base_id = _slugify_id(clean_name)
            pid = base_id
            idx = 2
            while pid in _BUILTIN_MAP or pid in self._custom:
                pid = f"{base_id}_{idx}"
                idx += 1

        preset = PrintPreset(
            id=pid,
            name=clean_name,
            description=description.strip(),
            params=params.clamped(),
            builtin=pid in _BUILTIN_MAP,
        )
        self._custom[pid] = preset
        self._save()
        return preset

    def delete_preset(self, preset_id: str) -> bool:
        """カスタムプリセットを削除する。標準プリセットの場合は初期値へリセットする。"""
        if preset_id in _BUILTIN_MAP:
            if preset_id in self._custom:
                del self._custom[preset_id]
                self._save()
                return True
            return False
        if preset_id in self._custom:
            del self._custom[preset_id]
            self._save()
            return True
        return False


_GLOBAL_STORE: PresetStore | None = None


def get_preset_store() -> PresetStore:
    global _GLOBAL_STORE
    if _GLOBAL_STORE is None:
        _GLOBAL_STORE = PresetStore()
    return _GLOBAL_STORE
