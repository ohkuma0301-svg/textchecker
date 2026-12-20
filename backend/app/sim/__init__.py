"""印刷結果物理シミュレーションモジュール（2400 dpi 異方性 Opening + 校正ガウシアン太り）。"""

from .engine import (
    PX_PER_MM,
    SIM_DPI,
    SimResult,
    render_diff_rgb,
    render_sim_rgb,
    simulate_mask,
)
from .presets import (
    BUILTIN_PRESETS,
    PresetStore,
    PrintPreset,
    SimParams,
    get_preset_store,
)
from .tile_renderer import SimTileCache, render_viewport_sim

__all__ = [
    "BUILTIN_PRESETS",
    "PX_PER_MM",
    "PresetStore",
    "PrintPreset",
    "SIM_DPI",
    "SimParams",
    "SimResult",
    "SimTileCache",
    "get_preset_store",
    "render_diff_rgb",
    "render_sim_rgb",
    "render_viewport_sim",
    "simulate_mask",
]
