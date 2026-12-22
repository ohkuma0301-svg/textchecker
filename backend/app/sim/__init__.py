"""印刷結果物理シミュレーションモジュール（2400 dpi 異方性 Opening + 校正ガウシアン太り）。"""

from .engine import (
    PX_PER_MM,
    SIM_DPI,
    PlateSimResult,
    SimResult,
    render_diff_rgb,
    render_sim_rgb,
    simulate_mask,
    simulate_plate_coverage,
)
from .presets import (
    BUILTIN_PRESETS,
    PresetStore,
    PrintPreset,
    SimParams,
    get_preset_store,
)
from .tile_renderer import SimTileCache, prepare_viewport_sim, render_viewport_sim

__all__ = [
    "BUILTIN_PRESETS",
    "PX_PER_MM",
    "PlateSimResult",
    "PresetStore",
    "PrintPreset",
    "SIM_DPI",
    "SimParams",
    "SimResult",
    "SimTileCache",
    "get_preset_store",
    "prepare_viewport_sim",
    "render_diff_rgb",
    "render_sim_rgb",
    "render_viewport_sim",
    "simulate_mask",
    "simulate_plate_coverage",
]
