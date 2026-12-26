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
from .tile_renderer import (
    WORLD_TILE_MM,
    SimTileCache,
    build_world_tiles_bundle,
    prepare_viewport_sim,
    prepare_world_tiles,
    render_base_sim_layer,
    render_base_sim_layer_png,
    render_viewport_sim,
    render_world_tile_layer,
    render_world_tile_layer_png,
)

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
    "WORLD_TILE_MM",
    "build_world_tiles_bundle",
    "get_preset_store",
    "prepare_viewport_sim",
    "prepare_world_tiles",
    "render_base_sim_layer",
    "render_base_sim_layer_png",
    "render_diff_rgb",
    "render_sim_rgb",
    "render_viewport_sim",
    "render_world_tile_layer",
    "render_world_tile_layer_png",
    "simulate_mask",
    "simulate_plate_coverage",
]
