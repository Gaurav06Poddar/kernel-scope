"""KernelScope: Analytical GPU Roofline & Tensor-Core tile profiler."""

from .roofline import GPUSpec, GPU_PRESETS, KernelEstimate, analyze_gemm, sweep_tiles
from .svg_export import render_roofline_svg

__all__ = [
    "GPUSpec",
    "GPU_PRESETS",
    "KernelEstimate",
    "analyze_gemm",
    "render_roofline_svg",
    "sweep_tiles",
]
