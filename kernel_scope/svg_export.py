"""Animated SVG Roofline exporter for KernelScope."""

from __future__ import annotations

from html import escape
import math
from .roofline import GPUSpec, KernelEstimate


def render_roofline_svg(
    gpu: GPUSpec,
    estimates: list[KernelEstimate],
    precision: str = "fp16",
    width: int = 920,
    height: int = 400,
) -> str:
    """Render an animated log-log Roofline SVG for GPU kernel estimates."""
    pad_l, pad_r, pad_t, pad_b = 72, 42, 74, 52
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    peak = gpu.peak_tflops_fp8 if precision == "fp8" else gpu.peak_tflops_fp16
    min_ai, max_ai = 1.0, 1024.0
    min_tf, max_tf = 4.0, peak * 1.35

    def x_pos(ai: float) -> float:
        clamped = max(min_ai, min(max_ai, ai))
        return pad_l + (math.log2(clamped) / math.log2(max_ai)) * pw

    def y_pos(tf: float) -> float:
        clamped = max(min_tf, min(max_tf, tf))
        frac = (math.log10(clamped) - math.log10(min_tf)) / (math.log10(max_tf) - math.log10(min_tf))
        return pad_t + ph - frac * ph

    ridge_ai = peak / gpu.hbm_bw_tb_s
    rx, ry = x_pos(ridge_ai), y_pos(peak)
    x0, y0 = x_pos(min_ai), y_pos(min_ai * gpu.hbm_bw_tb_s)
    x1 = x_pos(max_ai)

    roof_d = f"M {x0:.1f} {y0:.1f} L {rx:.1f} {ry:.1f} L {x1:.1f} {ry:.1f}"

    dots: list[str] = []
    colors = ["#10b981", "#00f0ff", "#a855f7", "#f59e0b"]
    for idx, est in enumerate(estimates):
        cx = x_pos(est.arithmetic_intensity)
        cy = y_pos(est.attainable_tflops)
        c = colors[idx % len(colors)]
        dots.append(
            f'<g transform="translate({cx:.1f},{cy:.1f})">'
            f'<circle r="11" fill="{c}" fill-opacity="0.18"><animate attributeName="r" values="9;15;9" dur="{2.0 + idx*0.3:.1f}s" repeatCount="indefinite"/></circle>'
            f'<circle r="5.5" fill="{c}" stroke="#ffffff" stroke-width="1.2"/>'
            f'<text x="10" y="-8" fill="#f8fafc" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10">{escape(est.label)} ({est.attainable_tflops:.0f} TF)</text>'
            f"</g>"
        )

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="KernelScope GPU Roofline Profiler">
  <defs>
    <linearGradient id="rbg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#050811"/>
      <stop offset="100%" stop-color="#0b1222"/>
    </linearGradient>
    <linearGradient id="roofGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#00f0ff"/>
      <stop offset="100%" stop-color="#10b981"/>
    </linearGradient>
  </defs>
  <rect width="{width}" height="{height}" rx="14" fill="url(#rbg)" stroke="#1e293b" stroke-width="1.5"/>
  <text x="26" y="34" fill="#f8fafc" font-family="system-ui,-apple-system,Segoe UI,sans-serif" font-size="16" font-weight="700">KernelScope • {escape(gpu.name)} {precision.upper()} Roofline &amp; Tile Profiler</text>
  <text x="26" y="53" fill="#94a3b8" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11">peak={peak:.0f} TFLOPS • hbm_bw={gpu.hbm_bw_tb_s:.2f} TB/s • ridge={ridge_ai:.1f} FLOP/B</text>
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#334155" stroke-width="1.2"/>
  <line x1="{pad_l}" y1="{pad_t + ph}" x2="{pad_l + pw}" y2="{pad_t + ph}" stroke="#334155" stroke-width="1.2"/>
  <line x1="{rx:.1f}" y1="{pad_t}" x2="{rx:.1f}" y2="{pad_t + ph}" stroke="#475569" stroke-dasharray="4 4"/>
  <path id="roofPath" d="{roof_d}" fill="none" stroke="url(#roofGrad)" stroke-width="3" stroke-linecap="round"/>
  <circle r="3.5" fill="#ffffff">
    <animateMotion dur="3.4s" repeatCount="indefinite"><mpath href="#roofPath"/></animateMotion>
  </circle>
  {"".join(dots)}
  <text x="{pad_l + pw / 2:.1f}" y="{height - 16}" text-anchor="middle" fill="#64748b" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10">Arithmetic Intensity (FLOPs / Byte, log2) • Ridge Point = {ridge_ai:.1f}</text>
</svg>
'''
