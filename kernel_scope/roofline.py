"""Analytical Roofline and shared-memory tiling model for GEMM/Attention kernels."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GPUSpec:
    """Hardware compute & HBM bandwidth limits."""

    name: str
    peak_tflops_fp16: float
    peak_tflops_fp8: float
    hbm_bw_tb_s: float
    smem_kb_per_sm: int

    def ridge_point(self, precision: str = "fp16") -> float:
        peak = self.peak_tflops_fp8 if precision == "fp8" else self.peak_tflops_fp16
        return round(peak / self.hbm_bw_tb_s, 2)


GPU_PRESETS: dict[str, GPUSpec] = {
    "H100_SXM": GPUSpec("H100 SXM", 989.0, 1979.0, 3.35, 228),
    "B200": GPUSpec("B200", 2250.0, 4500.0, 8.0, 228),
    "A100_SXM": GPUSpec("A100 SXM", 312.0, 624.0, 2.04, 164),
    "RTX_4090": GPUSpec("RTX 4090", 330.0, 660.0, 1.01, 100),
}


@dataclass(frozen=True)
class KernelEstimate:
    """Analytical performance estimate for one tiled GEMM configuration."""

    label: str
    bm: int
    bn: int
    bk: int
    precision: str
    arithmetic_intensity: float
    attainable_tflops: float
    smem_kb: float
    bound: str


def analyze_gemm(
    gpu: GPUSpec,
    m: int,
    n: int,
    k: int,
    bm: int = 128,
    bn: int = 128,
    bk: int = 32,
    precision: str = "fp16",
    stages: int = 3,
    label: str = "Tiled GEMM",
) -> KernelEstimate:
    """Estimate arithmetic intensity, shared-memory footprint, and Roofline TFLOPS."""
    if min(m, n, k, bm, bn, bk) <= 0:
        raise ValueError("Dimensions and tile sizes must be positive")
    elem_bytes = 1 if precision == "fp8" else 2
    flops = 2.0 * m * n * k

    # Tiled HBM traffic model: each CTA loads (BM*K + BN*K) and writes BM*BN
    grid_m = (m + bm - 1) // bm
    grid_n = (n + bn - 1) // bn
    bytes_hbm = grid_m * grid_n * ((bm * k + bn * k + bm * bn) * elem_bytes)
    ai = flops / max(1.0, float(bytes_hbm))

    peak = gpu.peak_tflops_fp8 if precision == "fp8" else gpu.peak_tflops_fp16
    mem_ceiling = ai * gpu.hbm_bw_tb_s
    attainable = min(peak, mem_ceiling)
    bound = "compute-bound" if mem_ceiling >= peak else "memory-bound"

    smem_kb = (stages * (bm * bk + bn * bk) * elem_bytes) / 1024.0
    if smem_kb > gpu.smem_kb_per_sm:
        attainable *= 0.65

    return KernelEstimate(
        label=label,
        bm=bm,
        bn=bn,
        bk=bk,
        precision=precision,
        arithmetic_intensity=round(ai, 2),
        attainable_tflops=round(attainable, 1),
        smem_kb=round(smem_kb, 1),
        bound=bound,
    )


def sweep_tiles(
    gpu: GPUSpec,
    m: int = 4096,
    n: int = 4096,
    k: int = 4096,
    precision: str = "fp16",
) -> list[KernelEstimate]:
    """Sweep common CTA tile shapes and rank by attainable TFLOPS."""
    candidates = [
        ("Naive 32x32x16", 32, 32, 16),
        ("Balanced 64x64x32", 64, 64, 32),
        ("TensorCore 128x128x32", 128, 128, 32),
        ("TensorCore 128x256x64", 128, 256, 64),
    ]
    results = [
        analyze_gemm(gpu, m, n, k, bm=bm, bn=bn, bk=bk, precision=precision, label=lbl)
        for lbl, bm, bn, bk in candidates
    ]
    return sorted(results, key=lambda r: r.attainable_tflops, reverse=True)
