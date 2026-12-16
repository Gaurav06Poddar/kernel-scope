# KernelScope

**Analytical GPU Roofline & CUDA/Triton Tensor-Core Tile Profiler**

[Launch Live Roofline Explorer](https://gaurav06poddar.github.io/kernel-scope/)

<div align="center">
  <img src="./assets/roofline-telemetry.svg" alt="KernelScope GPU Roofline Telemetry" width="100%" />
</div>

## Highlights

- **Roofline & HBM Traffic Model** (`kernel_scope/roofline.py`): Computes arithmetic intensity (`FLOPs/Byte`), ridge points, compute- vs. memory-bound regimes, 3-stage shared-memory footprints, and tile-sweep rankings across `H100 SXM`, `B200`, `A100 SXM`, and `RTX 4090`.
- **Animated Roofline SVG** (`kernel_scope/svg_export.py`): Exports GitHub-safe log-log Roofline plots with animated kernel operating points.
- **Interactive Tile Explorer** (`docs/index.html`): Tune `BM`, `BN`, `BK`, precision (`FP16`/`FP8`), and GPU architecture to watch kernel placement glide across the Roofline in real time.

## Quickstart

```bash
python3 -m kernel_scope.cli --gpu H100_SXM --precision fp16 --out assets/roofline-telemetry.svg
pytest -v
```
