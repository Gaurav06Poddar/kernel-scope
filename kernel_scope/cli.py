"""CLI for KernelScope Roofline & tile sweep SVG generation."""

from __future__ import annotations

import argparse
from pathlib import Path

from .roofline import GPU_PRESETS, sweep_tiles
from .svg_export import render_roofline_svg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render KernelScope Roofline SVG.")
    parser.add_argument("--gpu", choices=sorted(GPU_PRESETS), default="H100_SXM")
    parser.add_argument("--precision", choices=("fp16", "fp8"), default="fp16")
    parser.add_argument("--out", type=Path, default=Path("assets/roofline-telemetry.svg"))
    args = parser.parse_args(argv)

    gpu = GPU_PRESETS[args.gpu]
    ests = sweep_tiles(gpu, precision=args.precision)
    svg = render_roofline_svg(gpu, ests, precision=args.precision)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(svg, encoding="utf-8")
    print(f"Wrote {args.out} ({len(svg)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
