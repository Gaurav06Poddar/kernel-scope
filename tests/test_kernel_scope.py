import xml.etree.ElementTree as ET

from kernel_scope.roofline import GPU_PRESETS, analyze_gemm, sweep_tiles
from kernel_scope.svg_export import render_roofline_svg


def test_roofline_larger_tiles_increase_arithmetic_intensity() -> None:
    gpu = GPU_PRESETS["H100_SXM"]
    small = analyze_gemm(gpu, 4096, 4096, 4096, bm=32, bn=32, bk=16)
    large = analyze_gemm(gpu, 4096, 4096, 4096, bm=128, bn=128, bk=32)
    assert large.arithmetic_intensity > small.arithmetic_intensity
    assert large.attainable_tflops >= small.attainable_tflops


def test_sweep_tiles_sorted_descending() -> None:
    gpu = GPU_PRESETS["B200"]
    res = sweep_tiles(gpu, precision="fp8")
    assert len(res) == 4
    assert res[0].attainable_tflops >= res[-1].attainable_tflops


def test_render_roofline_svg_is_valid_xml() -> None:
    gpu = GPU_PRESETS["H100_SXM"]
    ests = sweep_tiles(gpu)
    svg = render_roofline_svg(gpu, ests)
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert "KernelScope" in svg
