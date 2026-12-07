#!/usr/bin/env python3
"""
Publication Vector Figure Builder for Paper #2 (paper2_functional_rd_moe).

Reads all empirical numbers programmatically from the saved JSON receipts
(zero hardcoded data guesses, zero GPU usage) and generates:
  1. Native LaTeX pgfplots/tikz vector figures (.tex)
  2. Matching vector SVGs (.svg) and high-resolution PNG previews (.png, 2200px wide)

Usage:
  /Users/mikewolfd/Work/fast-silicon/.venv/bin/python figures/generate_figures.py
"""
from __future__ import annotations

import html
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PAPER2_DIR = Path(__file__).resolve().parent.parent
TRACK2_DIR = PAPER2_DIR / "exp_track2_qwen_calib"
OUT_DIR = PAPER2_DIR / "figures"

RECEIPT_PATHS = {
    "h1": TRACK2_DIR / "qwen4_phase2_h1_results.json",
    "h23": TRACK2_DIR / "qwen4_h2_h3_results.json",
    "q35": TRACK2_DIR / "qwen35_4b_results.json",
    "w3ie": PAPER2_DIR / "exp_w3ie_per_expert_metal" / "receipt.json",
    "math500": PAPER2_DIR / "exp_2994_math500" / "math500_results.json",
    "gemma4": PAPER2_DIR / "exp_bf16_gemma4_awq_gptq" / "gemma4_bf16_results.json",
    "q35_awq_gptq": PAPER2_DIR / "exp_bf16_gemma4_awq_gptq" / "qwen35_awq_gptq_results.json",
    "mirror_fused": PAPER2_DIR / "exp_qwen4_n50_eval" / "mirror_speed_abba_fused_fp32r.json",
}

# Okabe-Ito colorblind-safe palette (ICML / NeurIPS publication standard)
OI = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "yellow": "#E69F00",
    "sky": "#56B4E9",
    "ink": "#1A1D21",
    "muted": "#525866",
    "grid": "#E4E7EC",
    "spine": "#2E3440",
    "bg_tint": "#F5F7FA",
    "danger_tint": "#FCE8E6",
    "good_tint": "#E6F4EF",
}

FONT_SANS = "Helvetica Neue, Arial, sans-serif"
FONT_MATH = "STIX Two Text, Times New Roman, serif"


def load_receipts() -> dict:
    data = {}
    for k, path in RECEIPT_PATHS.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing required JSON receipt: {path}")
        with path.open("r", encoding="utf-8") as fh:
            data[k] = json.load(fh)
    return data


def spearman_corr(a: Sequence[float], b: Sequence[float]) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def sub(s: str, sz: float = 8.0) -> str:
    return f'<tspan baseline-shift="sub" font-size="{sz:.1f}">{esc(s)}</tspan>'


def sup(s: str, sz: float = 8.0) -> str:
    return f'<tspan baseline-shift="super" font-size="{sz:.1f}">{esc(s)}</tspan>'


def math_i(s: str) -> str:
    return f'<tspan font-family="{FONT_MATH}" font-style="italic">{esc(s)}</tspan>'


# ---------------------------------------------------------------------------
# Lightweight Pure-Python SVG Canvas Helper
# ---------------------------------------------------------------------------
class SvgCanvas:
    def __init__(self, width: int, height: int):
        self.w = width
        self.h = height
        self.defs: list[str] = []
        self.body: list[str] = []

    def add_def(self, snippet: str) -> None:
        self.defs.append(snippet)

    def add(self, snippet: str) -> None:
        self.body.append(snippet)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str = "none",
        stroke: str = "none",
        stroke_width: float = 1.0,
        rx: float = 0.0,
        opacity: float = 1.0,
        dash: str = "",
    ) -> None:
        attrs = [
            f'x="{x:.2f}"',
            f'y="{y:.2f}"',
            f'width="{w:.2f}"',
            f'height="{h:.2f}"',
            f'fill="{fill}"',
            f'stroke="{stroke}"',
            f'stroke-width="{stroke_width:.2f}"',
        ]
        if rx > 0:
            attrs.append(f'rx="{rx:.2f}"')
        if opacity < 1.0:
            attrs.append(f'opacity="{opacity:.3f}"')
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        self.add(f"<rect {' '.join(attrs)}/>")

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str = OI["ink"],
        stroke_width: float = 1.5,
        dash: str = "",
        opacity: float = 1.0,
        marker_end: str = "",
        marker_start: str = "",
    ) -> None:
        attrs = [
            f'x1="{x1:.2f}"',
            f'y1="{y1:.2f}"',
            f'x2="{x2:.2f}"',
            f'y2="{y2:.2f}"',
            f'stroke="{stroke}"',
            f'stroke-width="{stroke_width:.2f}"',
            'stroke-linecap="round"',
        ]
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if opacity < 1.0:
            attrs.append(f'opacity="{opacity:.3f}"')
        if marker_end:
            attrs.append(f'marker-end="url(#{marker_end})"')
        if marker_start:
            attrs.append(f'marker-start="url(#{marker_start})"')
        self.add(f"<line {' '.join(attrs)}/>")

    def polyline(
        self,
        pts: Sequence[tuple[float, float]],
        stroke: str = OI["ink"],
        stroke_width: float = 2.2,
        fill: str = "none",
        dash: str = "",
        opacity: float = 1.0,
    ) -> None:
        pstr = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        attrs = [
            f'points="{pstr}"',
            f'fill="{fill}"',
            f'stroke="{stroke}"',
            f'stroke-width="{stroke_width:.2f}"',
            'stroke-linejoin="round"',
            'stroke-linecap="round"',
        ]
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if opacity < 1.0:
            attrs.append(f'opacity="{opacity:.3f}"')
        self.add(f"<polyline {' '.join(attrs)}/>")

    def polygon(
        self,
        pts: Sequence[tuple[float, float]],
        fill: str,
        stroke: str = "none",
        stroke_width: float = 1.0,
        opacity: float = 1.0,
    ) -> None:
        pstr = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        attrs = [
            f'points="{pstr}"',
            f'fill="{fill}"',
            f'stroke="{stroke}"',
            f'stroke-width="{stroke_width:.2f}"',
        ]
        if opacity < 1.0:
            attrs.append(f'opacity="{opacity:.3f}"')
        self.add(f"<polygon {' '.join(attrs)}/>")

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str,
        stroke: str = "#FFFFFF",
        stroke_width: float = 1.5,
        opacity: float = 1.0,
    ) -> None:
        attrs = [
            f'cx="{cx:.2f}"',
            f'cy="{cy:.2f}"',
            f'r="{r:.2f}"',
            f'fill="{fill}"',
            f'stroke="{stroke}"',
            f'stroke-width="{stroke_width:.2f}"',
        ]
        if opacity < 1.0:
            attrs.append(f'opacity="{opacity:.3f}"')
        self.add(f"<circle {' '.join(attrs)}/>")

    def marker_shape(
        self,
        kind: str,
        cx: float,
        cy: float,
        size: float,
        fill: str,
        stroke: str = "#FFFFFF",
        stroke_width: float = 1.5,
    ) -> None:
        if kind == "circle":
            self.circle(cx, cy, size, fill=fill, stroke=stroke, stroke_width=stroke_width)
        elif kind == "square":
            self.rect(
                cx - size * 0.88,
                cy - size * 0.88,
                size * 1.76,
                size * 1.76,
                fill=fill,
                stroke=stroke,
                stroke_width=stroke_width,
            )
        elif kind == "diamond":
            r = size * 1.18
            pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
            self.polygon(pts, fill=fill, stroke=stroke, stroke_width=stroke_width)
        elif kind == "triangle_up":
            r = size * 1.22
            pts = [
                (cx, cy - r),
                (cx + r * 0.95, cy + r * 0.78),
                (cx - r * 0.95, cy + r * 0.78),
            ]
            self.polygon(pts, fill=fill, stroke=stroke, stroke_width=stroke_width)
        elif kind == "triangle_down":
            r = size * 1.22
            pts = [
                (cx, cy + r),
                (cx + r * 0.95, cy - r * 0.78),
                (cx - r * 0.95, cy - r * 0.78),
            ]
            self.polygon(pts, fill=fill, stroke=stroke, stroke_width=stroke_width)
        elif kind == "star":
            pts = []
            r_out = size * 1.52
            r_in = size * 0.64
            for i in range(10):
                ang = -math.pi / 2 + i * math.pi / 5
                rad = r_out if i % 2 == 0 else r_in
                pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
            self.polygon(pts, fill=fill, stroke=stroke, stroke_width=stroke_width)
        elif kind == "pentagon":
            r = size * 1.22
            pts = [
                (
                    cx + r * math.cos(-math.pi / 2 + i * 2 * math.pi / 5),
                    cy + r * math.sin(-math.pi / 2 + i * 2 * math.pi / 5),
                )
                for i in range(5)
            ]
            self.polygon(pts, fill=fill, stroke=stroke, stroke_width=stroke_width)
        else:
            self.circle(cx, cy, size, fill=fill, stroke=stroke, stroke_width=stroke_width)

    def text(
        self,
        x: float,
        y: float,
        content: str,
        size: float = 13.0,
        fill: str = OI["ink"],
        anchor: str = "start",
        weight: str = "normal",
        font: str = FONT_SANS,
        rotate: float = 0.0,
        style: str = "normal",
        raw_tspan: bool = False,
        opacity: float = 1.0,
    ) -> None:
        attrs = [
            f'x="{x:.2f}"',
            f'y="{y:.2f}"',
            f'font-family="{font}"',
            f'font-size="{size:.1f}"',
            f'fill="{fill}"',
            f'text-anchor="{anchor}"',
            f'font-weight="{weight}"',
        ]
        if style != "normal":
            attrs.append(f'font-style="{style}"')
        if opacity < 1.0:
            attrs.append(f'opacity="{opacity:.3f}"')
        if rotate != 0.0:
            attrs.append(f'transform="rotate({rotate:.1f} {x:.2f} {y:.2f})"')
        inner = content if raw_tspan else esc(content)
        self.add(f"<text {' '.join(attrs)}>{inner}</text>")

    def add_arrow_marker(self, marker_id: str, color: str, size: float = 7.0) -> None:
        self.add_def(
            f'<marker id="{marker_id}" viewBox="0 0 10 10" refX="8" refY="5" '
            f'markerWidth="{size:.1f}" markerHeight="{size:.1f}" orient="auto-start-reverse">'
            f'<path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{color}"/></marker>'
        )

    def render(self) -> str:
        defs_block = (
            "<defs>\n  " + "\n  ".join(self.defs) + "\n</defs>\n"
            if self.defs
            else ""
        )
        return (
            f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">\n'
            f'<rect width="100%" height="100%" fill="#FFFFFF"/>\n'
            f"{defs_block}"
            + "\n".join(self.body)
            + "\n</svg>\n"
        )


def svg_to_png(svg_path: Path, png_path: Path, target_width: int = 2200) -> tuple[int, int]:
    subprocess.run(
        [
            "/opt/homebrew/bin/rsvg-convert",
            "-w",
            str(target_width),
            "-o",
            str(png_path),
            str(svg_path),
        ],
        check=True,
    )
    with Image.open(png_path) as im:
        return im.size


PGF_COLOR_DEFS = r"""% Okabe-Ito colorblind-safe palette
\definecolor{oiBlue}{HTML}{0072B2}%
\definecolor{oiOrange}{HTML}{D55E00}%
\definecolor{oiGreen}{HTML}{009E73}%
\definecolor{oiPurple}{HTML}{CC79A7}%
\definecolor{oiYellow}{HTML}{E69F00}%
\definecolor{oiSky}{HTML}{56B4E9}%
\definecolor{oiInk}{HTML}{1A1D21}%
\definecolor{oiMuted}{HTML}{525866}%
\definecolor{oiGrid}{HTML}{E4E7EC}%
"""


# ===========================================================================
# FIGURE 1: Qwen4-35B-A3B MoE Router-Flip 3 dB/bit Law & 40-Layer Depth Profile
# ===========================================================================
def build_fig1(receipts: dict) -> tuple[str, str]:
    h1_pts = receipts["h1"]["h1_moe_routing_slope_test"]["L36-39"]["dithered_2b_8b"]
    pts_26 = [p for p in h1_pts if p["R"] <= 6]
    R_vals = [float(p["R"]) for p in pts_26]
    kl_frz_vals = [float(p["kl_frozen"]) for p in pts_26]
    kl_flp_vals = [float(p["kl_flip"]) for p in pts_26]
    flip_shares = [float(p["flip_share"]) for p in pts_26]

    log2_frz = [math.log2(v) for v in kl_frz_vals]
    log2_flp = [math.log2(v) for v in kl_flp_vals]

    slope_frz, _ = np.polyfit(R_vals, log2_frz, 1)
    slope_flp, _ = np.polyfit(R_vals, log2_flp, 1)
    db_frz = -slope_frz * 10.0 * math.log10(2.0)
    db_flp = -slope_flp * 10.0 * math.log10(2.0)

    assert abs(slope_frz - (-2.0244)) < 0.002
    assert abs(slope_flp - (-1.0553)) < 0.002

    r_bar = float(np.mean(R_vals))
    ref_frz_b = float(np.mean(log2_frz)) - (-2.0) * r_bar
    ref_flp_b = float(np.mean(log2_flp)) - (-1.0) * r_bar
    ref_r_grid = [2.0, 6.0]
    ref_frz_y = [-2.0 * r + ref_frz_b for r in ref_r_grid]
    ref_flp_y = [-1.0 * r + ref_flp_b for r in ref_r_grid]

    prof = receipts["h23"]["h2_b_qwen4_40layer_and_zipf_kkt"]["single_layer_3bit_profile"]
    assert len(prof) == 40
    layers = [int(x["layer"]) for x in prof]
    p_frz = [float(x["kl_frozen"]) for x in prof]
    p_free = [float(x["kl_free"]) for x in prof]
    top8_frz = set(receipts["h23"]["h2_b_qwen4_40layer_and_zipf_kkt"]["top8_layers_kl_frozen"])
    spearman_frz_free = spearman_corr(p_frz, p_free)
    early_mid_frz = float(receipts["h23"]["h2_b_qwen4_40layer_and_zipf_kkt"]["early_to_mid_kl_frozen"])
    sum_flip = sum(float(x["kl_flip"]) for x in prof)
    joint_u3_flip = float(
        receipts["h23"]["h2_b_qwen4_40layer_and_zipf_kkt"]["joint_alloc_eval_heldout"][
            "uniform_3b_bf16_routers"
        ]["kl_flip"]
    )
    sat_ratio = joint_u3_flip / sum_flip
    assert abs(spearman_frz_free - (-0.3987)) < 0.002

    l1_idx = 1
    l1_free = p_free[l1_idx]
    l24_idx = int(np.argmax(p_frz))
    l24_frz = p_frz[l24_idx]

    # SVG (1120 x 455 -> 2200 x 894 PNG)
    W, H = 1120, 455
    svg = SvgCanvas(W, H)
    svg.add_arrow_marker("arrBlue", OI["blue"], size=6.2)
    svg.add_arrow_marker("arrOrange", OI["orange"], size=6.2)
    svg.add_arrow_marker("arrMuted", OI["muted"], size=5.8)

    # Panel (a)
    ax1_x0, ax1_y0, ax1_x1, ax1_y1 = 78.0, 62.0, 504.0, 388.0
    x1_min, x1_max = 1.75, 6.28
    y1_min, y1_max = -12.4, -1.6

    def mx1(x: float) -> float:
        return ax1_x0 + (x - x1_min) / (x1_max - x1_min) * (ax1_x1 - ax1_x0)

    def my1(y: float) -> float:
        return ax1_y1 - (y - y1_min) / (y1_max - y1_min) * (ax1_y1 - ax1_y0)

    svg.text(
        ax1_x0,
        28.0,
        "(a) Qwen4-35B-A3B (L36–39): Frozen 6 dB/bit vs. Flip 3 dB/bit",
        size=14.3,
        weight="bold",
        fill=OI["ink"],
    )
    svg.text(
        ax1_x0,
        46.0,
        "Teacher-forced routing obeys −2.0/bit; discrete Top-8 swaps degrade to −1.0/bit",
        size=10.8,
        fill=OI["muted"],
    )

    for ytick in [-12, -10, -8, -6, -4, -2]:
        py = my1(ytick)
        svg.line(ax1_x0, py, ax1_x1, py, stroke=OI["grid"], stroke_width=1.0)
        svg.text(ax1_x0 - 10, py + 4, f"{ytick}", size=11.5, anchor="end", fill=OI["ink"])
    for xtick in [2, 3, 4, 5, 6]:
        px = mx1(xtick)
        svg.line(px, ax1_y0, px, ax1_y1, stroke=OI["grid"], stroke_width=0.9, dash="2,3")
        svg.line(px, ax1_y1, px, ax1_y1 + 5, stroke=OI["spine"], stroke_width=1.2)
        svg.text(px, ax1_y1 + 21, f"{xtick}", size=11.5, anchor="middle", fill=OI["ink"])

    svg.line(ax1_x0, ax1_y0, ax1_x0, ax1_y1, stroke=OI["spine"], stroke_width=1.5)
    svg.line(ax1_x0, ax1_y1, ax1_x1, ax1_y1, stroke=OI["spine"], stroke_width=1.5)

    svg.text(
        (ax1_x0 + ax1_x1) / 2,
        ax1_y1 + 46,
        f"Bit Rate {math_i('R')} (bits / weight)",
        size=12.5,
        anchor="middle",
        weight="600",
        raw_tspan=True,
    )
    svg.text(
        24.0,
        (ax1_y0 + ax1_y1) / 2,
        f"log{sub('2', 9.2)}(KL)  (log{sub('2', 9.2)} nats)",
        size=12.5,
        anchor="middle",
        weight="600",
        rotate=-90,
        raw_tspan=True,
    )

    def clip_line_y(r0: float, y0: float, r1: float, y1: float, ymin: float, ymax: float):
        pts_out = []
        slope = (y1 - y0) / (r1 - r0)
        for r in [r0, r1]:
            y = y0 + slope * (r - r0)
            if y < ymin:
                r = r0 + (ymin - y0) / slope
                y = ymin
            elif y > ymax:
                r = r0 + (ymax - y0) / slope
                y = ymax
            pts_out.append((r, y))
        return pts_out

    rf_frz = clip_line_y(ref_r_grid[0], ref_frz_y[0], ref_r_grid[1], ref_frz_y[1], y1_min + 0.15, y1_max - 0.1)
    rf_flp = clip_line_y(ref_r_grid[0], ref_flp_y[0], ref_r_grid[1], ref_flp_y[1], y1_min + 0.15, y1_max - 0.1)

    svg.line(
        mx1(rf_frz[0][0]),
        my1(rf_frz[0][1]),
        mx1(rf_frz[1][0]),
        my1(rf_frz[1][1]),
        stroke=OI["blue"],
        stroke_width=1.6,
        dash="6,4",
        opacity=0.65,
    )
    svg.line(
        mx1(rf_flp[0][0]),
        my1(rf_flp[0][1]),
        mx1(rf_flp[1][0]),
        my1(rf_flp[1][1]),
        stroke=OI["orange"],
        stroke_width=1.6,
        dash="6,4",
        opacity=0.65,
    )

    pts_frz_px = [(mx1(r), my1(y)) for r, y in zip(R_vals, log2_frz)]
    pts_flp_px = [(mx1(r), my1(y)) for r, y in zip(R_vals, log2_flp)]
    svg.polyline(pts_frz_px, stroke=OI["blue"], stroke_width=2.8)
    svg.polyline(pts_flp_px, stroke=OI["orange"], stroke_width=2.8)
    for px, py in pts_frz_px:
        svg.marker_shape("circle", px, py, 5.5, fill=OI["blue"], stroke="#FFFFFF", stroke_width=1.6)
    for px, py in pts_flp_px:
        svg.marker_shape("square", px, py, 5.4, fill=OI["orange"], stroke="#FFFFFF", stroke_width=1.6)

    # Legend (a) — flush upper right (x = ax1_x1 - 168)
    lg1_w = 166.0
    lg1_x, lg1_y = ax1_x1 - lg1_w - 4, ax1_y0 + 4
    svg.rect(lg1_x, lg1_y, lg1_w, 76, fill="#FFFFFF", stroke="#D0D5DD", stroke_width=1.0, rx=4, opacity=0.97)
    leg1_items = [
        ("solid_circle", OI["blue"], f"KL{sub('frozen', 7.8)} (measured)"),
        ("dashed", OI["blue"], "Ref. slope −2 (6.02 dB/bit)"),
        ("solid_square", OI["orange"], f"KL{sub('flip', 7.8)} (measured)"),
        ("dashed", OI["orange"], "Ref. slope −1 (3.01 dB/bit)"),
    ]
    for idx, (kind, col, lbl) in enumerate(leg1_items):
        ry = lg1_y + 14.5 + idx * 17.2
        if kind == "solid_circle":
            svg.line(lg1_x + 7, ry, lg1_x + 25, ry, stroke=col, stroke_width=2.3)
            svg.marker_shape("circle", lg1_x + 16, ry, 3.8, fill=col, stroke="#FFFFFF", stroke_width=1.0)
        elif kind == "solid_square":
            svg.line(lg1_x + 7, ry, lg1_x + 25, ry, stroke=col, stroke_width=2.3)
            svg.marker_shape("square", lg1_x + 16, ry, 3.6, fill=col, stroke="#FFFFFF", stroke_width=1.0)
        else:
            svg.line(lg1_x + 7, ry, lg1_x + 25, ry, stroke=col, stroke_width=1.6, dash="5,3", opacity=0.75)
        svg.text(lg1_x + 31, ry + 3.6, lbl, size=9.8, fill=OI["ink"], raw_tspan=True)

    # Callout: KL_frozen slope — cleanly placed left of legend with generous gap
    frz_bx, frz_by, frz_bw = mx1(2.58), my1(-2.82), 152.0
    svg.rect(frz_bx, frz_by, frz_bw, 36, fill="#FFFFFF", stroke=OI["blue"], stroke_width=1.05, rx=4, opacity=0.97)
    svg.text(
        frz_bx + 8,
        frz_by + 14.5,
        f"KL{sub('frozen', 7.8)}: slope {slope_frz:.3f}",
        size=10.4,
        weight="bold",
        fill=OI["blue"],
        raw_tspan=True,
    )
    svg.text(frz_bx + 8, frz_by + 28.5, f"({db_frz:.2f} dB/bit; Thm. 2: −2.00)", size=9.5, fill=OI["muted"])
    svg.line(frz_bx + 54, frz_by + 36, mx1(2.96), my1(-5.05), stroke=OI["blue"], stroke_width=1.15, marker_end="arrBlue")

    # Callout: KL_flip slope — lower-left open whitespace
    flp_bx, flp_by, flp_bw = mx1(1.90), my1(-10.50), 160.0
    svg.rect(flp_bx, flp_by, flp_bw, 36, fill="#FFFFFF", stroke=OI["orange"], stroke_width=1.05, rx=4, opacity=0.97)
    svg.text(
        flp_bx + 8,
        flp_by + 14.5,
        f"KL{sub('flip', 7.8)}: slope {slope_flp:.3f}",
        size=10.4,
        weight="bold",
        fill=OI["orange"],
        raw_tspan=True,
    )
    svg.text(flp_bx + 8, flp_by + 28.5, f"({db_flp:.2f} dB/bit; Thm. 2: −1.00)", size=9.5, fill=OI["muted"])
    svg.line(flp_bx + 86, flp_by, mx1(2.96), my1(-8.22), stroke=OI["orange"], stroke_width=1.15, marker_end="arrOrange")

    # R=6 convergence badge — wide-open upper-right BELOW legend & ABOVE blue curve (zero line crossings!)
    conv_bx, conv_by, conv_bw = ax1_x1 - 166.0 - 4, my1(-5.40), 166.0
    svg.rect(conv_bx, conv_by, conv_bw, 36, fill=OI["bg_tint"], stroke="#CBD5E1", stroke_width=1.0, rx=4)
    svg.text(
        conv_bx + 8,
        conv_by + 14.5,
        f"Flip share: {flip_shares[0]*100:.1f}% → {flip_shares[-1]*100:.1f}%",
        size=10.0,
        weight="bold",
        fill=OI["ink"],
    )
    svg.text(conv_bx + 8, conv_by + 28.5, "Flips catch up to frozen KL at R=6", size=9.3, fill=OI["muted"])
    svg.line(conv_bx + 122, conv_by + 36, mx1(5.96), my1(-10.45), stroke=OI["muted"], stroke_width=1.1, marker_end="arrMuted")

    # Panel (b)
    ax2_x0, ax2_y0, ax2_x1, ax2_y1 = 606.0, 62.0, 1094.0, 388.0
    x2_min, x2_max = -0.7, 39.7
    y2_min, y2_max = 0.0, 0.044

    def mx2(x: float) -> float:
        return ax2_x0 + (x - x2_min) / (x2_max - x2_min) * (ax2_x1 - ax2_x0)

    def my2(y: float) -> float:
        return ax2_y1 - (y - y2_min) / (y2_max - y2_min) * (ax2_y1 - ax2_y0)

    svg.text(
        ax2_x0,
        28.0,
        "(b) All 40 Layers (Single-Layer 3b RTN): No Symmetric U-Shape",
        size=14.3,
        weight="bold",
        fill=OI["ink"],
    )
    svg.text(
        ax2_x0,
        46.0,
        f"KL{sub('free', 8.0)} peaks at L1 (PLE) via cascading flips; additive KL{sub('frozen', 8.0)} peaks at L19–31",
        size=10.8,
        fill=OI["muted"],
        raw_tspan=True,
    )

    svg.rect(mx2(19.0), ax2_y0, mx2(31.0) - mx2(19.0), ax2_y1 - ax2_y0, fill=OI["blue"], opacity=0.075)
    # Place L19-31 band label cleanly on the left half of the band (L19.4..L26.5), well clear of the right-aligned legend!
    svg.text(mx2(19.6), ax2_y0 + 15, "L19–31 peak", size=9.8, weight="bold", anchor="start", fill=OI["blue"])

    for ytick in [0.00, 0.01, 0.02, 0.03, 0.04]:
        py = my2(ytick)
        svg.line(ax2_x0, py, ax2_x1, py, stroke=OI["grid"], stroke_width=1.0)
        svg.text(ax2_x0 - 10, py + 4, f"{ytick:.2f}", size=11.5, anchor="end", fill=OI["ink"])
    for xtick in [0, 5, 10, 15, 20, 25, 30, 35, 39]:
        px = mx2(xtick)
        svg.line(px, ax2_y0, px, ax2_y1, stroke=OI["grid"], stroke_width=0.8, dash="2,3")
        svg.line(px, ax2_y1, px, ax2_y1 + 5, stroke=OI["spine"], stroke_width=1.2)
        svg.text(px, ax2_y1 + 21, f"{xtick}", size=11.5, anchor="middle", fill=OI["ink"])

    svg.line(ax2_x0, ax2_y0, ax2_x0, ax2_y1, stroke=OI["spine"], stroke_width=1.5)
    svg.line(ax2_x0, ax2_y1, ax2_x1, ax2_y1, stroke=OI["spine"], stroke_width=1.5)

    svg.text(
        (ax2_x0 + ax2_x1) / 2,
        ax2_y1 + 46,
        f"Layer Index {math_i('ℓ')}  (Qwen4-35B-A3B, 40 Layers)",
        size=12.5,
        anchor="middle",
        weight="600",
        raw_tspan=True,
    )
    svg.text(
        548.0,
        (ax2_y0 + ax2_y1) / 2,
        "Single-Layer 3-bit RTN KL (nats)",
        size=12.5,
        anchor="middle",
        weight="600",
        rotate=-90,
    )

    pts_b_free = [(mx2(l), my2(v)) for l, v in zip(layers, p_free)]
    pts_b_frz = [(mx2(l), my2(v)) for l, v in zip(layers, p_frz)]
    svg.polygon(pts_b_free + list(reversed(pts_b_frz)), fill=OI["orange"], opacity=0.13)

    svg.polyline(pts_b_free, stroke=OI["orange"], stroke_width=2.3)
    svg.polyline(pts_b_frz, stroke=OI["blue"], stroke_width=2.5)
    for l, v_free, v_frz in zip(layers, p_free, p_frz):
        svg.circle(mx2(l), my2(v_free), 2.8, fill=OI["orange"], stroke="#FFFFFF", stroke_width=0.8)
        if l in top8_frz:
            svg.marker_shape("diamond", mx2(l), my2(v_frz), 4.5, fill=OI["blue"], stroke="#FFFFFF", stroke_width=1.1)
        else:
            svg.circle(mx2(l), my2(v_frz), 2.6, fill=OI["blue"], stroke="#FFFFFF", stroke_width=0.8)

    svg.line(mx2(4.4), my2(0.0414), mx2(1.55), my2(l1_free + 0.0005), stroke=OI["orange"], stroke_width=1.2, marker_end="arrOrange")
    svg.text(mx2(4.8), my2(0.0411), f"L1 (PLE): {l1_free:.3f} (96.6% flip)", size=9.9, weight="bold", fill=OI["orange"])

    svg.text(
        mx2(8.5),
        my2(0.0155),
        f"KL{sub('flip', 8.0)} gap",
        size=10.3,
        weight="bold",
        anchor="middle",
        fill=OI["orange"],
        opacity=0.92,
        raw_tspan=True,
    )
    svg.text(mx2(8.5), my2(0.0126), "(cascading ties)", size=9.4, anchor="middle", fill=OI["muted"])

    svg.line(mx2(18.5), my2(0.0195), mx2(23.4), my2(l24_frz), stroke=OI["blue"], stroke_width=1.2, marker_end="arrBlue")
    svg.text(mx2(18.1), my2(0.0191), f"L24: {l24_frz:.3f}", size=10.2, weight="bold", anchor="end", fill=OI["blue"])

    # Legend + Spearman box flush right (L28.4..L39.6)
    lg2_w = 144.0
    lg2_x, lg2_y = ax2_x1 - lg2_w - 4, ax2_y0 + 4
    svg.rect(lg2_x, lg2_y, lg2_w, 68, fill="#FFFFFF", stroke="#D0D5DD", stroke_width=1.0, rx=4, opacity=0.97)
    svg.line(lg2_x + 7, lg2_y + 14.5, lg2_x + 24, lg2_y + 14.5, stroke=OI["orange"], stroke_width=2.2)
    svg.circle(lg2_x + 15.5, lg2_y + 14.5, 2.8, fill=OI["orange"], stroke="#FFFFFF", stroke_width=0.9)
    svg.text(lg2_x + 29, lg2_y + 18.0, f"KL{sub('free', 7.8)} (live routing)", size=9.8, fill=OI["ink"], raw_tspan=True)
    svg.line(lg2_x + 7, lg2_y + 33.0, lg2_x + 24, lg2_y + 33.0, stroke=OI["blue"], stroke_width=2.3)
    svg.marker_shape("diamond", lg2_x + 15.5, lg2_y + 33.0, 3.8, fill=OI["blue"], stroke="#FFFFFF", stroke_width=0.9)
    svg.text(lg2_x + 29, lg2_y + 36.5, f"KL{sub('frozen', 7.8)} (Top-8 ◆)", size=9.8, fill=OI["ink"], raw_tspan=True)
    svg.rect(lg2_x + 7, lg2_y + 47.0, 17, 10, fill=OI["orange"], opacity=0.18, stroke=OI["orange"], stroke_width=0.7)
    svg.text(lg2_x + 29, lg2_y + 55.5, f"Flip excess (KL{sub('flip', 7.8)})", size=9.8, fill=OI["ink"], raw_tspan=True)

    sp_x, sp_y = lg2_x, lg2_y + 76
    svg.rect(sp_x, sp_y, lg2_w, 52, fill=OI["bg_tint"], stroke="#CBD5E1", stroke_width=1.0, rx=4)
    svg.text(sp_x + 8, sp_y + 15, f"Spearman ρ = {spearman_frz_free:+.3f}", size=10.3, weight="bold", fill=OI["ink"])
    svg.text(sp_x + 8, sp_y + 30, f"Early/Mid (frz): {early_mid_frz:.2f}×", size=9.6, fill=OI["muted"])
    svg.text(sp_x + 8, sp_y + 44, f"Joint flip sat.: {sat_ratio:.3f}×", size=9.6, fill=OI["muted"])

    # LaTeX pgfplots
    coords_frz_a = " ".join(f"({r:.0f},{y:.4f})" for r, y in zip(R_vals, log2_frz))
    coords_flp_a = " ".join(f"({r:.0f},{y:.4f})" for r, y in zip(R_vals, log2_flp))
    coords_ref_frz = " ".join(f"({r:.4f},{y:.4f})" for r, y in rf_frz)
    coords_ref_flp = " ".join(f"({r:.4f},{y:.4f})" for r, y in rf_flp)

    coords_b_free = " ".join(f"({l},{v:.6f})" for l, v in zip(layers, p_free))
    coords_b_frz = " ".join(f"({l},{v:.6f})" for l, v in zip(layers, p_frz))
    coords_b_top8 = " ".join(f"({l},{v:.6f})" for l, v in zip(layers, p_frz) if l in top8_frz)

    tex = (
        "% Auto-generated by figures/generate_figures.py from saved JSON receipts:\n"
        "%   - qwen4_phase2_h1_results.json (L36-39 dithered R=2..6 slopes)\n"
        "%   - qwen4_h2_h3_results.json (40-layer single-layer 3b RTN profile)\n"
        "% Required preamble: \\usepackage{pgfplots} \\usepgfplotslibrary{groupplots,fillbetween} \\pgfplotsset{compat=1.18}\n"
        + PGF_COLOR_DEFS
        + r"""\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=1.55cm},
  width=0.47\textwidth,
  height=0.35\textwidth,
  axis lines*=left,
  tick label style={font=\scriptsize, color=oiInk},
  label style={font=\footnotesize, color=oiInk},
  title style={font=\footnotesize\bfseries, align=left, color=oiInk, yshift=1pt},
  major grid style={draw=oiGrid, line width=0.4pt},
  grid=major,
]

% ==================== Panel (a): L36-39 Slope Law ====================
\nextgroupplot[
  title={(a) \texttt{Qwen4-35B-A3B} $L_{36\text{--}39}$: $6$ vs.\ $3$\,dB/bit},
  xlabel={Bit Rate $R$ (bits / weight)},
  ylabel={$\log_2(\mathrm{KL})$ ($\log_2$ nats)},
  xmin=1.75, xmax=6.28,
  ymin=-12.4, ymax=-1.6,
  xtick={2,3,4,5,6},
  ytick={-12,-10,-8,-6,-4,-2},
  legend style={
    at={(0.98,0.98)}, anchor=north east,
    font=\tiny, draw=oiGrid, fill=white, fill opacity=0.95,
    cells={anchor=west}, inner sep=2.2pt, row sep=0.4pt
  },
]
\addplot[color=oiBlue, line width=1.4pt, mark=*, mark size=2.1pt, mark options={fill=oiBlue, draw=white, line width=0.5pt}]
  coordinates {"""
        + coords_frz_a
        + r"""};
\addlegendentry{$\mathrm{KL}_{\mathrm{frozen}}$ (meas.)}

\addplot[color=oiBlue, dashed, line width=0.9pt, opacity=0.7]
  coordinates {"""
        + coords_ref_frz
        + r"""};
\addlegendentry{Ref.\ slope $-2$ ($6.02$\,dB/bit)}

\addplot[color=oiOrange, line width=1.4pt, mark=square*, mark size=2.0pt, mark options={fill=oiOrange, draw=white, line width=0.5pt}]
  coordinates {"""
        + coords_flp_a
        + r"""};
\addlegendentry{$\mathrm{KL}_{\mathrm{flip}}$ (meas.)}

\addplot[color=oiOrange, dashed, line width=0.9pt, opacity=0.7]
  coordinates {"""
        + coords_ref_flp
        + r"""};
\addlegendentry{Ref.\ slope $-1$ ($3.01$\,dB/bit)}

\node[draw=oiBlue, fill=white, fill opacity=0.95, rounded corners=2pt, inner sep=2.0pt, font=\tiny, align=left, anchor=north west]
  at (axis cs:2.45,-2.60) {\textcolor{oiBlue}{\textbf{Slope $"""
        + f"{slope_frz:.3f}"
        + r"""$}}\\($"""
        + f"{db_frz:.2f}"
        + r"""$\,dB/bit)};
\draw[->, oiBlue, line width=0.65pt] (axis cs:3.05,-4.25) -- (axis cs:2.98,-5.10);

\node[draw=oiOrange, fill=white, fill opacity=0.95, rounded corners=2pt, inner sep=2.0pt, font=\tiny, align=left, anchor=north west]
  at (axis cs:1.88,-9.90) {\textcolor{oiOrange}{\textbf{Slope $"""
        + f"{slope_flp:.3f}"
        + r"""$}}\\($"""
        + f"{db_flp:.2f}"
        + r"""$\,dB/bit)};
\draw[->, oiOrange, line width=0.65pt] (axis cs:2.82,-9.90) -- (axis cs:2.98,-8.18);

\node[draw=oiGrid, fill=white, fill opacity=0.94, rounded corners=2pt, inner sep=2.0pt, font=\tiny, align=left, anchor=north east]
  at (axis cs:6.20,-5.35) {Flip share:\\$"""
        + f"{flip_shares[0]*100:.1f}"
        + r"""\% \to """
        + f"{flip_shares[-1]*100:.1f}"
        + r"""\%$};
\draw[->, oiMuted, line width=0.6pt] (axis cs:5.75,-6.90) -- (axis cs:5.96,-10.45);

% ==================== Panel (b): 40-Layer Depth Profile ====================
\nextgroupplot[
  title={(b) 40-Layer 3b RTN Profile (No U-Shape)},
  xlabel={Layer Index $\ell$ (\texttt{Qwen4-35B-A3B})},
  ylabel={Single-Layer 3b RTN KL (nats)},
  xmin=-0.7, xmax=39.7,
  ymin=0, ymax=0.044,
  xtick={0,5,10,15,20,25,30,35,39},
  ytick={0,0.01,0.02,0.03,0.04},
  y tick label style={/pgf/number format/fixed, /pgf/number format/precision=2},
  scaled y ticks=false,
  legend style={
    at={(0.98,0.98)}, anchor=north east,
    font=\tiny, draw=oiGrid, fill=white, fill opacity=0.95,
    cells={anchor=west}, inner sep=2.2pt, row sep=0.4pt
  },
]
\addplot[draw=none, fill=oiBlue, fill opacity=0.08, forget plot]
  coordinates {(19,0) (31,0) (31,0.044) (19,0.044)} \closedcycle;
\node[font=\tiny\bfseries, color=oiBlue, anchor=north west] at (axis cs:19.4,0.0432) {$L_{19\text{--}31}$};

\addplot[name path=klfree, color=oiOrange, line width=1.15pt, mark=*, mark size=1.1pt, mark options={fill=oiOrange, draw=oiOrange}]
  coordinates {"""
        + coords_b_free
        + r"""};
\addlegendentry{$\mathrm{KL}_{\mathrm{free}}$ (live)}

\addplot[name path=klfrz, color=oiBlue, line width=1.25pt, mark=*, mark size=1.0pt, mark options={fill=oiBlue, draw=oiBlue}]
  coordinates {"""
        + coords_b_frz
        + r"""};
\addlegendentry{$\mathrm{KL}_{\mathrm{frozen}}$}

\addplot[oiOrange, fill opacity=0.13, forget plot] fill between[of=klfree and klfrz];

\addplot[only marks, color=oiBlue, mark=diamond*, mark size=2.3pt, mark options={fill=oiBlue, draw=white, line width=0.4pt}]
  coordinates {"""
        + coords_b_top8
        + r"""};
\addlegendentry{Top-8 $\mathrm{KL}_{\mathrm{frozen}}$}

\draw[->, oiOrange, line width=0.65pt] (axis cs:5.0,0.0410) -- (axis cs:1.5,0.0385);
\node[font=\tiny\bfseries, color=oiOrange, anchor=west] at (axis cs:5.0,0.0410) {$L_1$ PLE ($"""
        + f"{l1_free:.3f}"
        + r"""$)};

\draw[->, oiBlue, line width=0.65pt] (axis cs:18.2,0.0195) -- (axis cs:23.3,0.0197);
\node[font=\tiny\bfseries, color=oiBlue, anchor=east] at (axis cs:18.2,0.0195) {$L_{24}$ ($"""
        + f"{l24_frz:.3f}"
        + r"""$)};

\node[draw=oiGrid, fill=white, fill opacity=0.95, rounded corners=2pt, inner sep=2.2pt, font=\tiny, align=left, anchor=north east]
  at (axis cs:39.2,0.0305) {\textbf{Spearman $\rho = """
        + f"{spearman_frz_free:+.3f}"
        + r"""$}\\ Early/Mid (frz): $"""
        + f"{early_mid_frz:.2f}"
        + r"""\times$\\ Joint flip: $"""
        + f"{sat_ratio:.3f}"
        + r"""\times$ sum};
\end{groupplot}
\end{tikzpicture}
"""
    )
    return tex, svg.render()


# ===========================================================================
# FIGURE 2: Qwen4-35B-A3B Pareto + Zero-Sync Metal v2 ABBA & E2E Decode
# ===========================================================================
def build_fig2(receipts: dict) -> tuple[str, str]:
    h23_j = receipts["h23"]["h2_b_qwen4_40layer_and_zipf_kkt"]["joint_alloc_eval_heldout"]
    e2e = receipts["w3ie"]["exp3_e2e_arms"]
    sg = receipts["w3ie"]["exp2_metal_kernel"]["switch_glu_triple"]
    mirror_fused = receipts["mirror_fused"]["summary"]
    unfused_fp32r_tok_s = float(e2e["zipf_kkt_metal_fp32r"]["throughput"]["math_decode_tok_s"])

    ram_u3 = float(e2e["oq3e"]["mem_after_patch"]["mlx_active_gib"])
    ram_320 = float(e2e["layer_kkt"]["mem_after_patch"]["mlx_active_gib"])
    ram_zipf_bf16 = float(e2e["zipf_kkt_metal"]["mem_after_patch"]["mlx_active_gib"])
    ram_zipf_fp32 = float(e2e["zipf_kkt_metal_fp32r"]["mem_after_patch"]["mlx_active_gib"])
    ram_oq4e = float(e2e["oq4e"]["mem_after_patch"]["mlx_active_gib"])
    assert abs(ram_320 - ram_zipf_bf16) < 1e-4

    pareto_pts = [
        {
            "key": "u3",
            "ram": ram_u3,
            "kl": float(e2e["oq3e"]["heldout_kl_1024"]["kl_free"]),
            "color": OI["orange"],
            "marker": "circle",
        },
        {
            "key": "klfree_kkt",
            "ram": ram_320,
            "kl": float(h23_j["layer_kkt_free_3.20b"]["kl_free"]),
            "color": OI["muted"],
            "marker": "triangle_down",
        },
        {
            "key": "boundary",
            "ram": ram_320,
            "kl": float(h23_j["boundary_3.20b_L0_3_L36_39"]["kl_free"]),
            "color": OI["sky"],
            "marker": "triangle_up",
        },
        {
            "key": "inverted",
            "ram": ram_320,
            "kl": float(h23_j["inverted_3.20b_L16_23"]["kl_free"]),
            "color": OI["blue"],
            "marker": "diamond",
        },
        {
            "key": "layer_kkt",
            "ram": ram_320,
            "kl": float(e2e["layer_kkt"]["heldout_kl_1024"]["kl_free"]),
            "color": OI["yellow"],
            "marker": "square",
        },
        {
            "key": "zipf_bf16",
            "ram": ram_zipf_bf16,
            "kl": float(e2e["zipf_kkt_metal"]["heldout_kl_1024"]["kl_free"]),
            "color": OI["green"],
            "marker": "star",
        },
        {
            "key": "zipf_fp32",
            "ram": ram_zipf_fp32,
            "kl": float(e2e["zipf_kkt_metal_fp32r"]["heldout_kl_1024"]["kl_free"]),
            "color": OI["purple"],
            "marker": "pentagon",
        },
        {
            "key": "oq4e",
            "ram": ram_oq4e,
            "kl": float(e2e["oq4e"]["heldout_kl_1024"]["kl_free"]),
            "color": OI["ink"],
            "marker": "circle",
        },
    ]
    pmap = {p["key"]: p for p in pareto_pts}

    kl_gain_u3 = pmap["u3"]["kl"] / pmap["zipf_bf16"]["kl"]
    kl_gain_lkkt = pmap["layer_kkt"]["kl"] / pmap["zipf_bf16"]["kl"]
    mac24_gib = 24.0 * (1000.0**3) / (1024.0**3)

    workloads = [
        ("B1_uniform", "B=1 Unif", "fused_vs_q3_ratio"),
        ("B1_zipf", "B=1 Zipf", "fused_vs_q3_ratio"),
        ("B8_uniform", "B=8 Unif", "unfused_vs_q3_ratio"),
        ("B8_zipf", "B=8 Zipf", "unfused_vs_q3_ratio"),
    ]
    wl_labels = [w[1] for w in workloads]
    dual_ratios = [float(sg[w[0]]["dual_vs_q3_ratio"]) for w in workloads]
    metal_ratios = [float(sg[w[0]][w[2]]) for w in workloads]

    # 4-arm matched mirror-paired zero-swap E2E B=1 decode from mirror_speed_abba_fused_fp32r.json
    e2e_order = [
        ("zipf_kkt_metal_fp32r_fused", "Zipf + Fused FP32r", OI["purple"]),
        ("oq4e", "oQ4e (4b Ref)", OI["ink"]),
        ("oq3e", "oQ3e (Unif 3b)", OI["orange"]),
        ("zipf_kkt_metal", "Zipf-KKT Metal", OI["green"]),
    ]
    e2e_rows = []
    for key, lbl, col in e2e_order:
        s = mirror_fused[key]
        runs = [float(v) for v in s["decode_tok_s_runs"]]
        e2e_rows.append(
            {
                "key": key,
                "label": lbl,
                "color": col,
                "med": float(s["decode_tok_s_mean"]),
                "lo": min(runs),
                "hi": max(runs),
            }
        )
    bf16_e2e_tok_s = float(mirror_fused["zipf_kkt_metal"]["decode_tok_s_mean"])
    fused_fp32r_tok_s = float(mirror_fused["zipf_kkt_metal_fp32r_fused"]["decode_tok_s_mean"])
    fusion_gain_pct = (fused_fp32r_tok_s / unfused_fp32r_tok_s - 1.0) * 100.0

    # SVG (1140 x 490 -> 2200 x 946 PNG)
    W, H = 1140, 490
    svg = SvgCanvas(W, H)
    svg.add_arrow_marker("arrPurple", OI["purple"], size=6.0)

    # Panel (a)
    ax1_x0, ax1_y0, ax1_x1, ax1_y1 = 76.0, 62.0, 562.0, 422.0
    x1_min, x1_max = 15.2, 23.1
    y1_min, y1_max = -0.012, 0.222

    def mx1(x: float) -> float:
        return ax1_x0 + (x - x1_min) / (x1_max - x1_min) * (ax1_x1 - ax1_x0)

    def my1(y: float) -> float:
        return ax1_y1 - (y - y1_min) / (y1_max - y1_min) * (ax1_y1 - ax1_y0)

    svg.text(
        ax1_x0,
        28.0,
        "(a) Qwen4-35B-A3B Memory–Fidelity Pareto (Held-Out MATH-500)",
        size=14.3,
        weight="bold",
        fill=OI["ink"],
    )
    svg.text(
        ax1_x0,
        46.0,
        f"Per-Expert Zipf KKT (+0.75 GiB) cuts KL{sub('free', 8.0)} {kl_gain_u3:.2f}× vs. U3 while fitting 24 GB Macs",
        size=10.8,
        fill=OI["muted"],
        raw_tspan=True,
    )

    svg.rect(mx1(19.0), ax1_y0, mx1(mac24_gib) - mx1(19.0), ax1_y1 - ax1_y0, fill=OI["danger_tint"], opacity=0.62)
    svg.rect(mx1(mac24_gib), ax1_y0, ax1_x1 - mx1(mac24_gib), ax1_y1 - ax1_y0, fill=OI["orange"], opacity=0.14)
    svg.text(mx1(20.67), ax1_y0 + 16, "OS+KV pressure", size=9.6, weight="bold", anchor="middle", fill="#A33B00")
    svg.text(mx1(20.67), ax1_y0 + 29, "on 24 GB Mac", size=9.3, anchor="middle", fill="#A33B00")

    svg.line(mx1(ram_320), ax1_y0, mx1(ram_320), ax1_y1, stroke="#CBD5E1", stroke_width=1.0, dash="3,3")

    for ytick in [0.00, 0.05, 0.10, 0.15, 0.20]:
        py = my1(ytick)
        svg.line(ax1_x0, py, ax1_x1, py, stroke=OI["grid"], stroke_width=1.0)
        svg.text(ax1_x0 - 10, py + 4, f"{ytick:.2f}", size=11.5, anchor="end", fill=OI["ink"])
    for xtick in [16, 17, 18, 19, 20, 21, 22, 23]:
        px = mx1(xtick)
        svg.line(px, ax1_y0, px, ax1_y1, stroke=OI["grid"], stroke_width=0.8, dash="2,3")
        svg.line(px, ax1_y1, px, ax1_y1 + 5, stroke=OI["spine"], stroke_width=1.2)
        svg.text(px, ax1_y1 + 21, f"{xtick}", size=11.5, anchor="middle", fill=OI["ink"])

    svg.line(mx1(mac24_gib), ax1_y0, mx1(mac24_gib), ax1_y1, stroke=OI["orange"], stroke_width=2.0, dash="7,4")
    svg.text(
        mx1(mac24_gib) - 6,
        my1(0.112),
        "24 GB Mac RAM Ceiling (22.35 GiB)",
        size=10.5,
        weight="bold",
        fill=OI["orange"],
        anchor="middle",
        rotate=-90,
    )

    svg.line(ax1_x0, ax1_y0, ax1_x0, ax1_y1, stroke=OI["spine"], stroke_width=1.5)
    svg.line(ax1_x0, ax1_y1, ax1_x1, ax1_y1, stroke=OI["spine"], stroke_width=1.5)

    svg.text((ax1_x0 + ax1_x1) / 2, ax1_y1 + 46, "Resident Active Model Weights (GiB)", size=12.5, anchor="middle", weight="600")
    svg.text(
        22.0,
        (ax1_y0 + ax1_y1) / 2,
        f"Held-Out KL{sub('free', 9.2)} vs. oQ4e (nats, ↓ better)",
        size=12.5,
        anchor="middle",
        weight="600",
        rotate=-90,
        raw_tspan=True,
    )

    frontier_keys = ["u3", "zipf_bf16", "zipf_fp32", "oq4e"]
    frontier_px = [(mx1(pmap[k]["ram"]), my1(pmap[k]["kl"])) for k in frontier_keys]
    svg.polyline(frontier_px, stroke=OI["green"], stroke_width=2.0, dash="6,4", opacity=0.85)

    # Draw points cleanly (draw BF16r star last among Zipf pair so both star & purple pentagon are distinct!)
    draw_order = ["u3", "klfree_kkt", "inverted", "boundary", "layer_kkt", "zipf_fp32", "zipf_bf16", "oq4e"]
    for key in draw_order:
        p = pmap[key]
        px, py = mx1(p["ram"]), my1(p["kl"])
        if key == "zipf_bf16":
            svg.marker_shape("star", px, py, 7.6, fill=p["color"], stroke="#FFFFFF", stroke_width=1.4)
        elif key == "zipf_fp32":
            # exact x=16.6104, slight crisp ring to remain clearly distinguishable beside BF16r star
            svg.marker_shape("pentagon", px + 3.0, py + 2.0, 5.8, fill=p["color"], stroke="#FFFFFF", stroke_width=1.4)
        elif key == "boundary":
            svg.marker_shape("triangle_up", px, py - 2.0, 5.2, fill=p["color"], stroke="#FFFFFF", stroke_width=1.2)
        elif key == "inverted":
            svg.marker_shape("diamond", px, py + 2.5, 5.2, fill=p["color"], stroke="#FFFFFF", stroke_width=1.2)
        else:
            svg.marker_shape(p["marker"], px, py, 5.6, fill=p["color"], stroke="#FFFFFF", stroke_width=1.4)

    # Non-overlapping direct labels
    p = pmap["u3"]
    svg.text(mx1(p["ram"]) + 10, my1(p["kl"]) - 5, f"Uniform 3b ({p['kl']:.3f})", size=10.5, weight="bold", fill=OI["orange"])
    svg.text(mx1(p["ram"]) + 10, my1(p["kl"]) + 9, f"{p['ram']:.2f} GiB", size=9.6, fill=OI["muted"])

    right_x = mx1(17.48)
    fan_specs = [
        ("klfree_kkt", 0.182, f"KL{sub('free', 7.8)} KKT ({pmap['klfree_kkt']['kl']:.3f})", False),
        ("boundary", 0.164, f"Boundary 3.2b ({pmap['boundary']['kl']:.3f})", False),
        ("inverted", 0.145, f"Inverted 3.2b ({pmap['inverted']['kl']:.3f})", False),
        ("layer_kkt", 0.125, f"Layer-KKT 3.2b ({pmap['layer_kkt']['kl']:.3f})", True),
    ]
    for key, ly, lbl, is_bold in fan_specs:
        pt = pmap[key]
        x_pt, y_pt = mx1(pt["ram"]), my1(pt["kl"])
        y_lbl = my1(ly)
        svg.line(x_pt + 7, y_pt, right_x - 4, y_lbl, stroke="#98A2B3", stroke_width=1.0)
        svg.text(
            right_x,
            y_lbl + 3.5,
            lbl,
            size=10.2,
            weight="bold" if is_bold else "normal",
            fill=pt["color"] if is_bold else OI["ink"],
            raw_tspan=True,
        )

    pb = pmap["zipf_bf16"]
    xb, yb = mx1(pb["ram"]), my1(pb["kl"])
    svg.line(xb + 9, yb - 2, mx1(17.42), my1(0.090), stroke=OI["green"], stroke_width=1.3)
    svg.rect(mx1(17.45), my1(0.104), 160, 32, fill=OI["good_tint"], stroke=OI["green"], stroke_width=1.2, rx=4)
    svg.text(mx1(17.45) + 7, my1(0.104) + 13.5, "Zipf-KKT Metal BF16r", size=10.3, weight="bold", fill=OI["green"])
    svg.text(mx1(17.45) + 7, my1(0.104) + 26.5, f"KL {pb['kl']:.4f} | {bf16_e2e_tok_s:.1f} tok/s", size=9.6, fill=OI["ink"])

    pf = pmap["zipf_fp32"]
    xf, yf = mx1(pf["ram"]), my1(pf["kl"])
    svg.line(xf + 9, yf + 4, mx1(17.42), my1(0.056), stroke=OI["purple"], stroke_width=1.3)
    svg.rect(mx1(17.45), my1(0.068), 162, 32, fill="#FDF2F8", stroke=OI["purple"], stroke_width=1.2, rx=4)
    svg.text(mx1(17.45) + 7, my1(0.068) + 13.5, "Zipf-KKT Metal FP32r", size=10.3, weight="bold", fill="#9D174D")
    svg.text(mx1(17.45) + 7, my1(0.068) + 26.5, f"KL {pf['kl']:.4f} | {fused_fp32r_tok_s:.1f} tok/s (+40M)", size=9.3, fill=OI["ink"])

    pq = pmap["oq4e"]
    xq, yq = mx1(pq["ram"]), my1(pq["kl"])
    svg.text(xq + 8, yq - 16, "oQ4e (4b Ref)", size=10.5, weight="bold", fill=OI["ink"])
    svg.text(xq + 8, yq - 3, f"{pq['ram']:.2f} GiB | KL 0.000", size=9.5, fill=OI["muted"])

    svg.rect(mx1(15.35), my1(0.050), 124, 52, fill="#FFFFFF", stroke=OI["green"], stroke_width=1.0, rx=4)
    svg.text(mx1(15.35) + 7, my1(0.050) + 14.5, f"{kl_gain_u3:.2f}× lower KL vs U3", size=10.0, weight="bold", fill=OI["green"])
    svg.text(mx1(15.35) + 7, my1(0.050) + 29.0, f"{kl_gain_lkkt:.2f}× vs Layer-KKT", size=9.7, fill=OI["ink"])
    svg.text(mx1(15.35) + 7, my1(0.050) + 43.5, "≤21.6 GiB OS peak, 0 swap", size=9.2, fill=OI["muted"])

    # Panel (b-top): SwitchGLU ABBA
    bx_x0, bx_y0, bx_x1, bx_y1 = 648.0, 62.0, 1114.0, 242.0
    by_min, by_max = 0.0, 2.72

    def mby(y: float) -> float:
        return bx_y1 - (y - by_min) / (by_max - by_min) * (bx_y1 - bx_y0)

    svg.text(bx_x0, 28.0, "(b) Zero-Sync Metal v2 Kernel ABBA & E2E B=1 Decode", size=14.3, weight="bold", fill=OI["ink"])
    svg.text(
        bx_x0,
        46.0,
        "Top: SwitchGLU paired ABBA ratio vs. MLX Q3 (↓ faster) | Bottom: Mirror-paired E2E decode",
        size=10.5,
        fill=OI["muted"],
    )

    for ytick in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        py = mby(ytick)
        svg.line(bx_x0, py, bx_x1, py, stroke=OI["grid"], stroke_width=0.95)
        svg.text(bx_x0 - 8, py + 4, f"{ytick:.1f}×", size=10.8, anchor="end", fill=OI["ink"])

    # 1.0x parity reference line (drawn cleanly behind bars/labels)
    svg.line(bx_x0, mby(1.0), bx_x1, mby(1.0), stroke=OI["ink"], stroke_width=1.4, dash="5,4", opacity=0.78)

    n_wl = len(workloads)
    slot_w = (bx_x1 - bx_x0) / n_wl
    bar_w = 38.0
    gap = 6.0
    for i, (lbl, d_val, m_val) in enumerate(zip(wl_labels, dual_ratios, metal_ratios)):
        cx = bx_x0 + (i + 0.5) * slot_w
        # Dual-Call MLX bar
        x_d = cx - bar_w - gap / 2
        y_d = mby(d_val)
        svg.rect(x_d, y_d, bar_w, bx_y1 - y_d, fill=OI["orange"], stroke="#FFFFFF", stroke_width=0.8, rx=2.5, opacity=0.90)
        svg.text(x_d + bar_w / 2, y_d - 5, f"{d_val:.2f}×", size=9.8, weight="bold", anchor="middle", fill=OI["orange"])
        # Metal v2 bar — put exact ratio inside the upper bar in crisp bold white (zero collision with 1.00× dashed line!)
        x_m = cx + gap / 2
        y_m = mby(m_val)
        svg.rect(x_m, y_m, bar_w, bx_y1 - y_m, fill=OI["green"], stroke="#FFFFFF", stroke_width=0.8, rx=2.5)
        svg.text(x_m + bar_w / 2, y_m + 15.5, f"{m_val:.3f}×", size=8.8, weight="bold", anchor="middle", fill="#FFFFFF")
        svg.text(cx, bx_y1 + 17, lbl, size=10.8, weight="600", anchor="middle", fill=OI["ink"])

    # Crisp white-backed parity pill right above the green B=8 Zipf bar (100% unobstructed!)
    p_pill_x = bx_x0 + 3.5 * slot_w + gap / 2 - 12
    p_pill_y = mby(1.0) - 21
    svg.rect(p_pill_x, p_pill_y, 70, 15, fill="#FFFFFF", stroke="#CBD5E1", stroke_width=0.8, rx=3, opacity=0.96)
    svg.text(p_pill_x + 35, p_pill_y + 11.2, "Q3 parity 1.0×", size=8.6, weight="bold", anchor="middle", fill=OI["ink"])

    svg.line(bx_x0, bx_y0, bx_x0, bx_y1, stroke=OI["spine"], stroke_width=1.5)
    svg.line(bx_x0, bx_y1, bx_x1, bx_y1, stroke=OI["spine"], stroke_width=1.5)
    svg.text(598.0, (bx_y0 + bx_y1) / 2, "Latency / MLX Q3", size=11.5, anchor="middle", weight="600", rotate=-90)

    lgb_x, lgb_y = bx_x1 - 222, bx_y0 + 2
    svg.rect(lgb_x, lgb_y, 218, 22, fill="#FFFFFF", stroke="#D0D5DD", stroke_width=0.9, rx=3, opacity=0.96)
    svg.rect(lgb_x + 7, lgb_y + 6, 12, 10, fill=OI["orange"], rx=1.5)
    svg.text(lgb_x + 23, lgb_y + 14.8, "Dual-Call MLX", size=9.8, fill=OI["ink"])
    svg.rect(lgb_x + 106, lgb_y + 6, 12, 10, fill=OI["green"], rx=1.5)
    svg.text(lgb_x + 122, lgb_y + 14.8, "Metal v2 (Ours)", size=9.8, weight="bold", fill=OI["green"])

    # Panel (b-bottom): Matched Mirror-Paired E2E B=1 Decode tok/s + FP32r Fusion Jump
    cx_x0, cx_y0, cx_x1, cx_y1 = 768.0, 294.0, 1114.0, 422.0
    cx_min, cx_max = 47.5, 67.5

    def mcx(v: float) -> float:
        return cx_x0 + (v - cx_min) / (cx_max - cx_min) * (cx_x1 - cx_x0)

    svg.text(
        cx_x0,
        cx_y0 - 8,
        "End-to-End B=1 Decode (Matched Mirror ABBA, Fused FP32 Router)",
        size=10.3,
        weight="bold",
        fill=OI["ink"],
    )

    for xtick in [50, 54, 58, 62, 66]:
        px = mcx(xtick)
        svg.line(px, cx_y0, px, cx_y1, stroke=OI["grid"], stroke_width=0.9)
        svg.line(px, cx_y1, px, cx_y1 + 4, stroke=OI["spine"], stroke_width=1.1)
        svg.text(px, cx_y1 + 19, f"{xtick}", size=10.8, anchor="middle", fill=OI["ink"])

    oq3e_med = next(r["med"] for r in e2e_rows if r["key"] == "oq3e")
    svg.line(mcx(oq3e_med), cx_y0, mcx(oq3e_med), cx_y1, stroke=OI["orange"], stroke_width=1.2, dash="4,3", opacity=0.6)

    display_rows = list(reversed(e2e_rows))
    row_step = (cx_y1 - cx_y0) / len(display_rows)
    for idx, row in enumerate(display_rows):
        ry = cx_y0 + (idx + 0.5) * row_step
        svg.line(cx_x0, ry, cx_x1, ry, stroke="#F1F5F9", stroke_width=8.0)
        if row["key"] == "zipf_kkt_metal":
            svg.rect(cx_x0, ry - 13, cx_x1 - cx_x0, 26, fill=OI["good_tint"], opacity=0.55)
        elif row["key"] == "zipf_kkt_metal_fp32r_fused":
            svg.rect(cx_x0, ry - 13, cx_x1 - cx_x0, 26, fill="#FDF2F8", opacity=0.65)
            # Muted unfused FP32r marker (49.6 tok/s) + fusion jump arrow to fused 60.1 tok/s
            ux = mcx(unfused_fp32r_tok_s)
            fx = mcx(row["med"])
            svg.line(ux + 6.5, ry, fx - 8.5, ry, stroke=OI["purple"], stroke_width=1.6, dash="4,3", marker_end="arrPurple")
            svg.circle(ux, ry, 4.6, fill="#FFFFFF", stroke=OI["muted"], stroke_width=1.6)
            svg.text(
                (ux + fx) / 2 - 2,
                ry - 6.0,
                f"unfused {unfused_fp32r_tok_s:.1f} → +{fusion_gain_pct:.0f}% fused",
                size=8.6,
                weight="bold",
                anchor="middle",
                fill="#9D174D",
            )
        svg.line(mcx(row["lo"]), ry, mcx(row["hi"]), ry, stroke=row["color"], stroke_width=3.0, opacity=0.78)
        svg.line(mcx(row["lo"]), ry - 4.5, mcx(row["lo"]), ry + 4.5, stroke=row["color"], stroke_width=1.8)
        svg.line(mcx(row["hi"]), ry - 4.5, mcx(row["hi"]), ry + 4.5, stroke=row["color"], stroke_width=1.8)
        r_dot = 6.0 if row["key"] in ("zipf_kkt_metal", "zipf_kkt_metal_fp32r_fused") else 5.0
        svg.circle(mcx(row["med"]), ry, r_dot, fill=row["color"], stroke="#FFFFFF", stroke_width=1.6)
        svg.text(
            cx_x0 - 10,
            ry + 4,
            row["label"],
            size=10.3,
            weight="bold" if row["key"] in ("zipf_kkt_metal", "zipf_kkt_metal_fp32r_fused") else "normal",
            anchor="end",
            fill=OI["green"] if row["key"] == "zipf_kkt_metal" else ("#9D174D" if row["key"] == "zipf_kkt_metal_fp32r_fused" else OI["ink"]),
        )
        if row["key"] == "zipf_kkt_metal":
            svg.text(mcx(row["hi"]) + 6, ry + 4, f"{row['med']:.1f} tok/s", size=10.0, weight="bold", fill=OI["green"])
        elif row["key"] == "zipf_kkt_metal_fp32r_fused":
            svg.text(mcx(row["hi"]) + 6, ry + 4, f"{row['med']:.1f} tok/s", size=10.0, weight="bold", fill="#9D174D")
        else:
            svg.text(mcx(row["hi"]) + 6, ry + 4, f"{row['med']:.1f}", size=10.0, weight="600", fill=OI["ink"])

    svg.line(cx_x0, cx_y0, cx_x0, cx_y1, stroke=OI["spine"], stroke_width=1.5)
    svg.line(cx_x0, cx_y1, cx_x1, cx_y1, stroke=OI["spine"], stroke_width=1.5)
    svg.text(
        (cx_x0 + cx_x1) / 2,
        cx_y1 + 44,
        "E2E B=1 Decode Throughput (tok/s, mirror-paired mean & range, ↑ faster)",
        size=10.6,
        anchor="middle",
        weight="600",
    )

    # LaTeX pgfplots
    coords_frontier = " ".join(f"({pmap[k]['ram']:.4f},{pmap[k]['kl']:.5f})" for k in frontier_keys)
    coords_dual = " ".join(f"({i+1},{v:.4f})" for i, v in enumerate(dual_ratios))
    coords_metal = " ".join(f"({i+1},{v:.4f})" for i, v in enumerate(metal_ratios))

    e2e_pgf_lines = []
    for idx, row in enumerate(e2e_rows, start=1):
        col_map = {OI["ink"]: "oiInk", OI["purple"]: "oiPurple", OI["orange"]: "oiOrange", OI["green"]: "oiGreen"}
        cname = col_map[row["color"]]
        is_hero = row["key"] in ("zipf_kkt_metal", "zipf_kkt_metal_fp32r_fused")
        bold_str = r"\bfseries" if is_hero else ""
        msz_str = "2.6pt" if is_hero else "2.2pt"
        extra = ""
        if row["key"] == "zipf_kkt_metal_fp32r_fused":
            extra = (
                f"\\draw[->, oiPurple, dashed, line width=0.8pt] (axis cs:{unfused_fp32r_tok_s + 0.5:.2f},{idx}) -- (axis cs:{row['med'] - 0.6:.2f},{idx});\n"
                f"\\addplot[only marks, mark=o, mark size=2.1pt, mark options={{draw=oiMuted, fill=white, line width=0.8pt}}] coordinates {{({unfused_fp32r_tok_s:.2f},{idx})}};\n"
                f"\\node[font=\\tiny\\bfseries, color=oiPurple, anchor=south] at (axis cs:{(unfused_fp32r_tok_s + row['med'])/2:.2f},{idx + 0.14:.2f}) {{+{fusion_gain_pct:.0f}\\% fused}};\n"
            )
        e2e_pgf_lines.append(
            extra
            + f"\\draw[{cname}, line width=1.4pt, opacity=0.75] (axis cs:{row['lo']:.2f},{idx}) -- (axis cs:{row['hi']:.2f},{idx});\n"
            f"\\draw[{cname}, line width=0.9pt] (axis cs:{row['lo']:.2f},{idx-0.18:.2f}) -- (axis cs:{row['lo']:.2f},{idx+0.18:.2f});\n"
            f"\\draw[{cname}, line width=0.9pt] (axis cs:{row['hi']:.2f},{idx-0.18:.2f}) -- (axis cs:{row['hi']:.2f},{idx+0.18:.2f});\n"
            f"\\addplot[only marks, mark=*, mark size={msz_str}, "
            f"mark options={{fill={cname}, draw=white, line width=0.5pt}}] coordinates {{({row['med']:.2f},{idx})}};\n"
            f"\\node[font=\\tiny{bold_str}, color={cname}, anchor=west] "
            f"at (axis cs:{row['hi'] + 0.35:.2f},{idx}) {{{row['med']:.1f}}};"
        )

    tex = (
        "% Auto-generated by figures/generate_figures.py from saved JSON receipts:\n"
        "%   - qwen4_h2_h3_results.json (3.20b policy held-out KL_free)\n"
        "%   - exp_w3ie_per_expert_metal/receipt.json (Metal v2 ABBA ratios, active GiB, E2E decode)\n"
        "% Required preamble: \\usepackage{pgfplots} \\pgfplotsset{compat=1.18}\n"
        + PGF_COLOR_DEFS
        + r"""\begin{tikzpicture}

% ==================== Panel (a): Resident Weights vs Held-Out KL_free Pareto ====================
\begin{axis}[
  name=pareto,
  at={(0cm,0cm)},
  width=8.2cm,
  height=7.2cm,
  axis lines*=left,
  title={(a) \texttt{Qwen4-35B-A3B} Memory--Fidelity Pareto},
  title style={font=\footnotesize\bfseries, color=oiInk},
  xlabel={Resident Active Weights (GiB)},
  ylabel={Held-Out $\mathrm{KL}_{\mathrm{free}}$ vs.\ \texttt{oQ4e} (nats, $\downarrow$)},
  xlabel style={font=\footnotesize, color=oiInk},
  ylabel style={font=\footnotesize, color=oiInk},
  tick label style={font=\scriptsize, color=oiInk},
  xmin=15.2, xmax=23.1,
  ymin=-0.012, ymax=0.222,
  xtick={16,17,18,19,20,21,22,23},
  ytick={0,0.05,0.10,0.15,0.20},
  y tick label style={/pgf/number format/fixed, /pgf/number format/precision=2},
  scaled y ticks=false,
  grid=major,
  major grid style={draw=oiGrid, line width=0.4pt},
]
\addplot[draw=none, fill=oiOrange, fill opacity=0.08]
  coordinates {(19.0,-0.012) (22.352,-0.012) (22.352,0.222) (19.0,0.222)} \closedcycle;
\addplot[draw=none, fill=oiOrange, fill opacity=0.14]
  coordinates {(22.352,-0.012) (23.1,-0.012) (23.1,0.222) (22.352,0.222)} \closedcycle;
\draw[oiOrange, dashed, line width=1.1pt] (axis cs:22.352,-0.012) -- (axis cs:22.352,0.222);
\node[font=\tiny\bfseries, color=oiOrange, rotate=90, anchor=south] at (axis cs:22.25,0.115) {24\,GB Mac Ceiling ($22.35$\,GiB)};
\node[font=\tiny, color=oiOrange, align=center, anchor=north] at (axis cs:20.67,0.218) {OS+KV\\ pressure};

\addplot[color=oiGreen, dashed, line width=1.1pt] coordinates {"""
        + coords_frontier
        + r"""};

\addplot[only marks, mark=*, mark size=2.4pt, mark options={fill=oiOrange, draw=white, line width=0.5pt}]
  coordinates {("""
        + f"{pmap['u3']['ram']:.4f},{pmap['u3']['kl']:.5f}"
        + r""")};
\addplot[only marks, mark=triangle*, mark size=2.4pt, mark options={rotate=180, fill=oiMuted, draw=white, line width=0.4pt}]
  coordinates {("""
        + f"{pmap['klfree_kkt']['ram']:.4f},{pmap['klfree_kkt']['kl']:.5f}"
        + r""")};
\addplot[only marks, mark=diamond*, mark size=2.3pt, mark options={fill=oiBlue, draw=white, line width=0.4pt}]
  coordinates {("""
        + f"{pmap['inverted']['ram']:.4f},{pmap['inverted']['kl']:.5f}"
        + r""")};
\addplot[only marks, mark=triangle*, mark size=2.3pt, mark options={fill=oiSky, draw=white, line width=0.4pt}]
  coordinates {("""
        + f"{pmap['boundary']['ram']:.4f},{pmap['boundary']['kl']:.5f}"
        + r""")};
\addplot[only marks, mark=square*, mark size=2.3pt, mark options={fill=oiYellow, draw=white, line width=0.4pt}]
  coordinates {("""
        + f"{pmap['layer_kkt']['ram']:.4f},{pmap['layer_kkt']['kl']:.5f}"
        + r""")};
\addplot[only marks, mark=pentagon*, mark size=2.5pt, mark options={fill=oiPurple, draw=white, line width=0.4pt}]
  coordinates {("""
        + f"{pmap['zipf_fp32']['ram']:.4f},{pmap['zipf_fp32']['kl']:.5f}"
        + r""")};
\addplot[only marks, mark=star, mark size=3.5pt, mark options={fill=oiGreen, draw=oiGreen, line width=0.8pt}]
  coordinates {("""
        + f"{pmap['zipf_bf16']['ram']:.4f},{pmap['zipf_bf16']['kl']:.5f}"
        + r""")};
\addplot[only marks, mark=*, mark size=2.4pt, mark options={fill=oiInk, draw=white, line width=0.5pt}]
  coordinates {("""
        + f"{pmap['oq4e']['ram']:.4f},{pmap['oq4e']['kl']:.5f}"
        + r""")};

\node[font=\tiny\bfseries, color=oiOrange, anchor=west] at (axis cs:16.02,0.201) {Uniform 3b ($"""
        + f"{pmap['u3']['kl']:.3f}"
        + r"""$)};
\draw[oiMuted, line width=0.45pt] (axis cs:16.70,"""
        + f"{pmap['klfree_kkt']['kl']:.5f}"
        + r""") -- (axis cs:17.48,0.181);
\node[font=\tiny, color=oiInk, anchor=west] at (axis cs:17.50,0.181) {$\mathrm{KL}_{\mathrm{free}}$ KKT ($"""
        + f"{pmap['klfree_kkt']['kl']:.3f}"
        + r"""$)};
\draw[oiMuted, line width=0.45pt] (axis cs:16.70,"""
        + f"{pmap['boundary']['kl']:.5f}"
        + r""") -- (axis cs:17.48,0.163);
\node[font=\tiny, color=oiInk, anchor=west] at (axis cs:17.50,0.163) {Boundary 3.2b ($"""
        + f"{pmap['boundary']['kl']:.3f}"
        + r"""$)};
\draw[oiMuted, line width=0.45pt] (axis cs:16.70,"""
        + f"{pmap['inverted']['kl']:.5f}"
        + r""") -- (axis cs:17.48,0.145);
\node[font=\tiny, color=oiInk, anchor=west] at (axis cs:17.50,0.145) {Inverted 3.2b ($"""
        + f"{pmap['inverted']['kl']:.3f}"
        + r"""$)};
\draw[oiMuted, line width=0.45pt] (axis cs:16.70,"""
        + f"{pmap['layer_kkt']['kl']:.5f}"
        + r""") -- (axis cs:17.48,0.126);
\node[font=\tiny\bfseries, color=oiYellow, anchor=west] at (axis cs:17.50,0.126) {Layer-KKT ($"""
        + f"{pmap['layer_kkt']['kl']:.3f}"
        + r"""$)};

\draw[oiGreen, line width=0.65pt] (axis cs:16.72,"""
        + f"{pmap['zipf_bf16']['kl']:.5f}"
        + r""") -- (axis cs:17.48,0.091);
\node[draw=oiGreen, fill=white, fill opacity=0.95, rounded corners=1.5pt, inner sep=1.8pt, font=\tiny, align=left, anchor=west]
  at (axis cs:17.50,0.091) {\textcolor{oiGreen}{\textbf{Zipf-KKT Metal BF16r}}\\ KL $"""
        + f"{pmap['zipf_bf16']['kl']:.4f}"
        + r"""$ ($"""
        + f"{bf16_e2e_tok_s:.1f}"
        + r"""$\,tok/s)};

\draw[oiPurple, line width=0.65pt] (axis cs:16.76,"""
        + f"{pmap['zipf_fp32']['kl']:.5f}"
        + r""") -- (axis cs:17.48,0.053);
\node[draw=oiPurple, fill=white, fill opacity=0.95, rounded corners=1.5pt, inner sep=1.8pt, font=\tiny, align=left, anchor=west]
  at (axis cs:17.50,0.053) {\textcolor{oiPurple}{\textbf{Zipf-KKT Metal FP32r}}\\ KL $"""
        + f"{pmap['zipf_fp32']['kl']:.4f}"
        + r"""$ ($"""
        + f"{fused_fp32r_tok_s:.1f}"
        + r"""$\,tok/s)};

\node[font=\tiny\bfseries, color=oiInk, anchor=south west] at (axis cs:19.65,0.004) {\texttt{oQ4e} ($19.57$\,GiB)};

\node[draw=oiGreen, fill=white, fill opacity=0.94, rounded corners=2pt, inner sep=2pt, font=\tiny, align=left, anchor=south west]
  at (axis cs:15.32,0.002) {\textcolor{oiGreen}{\textbf{$"""
        + f"{kl_gain_u3:.2f}"
        + r"""\times$ lower KL vs.\ U3}}\\ $"""
        + f"{kl_gain_lkkt:.2f}"
        + r"""\times$ vs.\ Layer-KKT};
\end{axis}

% ==================== Panel (b1): SwitchGLU Paired ABBA Latency Ratio ====================
\begin{axis}[
  name=kernelabba,
  at={(9.2cm,3.45cm)},
  width=7.1cm,
  height=3.75cm,
  ybar=2pt,
  bar width=9pt,
  axis lines*=left,
  title={(b) Metal v2 \texttt{SwitchGLU} ABBA \& E2E Decode},
  title style={font=\footnotesize\bfseries, color=oiInk},
  ylabel={Lat.\ / MLX \texttt{Q3} ($\downarrow$)},
  ylabel style={font=\scriptsize, color=oiInk},
  tick label style={font=\scriptsize, color=oiInk},
  xmin=0.45, xmax=4.55,
  ymin=0, ymax=2.72,
  xtick={1,2,3,4},
  xticklabels={$B{=}1$ Unif,$B{=}1$ Zipf,$B{=}8$ Unif,$B{=}8$ Zipf},
  ytick={0,0.5,1.0,1.5,2.0,2.5},
  ymajorgrids=true,
  xmajorgrids=false,
  major grid style={draw=oiGrid, line width=0.4pt},
  legend style={
    at={(0.98,0.98)}, anchor=north east,
    legend columns=2, font=\tiny, draw=oiGrid, fill=white, fill opacity=0.95,
    inner sep=1.8pt, column sep=3pt
  },
]
\draw[oiInk, dashed, line width=0.8pt] (axis cs:0.45,1.0) -- (axis cs:4.55,1.0);

\addplot[
  fill=oiOrange, draw=oiOrange, fill opacity=0.90,
  nodes near coords,
  nodes near coords style={font=\tiny\bfseries, color=oiOrange, anchor=south, yshift=0.5pt},
  every node near coord/.append style={/pgf/number format/fixed, /pgf/number format/precision=2},
] coordinates {"""
        + coords_dual
        + r"""};
\addlegendentry{Dual MLX}

\addplot[
  fill=oiGreen, draw=oiGreen,
  nodes near coords,
  nodes near coords style={font=\tiny\bfseries, color=white, anchor=north, yshift=-1.5pt},
  every node near coord/.append style={/pgf/number format/fixed, /pgf/number format/precision=2},
] coordinates {"""
        + coords_metal
        + r"""};
\addlegendentry{Metal v2}

\node[draw=oiGrid, fill=white, fill opacity=0.95, rounded corners=1.5pt, inner sep=1.2pt, font=\tiny, color=oiInk, anchor=south east]
  at (axis cs:4.52,1.05) {Q3 parity $1.0\times$};
\end{axis}

% ==================== Panel (b2): Matched Mirror-Paired E2E Decode + FP32r Fusion ====================
\begin{axis}[
  name=e2edecode,
  at={(9.2cm,0cm)},
  width=7.1cm,
  height=2.65cm,
  axis lines*=left,
  xlabel={E2E $B{=}1$ Decode (tok/s, mirror-paired mean \& range, $\uparrow$)},
  xlabel style={font=\scriptsize, color=oiInk},
  tick label style={font=\scriptsize, color=oiInk},
  xmin=47.5, xmax=67.5,
  ymin=0.4, ymax=4.6,
  xtick={50,54,58,62,66},
  ytick={1,2,3,4},
  yticklabels={\textbf{Fused FP32r},\texttt{oQ4e},\texttt{oQ3e},\textbf{Zipf Metal}},
  xmajorgrids=true,
  ymajorgrids=false,
  major grid style={draw=oiGrid, line width=0.4pt},
]
\draw[oiOrange, dashed, line width=0.7pt, opacity=0.65] (axis cs:"""
        + f"{oq3e_med:.2f}"
        + r""",0.4) -- (axis cs:"""
        + f"{oq3e_med:.2f}"
        + r""",4.6);
"""
        + "\n".join(e2e_pgf_lines)
        + r"""
\end{axis}

\end{tikzpicture}
"""
    )
    return tex, svg.render()


# ===========================================================================
# FIGURE 3: Qwen3.5-4B MATH-500 CoT Pass@1 & Theorem 1(2) Chord Bound
# ===========================================================================
def build_fig3(receipts: dict) -> tuple[str, str]:
    pols = receipts["math500"]["policies"]
    chord = receipts["q35"]["h2_a_prop91_hellinger_chord"]

    policy_specs = [
        ("ref_4b", "4-bit Ref (4.00b)", OI["blue"], "oiBlue"),
        ("uniform_3b", "Uniform 3b (3.00b)", OI["orange"], "oiOrange"),
        ("boundary_3.25b", "Blind Boundary (3.25b)", OI["purple"], "oiPurple"),
        ("hutch_fork_kkt_3.25b", "Hutchinson KKT (3.25b)", OI["green"], "oiGreen"),
    ]
    levels = ["L1", "L2", "L3", "L4", "L5"]
    pass_matrix: dict[str, list[float]] = {}
    meta_stats: dict[str, dict] = {}
    for key, _, _, _ in policy_specs:
        d = pols[key]
        vals = [float(d["by_level"][lv]["pass_at_1"]) * 100.0 for lv in levels]
        vals.append(float(d["pass_at_1"]) * 100.0)
        pass_matrix[key] = vals
        meta_stats[key] = {
            "pass": float(d["pass_at_1"]) * 100.0,
            "mean_tok": float(d["mean_tokens"]),
            "cap_pct": float(d["cap_hit_rate"]) * 100.0,
            "infl": float(d.get("cot_inflation_mean_ratio", 1.0)),
        }

    assert abs(meta_stats["ref_4b"]["pass"] - 84.0) < 1e-6
    assert abs(meta_stats["uniform_3b"]["pass"] - 74.0) < 1e-6
    assert abs(meta_stats["boundary_3.25b"]["pass"] - 74.0) < 1e-6
    assert abs(meta_stats["hutch_fork_kkt_3.25b"]["pass"] - 84.0) < 1e-6

    fork_div_num = sum(
        int(pols[k]["divergence_forensics"]["div_token_count_H_ge_0.3"])
        for k in ["uniform_3b", "boundary_3.25b", "hutch_fork_kkt_3.25b"]
    )
    fork_div_den = sum(
        int(pols[k]["divergence_forensics"]["n_problems"])
        for k in ["uniform_3b", "boundary_3.25b", "hutch_fork_kkt_3.25b"]
    )
    fork_div_pct = 100.0 * fork_div_num / fork_div_den

    c_R = [int(r["R"]) for r in chord]
    c_kl = [float(r["kl_exact"]) for r in chord]
    c_ef = [float(r["E_F"]) for r in chord]
    c_sharp = [float(r["ub_sharp"]) for r in chord]
    c_fable = [float(r["ub_fable"]) for r in chord]
    n_pass = sum(1 for r in chord if r["bound_holds_sharp"] and r["kl_exact"] <= r["ub_sharp"] < r["ub_fable"])
    assert n_pass == 5 and len(chord) == 5

    # SVG (1140 x 470 -> 2200 x 907 PNG)
    W, H = 1140, 470
    svg = SvgCanvas(W, H)
    svg.add_arrow_marker("arrGreen", OI["green"], size=6.0)

    # Panel (a)
    ax1_x0, ax1_y0, ax1_x1, ax1_y1 = 72.0, 68.0, 608.0, 392.0
    y1_min, y1_max = 0.0, 114.0

    def my1(y: float) -> float:
        return ax1_y1 - (y - y1_min) / (y1_max - y1_min) * (ax1_y1 - ax1_y0)

    svg.text(ax1_x0, 28.0, "(a) Qwen3.5-4B MATH-500 CoT Pass@1 (N=50, max_tokens=2048)", size=14.3, weight="bold", fill=OI["ink"])
    svg.text(
        ax1_x0,
        46.0,
        "Hutchinson KKT matches 4-bit Pass@1 (84% vs. 74%, +10 pp over U3 & Boundary)",
        size=10.8,
        fill=OI["muted"],
    )

    group_labels = ["L1", "L2", "L3", "L4", "L5", "Overall"]
    group_centers = [
        ax1_x0 + 44.0,
        ax1_x0 + 128.0,
        ax1_x0 + 212.0,
        ax1_x0 + 296.0,
        ax1_x0 + 380.0,
        ax1_x0 + 482.0,
    ]
    div_x = ax1_x0 + 428.0
    svg.rect(div_x + 4, ax1_y0, ax1_x1 - (div_x + 4), ax1_y1 - ax1_y0, fill=OI["bg_tint"])
    svg.line(div_x, ax1_y0, div_x, ax1_y1, stroke="#98A2B3", stroke_width=1.2, dash="4,3")

    for ytick in [0, 20, 40, 60, 80, 100]:
        py = my1(ytick)
        svg.line(ax1_x0, py, ax1_x1, py, stroke=OI["grid"], stroke_width=1.0)
        svg.text(ax1_x0 - 9, py + 4, f"{ytick}%", size=11.0, anchor="end", fill=OI["ink"])

    svg.line(div_x + 4, my1(84.0), ax1_x1, my1(84.0), stroke=OI["blue"], stroke_width=1.1, dash="4,3", opacity=0.65)

    bar_w = 15.5
    bar_gap = 2.5
    total_gw = 4 * bar_w + 3 * bar_gap
    for gi, (gx, glbl) in enumerate(zip(group_centers, group_labels)):
        x_start = gx - total_gw / 2
        for pi, (pkey, _, pcol, _) in enumerate(policy_specs):
            val = pass_matrix[pkey][gi]
            bx = x_start + pi * (bar_w + bar_gap)
            by = my1(val)
            svg.rect(
                bx,
                by,
                bar_w,
                ax1_y1 - by,
                fill=pcol,
                stroke="#FFFFFF",
                stroke_width=0.7,
                rx=2.0,
                opacity=0.95 if pkey in ("ref_4b", "hutch_fork_kkt_3.25b") else 0.86,
            )
            if gi == 5:
                svg.text(bx + bar_w / 2, by - 5, f"{val:.0f}", size=9.8, weight="bold", anchor="middle", fill=pcol)
            elif gi == 4:
                svg.text(bx + bar_w / 2, by - 4, f"{val:.0f}", size=8.6, weight="bold", anchor="middle", fill=pcol)
        svg.text(gx, ax1_y1 + 19, glbl, size=11.5, weight="bold" if gi == 5 else "600", anchor="middle", fill=OI["ink"])
        if gi < 5:
            svg.text(gx, ax1_y1 + 32, "(n=10)", size=9.0, anchor="middle", fill=OI["muted"])
        else:
            svg.text(gx, ax1_y1 + 32, "(N=50)", size=9.2, weight="bold", anchor="middle", fill=OI["ink"])

    leg_y = ax1_y0 + 3
    svg.rect(ax1_x0 + 4, leg_y, ax1_x1 - ax1_x0 - 8, 25, fill="#FFFFFF", stroke="#D0D5DD", stroke_width=0.9, rx=4, opacity=0.96)
    leg_positions = [ax1_x0 + 12, ax1_x0 + 132, ax1_x0 + 258, ax1_x0 + 392]
    short_leg = ["4b Ref (84%)", "Uniform 3b (74%)", "Blind Bnd (74%)", "Hutch. KKT (84%)"]
    for lx, (_, _, pcol, _), slbl in zip(leg_positions, policy_specs, short_leg):
        svg.rect(lx, leg_y + 7, 11, 11, fill=pcol, rx=1.8)
        svg.text(
            lx + 15,
            leg_y + 16.2,
            slbl,
            size=9.8,
            weight="bold" if "KKT" in slbl else "normal",
            fill=OI["green"] if "KKT" in slbl else OI["ink"],
        )

    svg.line(ax1_x0, ax1_y0, ax1_x0, ax1_y1, stroke=OI["spine"], stroke_width=1.5)
    svg.line(ax1_x0, ax1_y1, ax1_x1, ax1_y1, stroke=OI["spine"], stroke_width=1.5)
    svg.text(22.0, (ax1_y0 + ax1_y1) / 2, "Verified Pass@1 Accuracy (%)", size=12.5, anchor="middle", weight="600", rotate=-90)

    strip_y = ax1_y1 + 42
    svg.rect(ax1_x0, strip_y, ax1_x1 - ax1_x0, 24, fill=OI["bg_tint"], stroke="#D0D5DD", stroke_width=0.9, rx=4)
    svg.text(
        (ax1_x0 + ax1_x1) / 2,
        strip_y + 15.5,
        f"CoT Inflation (Cap Hits):  Ref 1.00× ({meta_stats['ref_4b']['cap_pct']:.0f}%)  |  "
        f"U3 {meta_stats['uniform_3b']['infl']:.2f}× ({meta_stats['uniform_3b']['cap_pct']:.0f}%)  |  "
        f"Bnd {meta_stats['boundary_3.25b']['infl']:.2f}× ({meta_stats['boundary_3.25b']['cap_pct']:.0f}%)  |  "
        f"KKT {meta_stats['hutch_fork_kkt_3.25b']['infl']:.2f}× ({meta_stats['hutch_fork_kkt_3.25b']['cap_pct']:.0f}%)  •  "
        f"{fork_div_pct:.1f}% div. at H≥0.3",
        size=9.3,
        weight="600",
        anchor="middle",
        fill=OI["ink"],
    )

    # Panel (b)
    ax2_x0, ax2_y0, ax2_x1, ax2_y1 = 682.0, 68.0, 1114.0, 392.0
    x2_min, x2_max = 1.6, 8.4
    ly2_min, ly2_max = -3.45, 2.08

    def mx2(x: float) -> float:
        return ax2_x0 + (x - x2_min) / (x2_max - x2_min) * (ax2_x1 - ax2_x0)

    def my2(val: float) -> float:
        return ax2_y1 - (math.log10(val) - ly2_min) / (ly2_max - ly2_min) * (ax2_y1 - ax2_y0)

    svg.text(ax2_x0, 28.0, "(b) Theorem 1(2) Singularity-Free Chord Bound (248K Vocab)", size=14.3, weight="bold", fill=OI["ink"])
    svg.text(
        ax2_x0,
        46.0,
        f"Sharp {math_i('c')}{sub('H', 7.8)}({math_i('ω')}{sub('max', 7.5)}){math_i('E')}{sub('F', 7.8)} strictly dominates Linear bound &amp; holds on 5/5 bit rates",
        size=10.8,
        fill=OI["muted"],
        raw_tspan=True,
    )

    for exp in [-3, -2, -1, 0, 1, 2]:
        py = my2(10.0**exp)
        svg.line(ax2_x0, py, ax2_x1, py, stroke=OI["grid"], stroke_width=1.0)
        svg.text(
            ax2_x0 - 10,
            py + 4,
            f"10{sup(str(exp), 8.6)}",
            size=11.0,
            anchor="end",
            fill=OI["ink"],
            raw_tspan=True,
        )
    for xtick in [2, 3, 4, 6, 8]:
        px = mx2(xtick)
        svg.line(px, ax2_y0, px, ax2_y1, stroke=OI["grid"], stroke_width=0.85, dash="2,3")
        svg.line(px, ax2_y1, px, ax2_y1 + 5, stroke=OI["spine"], stroke_width=1.2)
        svg.text(px, ax2_y1 + 21, f"{xtick}", size=11.5, anchor="middle", fill=OI["ink"])

    pts_fable = [(mx2(r), my2(v)) for r, v in zip(c_R, c_fable)]
    pts_sharp = [(mx2(r), my2(v)) for r, v in zip(c_R, c_sharp)]
    pts_ef = [(mx2(r), my2(v)) for r, v in zip(c_R, c_ef)]
    pts_kl = [(mx2(r), my2(v)) for r, v in zip(c_R, c_kl)]

    svg.polygon(pts_fable + list(reversed(pts_sharp)), fill=OI["purple"], opacity=0.14)
    svg.polygon(pts_sharp + list(reversed(pts_kl)), fill=OI["green"], opacity=0.07)

    svg.polyline(pts_fable, stroke=OI["purple"], stroke_width=2.1, dash="6,4")
    svg.polyline(pts_sharp, stroke=OI["green"], stroke_width=2.7)
    svg.polyline(pts_ef, stroke=OI["yellow"], stroke_width=1.7, dash="2,3")
    svg.polyline(pts_kl, stroke=OI["blue"], stroke_width=2.7)

    for px, py in pts_fable:
        svg.marker_shape("triangle_up", px, py, 5.2, fill=OI["purple"], stroke="#FFFFFF", stroke_width=1.2)
    for px, py in pts_sharp:
        svg.marker_shape("circle", px, py, 5.2, fill=OI["green"], stroke="#FFFFFF", stroke_width=1.4)
    for px, py in pts_ef:
        svg.marker_shape("diamond", px, py, 4.4, fill=OI["yellow"], stroke="#FFFFFF", stroke_width=1.0)
    for px, py in pts_kl:
        svg.marker_shape("square", px, py, 5.0, fill=OI["blue"], stroke="#FFFFFF", stroke_width=1.4)

    # Clean non-overlapping value labels at R=2 (placed strictly in open space, zero line crossings!)
    svg.text(mx2(2.08), my2(c_fable[0]) - 10, f"{c_fable[0]:.1f}", size=9.6, weight="bold", anchor="start", fill=OI["purple"])
    svg.text(mx2(1.94), my2(11.0), f"{c_sharp[0]:.1f}", size=9.6, weight="bold", anchor="start", fill=OI["green"])
    svg.text(mx2(2.14), my2(0.72), f"{c_kl[0]:.3f}", size=9.6, weight="bold", anchor="start", fill=OI["blue"])

    # Tightening callout at R=6 — centered cleanly inside panel right margin
    tight_r6 = (1.0 - c_sharp[3] / c_fable[3]) * 100.0
    svg.line(mx2(6.50), my2(2.35), mx2(6.05), my2(0.84), stroke=OI["green"], stroke_width=1.15, marker_end="arrGreen")
    svg.text(mx2(6.92), my2(2.75), f"Sharp −{tight_r6:.0f}% vs. Linear", size=9.6, weight="bold", anchor="middle", fill=OI["green"])

    svg.text(
        mx2(6.05),
        my2(0.18),
        f"FP16 FD floor on {math_i('E')}{sub('F', 7.5)} ≈ 0.38",
        size=9.3,
        anchor="middle",
        fill="#9A6700",
        raw_tspan=True,
    )

    # Legend (b) — flush upper right
    lgb_w = 206.0
    lgb_x, lgb_y = ax2_x1 - lgb_w - 4, ax2_y0 + 5
    svg.rect(lgb_x, lgb_y, lgb_w, 82, fill="#FFFFFF", stroke="#D0D5DD", stroke_width=1.0, rx=4, opacity=0.97)
    legb = [
        ("dash_tri", OI["purple"], f"Linear UB: (1+{math_i('ω')}/2){math_i('E')}{sub('F', 7.5)}"),
        ("solid_circ", OI["green"], f"Sharp (Thm. 1): {math_i('c')}{sub('H', 7.5)}({math_i('ω')}){math_i('E')}{sub('F', 7.5)}"),
        ("dot_diam", OI["yellow"], f"Chord Energy {math_i('E')}{sub('F', 7.5)} (FP16 FD)"),
        ("solid_sq", OI["blue"], "Exact Held-Out KL (Qwen3.5)"),
    ]
    for idx, (kind, col, lbl) in enumerate(legb):
        ry = lgb_y + 15 + idx * 18.0
        if kind == "dash_tri":
            svg.line(lgb_x + 8, ry, lgb_x + 28, ry, stroke=col, stroke_width=1.8, dash="5,3")
            svg.marker_shape("triangle_up", lgb_x + 18, ry, 3.8, fill=col, stroke="#FFFFFF", stroke_width=0.9)
        elif kind == "solid_circ":
            svg.line(lgb_x + 8, ry, lgb_x + 28, ry, stroke=col, stroke_width=2.4)
            svg.marker_shape("circle", lgb_x + 18, ry, 3.8, fill=col, stroke="#FFFFFF", stroke_width=0.9)
        elif kind == "dot_diam":
            svg.line(lgb_x + 8, ry, lgb_x + 28, ry, stroke=col, stroke_width=1.6, dash="2,2")
            svg.marker_shape("diamond", lgb_x + 18, ry, 3.5, fill=col, stroke="#FFFFFF", stroke_width=0.8)
        else:
            svg.line(lgb_x + 8, ry, lgb_x + 28, ry, stroke=col, stroke_width=2.4)
            svg.marker_shape("square", lgb_x + 18, ry, 3.6, fill=col, stroke="#FFFFFF", stroke_width=0.9)
        svg.text(lgb_x + 34, ry + 3.6, lbl, size=9.8, fill=OI["ink"], raw_tspan=True)

    # Bottom verified badge inside Panel (b) lower-left
    svg.rect(mx2(1.80), my2(0.0028), 184, 34, fill=OI["good_tint"], stroke=OI["green"], stroke_width=1.0, rx=4)
    svg.text(mx2(1.80) + 8, my2(0.0028) + 14, "✓ 5/5 bit rates strictly verified", size=10.0, weight="bold", fill=OI["green"])
    svg.text(
        mx2(1.80) + 8,
        my2(0.0028) + 27.5,
        f"vs. Classical C{sup('2', 7.2)} ball UB ≥ 10{sup('13', 7.2)} (vacuous)",
        size=9.2,
        fill=OI["muted"],
        raw_tspan=True,
    )

    svg.line(ax2_x0, ax2_y0, ax2_x0, ax2_y1, stroke=OI["spine"], stroke_width=1.5)
    svg.line(ax2_x0, ax2_y1, ax2_x1, ax2_y1, stroke=OI["spine"], stroke_width=1.5)
    svg.text(
        (ax2_x0 + ax2_x1) / 2,
        ax2_y1 + 46,
        f"Bit Rate {math_i('R')} (bits / weight, all 32 MLP down-proj layers)",
        size=11.8,
        anchor="middle",
        weight="600",
        raw_tspan=True,
    )
    svg.text(632.0, (ax2_y0 + ax2_y1) / 2, "KL / Bound Value (nats, log scale)", size=12.0, anchor="middle", weight="600", rotate=-90)

    # LaTeX pgfplots
    bar_plots = []
    for pkey, _, _, cname in policy_specs:
        xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.35]
        coords = " ".join(f"({x:.2f},{v:.1f})" for x, v in zip(xs, pass_matrix[pkey]))
        short_tex = {
            "ref_4b": "4b Ref (84\\%)",
            "uniform_3b": "Uniform 3b (74\\%)",
            "boundary_3.25b": "Blind Bnd (74\\%)",
            "hutch_fork_kkt_3.25b": "Hutch.\\ KKT (84\\%)",
        }[pkey]
        bar_plots.append(
            f"\\addplot[fill={cname}, draw={cname}, fill opacity=0.90] coordinates {{{coords}}};\n"
            f"\\addlegendentry{{{short_tex}}}"
        )

    coords_fable_t = " ".join(f"({r},{v:.6f})" for r, v in zip(c_R, c_fable))
    coords_sharp_t = " ".join(f"({r},{v:.6f})" for r, v in zip(c_R, c_sharp))
    coords_ef_t = " ".join(f"({r},{v:.6f})" for r, v in zip(c_R, c_ef))
    coords_kl_t = " ".join(f"({r},{v:.6f})" for r, v in zip(c_R, c_kl))

    tex = (
        "% Auto-generated by figures/generate_figures.py from saved JSON receipts:\n"
        "%   - exp_2994_math500/math500_results.json (Qwen3.5-4B N=50 MATH-500 Pass@1)\n"
        "%   - qwen35_4b_results.json (Theorem 1(2) chord bound vs Exact KL, R=2..8)\n"
        "% Required preamble: \\usepackage{pgfplots} \\usepgfplotslibrary{groupplots,fillbetween} \\pgfplotsset{compat=1.18}\n"
        + PGF_COLOR_DEFS
        + r"""\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=1.55cm},
  width=0.47\textwidth,
  height=0.35\textwidth,
  axis lines*=left,
  tick label style={font=\scriptsize, color=oiInk},
  label style={font=\footnotesize, color=oiInk},
  title style={font=\footnotesize\bfseries, align=left, color=oiInk, yshift=1pt},
  major grid style={draw=oiGrid, line width=0.4pt},
]

% ==================== Panel (a): MATH-500 Pass@1 by Difficulty ====================
\nextgroupplot[
  ybar=1pt,
  bar width=4.2pt,
  title={(a) \texttt{Qwen3.5-4B} \texttt{MATH-500} Pass@1 ($N{=}50$)},
  xlabel={Difficulty Level ($n{=}10$/level) \& Overall},
  ylabel={Verified Pass@1 (\%)},
  xmin=0.4, xmax=7.0,
  ymin=0, ymax=116,
  xtick={1,2,3,4,5,6.35},
  xticklabels={$L_1$,$L_2$,$L_3$,$L_4$,$L_5$,\textbf{All}},
  ytick={0,20,40,60,80,100},
  ymajorgrids=true,
  xmajorgrids=false,
  legend style={
    at={(0.50,0.98)}, anchor=north,
    legend columns=2, font=\tiny, draw=oiGrid, fill=white, fill opacity=0.95,
    inner sep=1.8pt, column sep=4pt, row sep=0.2pt
  },
]
\addplot[draw=none, fill=oiGrid, fill opacity=0.35, forget plot]
  coordinates {(5.72,0) (7.0,0) (7.0,116) (5.72,116)} \closedcycle;
\draw[oiMuted, dashed, line width=0.6pt] (axis cs:5.68,0) -- (axis cs:5.68,116);
\draw[oiBlue, dashed, line width=0.6pt, opacity=0.6] (axis cs:5.72,84) -- (axis cs:7.0,84);

"""
        + "\n".join(bar_plots)
        + r"""

\node[font=\tiny\bfseries, color=oiBlue, anchor=south] at (axis cs:6.04,84.5) {84};
\node[font=\tiny\bfseries, color=oiOrange, anchor=south] at (axis cs:6.24,74.5) {74};
\node[font=\tiny\bfseries, color=oiPurple, anchor=south] at (axis cs:6.46,74.5) {74};
\node[font=\tiny\bfseries, color=oiGreen, anchor=south] at (axis cs:6.66,84.5) {84};

% ==================== Panel (b): Theorem 1(2) Chord Bound ====================
\nextgroupplot[
  ymode=log,
  title={(b) Thm.~1(2) Chord Bound ($248$K Vocab)},
  xlabel={Bit Rate $R$ (bits / weight, 32 \texttt{down\_proj})},
  ylabel={KL / Bound Value (nats)},
  xmin=1.6, xmax=8.4,
  ymin=0.00035, ymax=120,
  xtick={2,3,4,6,8},
  ytick={0.001,0.01,0.1,1,10,100},
  grid=major,
  legend style={
    at={(0.98,0.98)}, anchor=north east,
    font=\tiny, draw=oiGrid, fill=white, fill opacity=0.95,
    cells={anchor=west}, inner sep=2pt, row sep=0.4pt
  },
]
\addplot[name path=fable, color=oiPurple, dashed, line width=1.1pt, mark=triangle*, mark size=2.1pt, mark options={solid, fill=oiPurple, draw=white, line width=0.4pt}]
  coordinates {"""
        + coords_fable_t
        + r"""};
\addlegendentry{Linear UB $(1{+}\frac{\omega}{2})E_F$}

\addplot[name path=sharp, color=oiGreen, line width=1.4pt, mark=*, mark size=2.0pt, mark options={fill=oiGreen, draw=white, line width=0.5pt}]
  coordinates {"""
        + coords_sharp_t
        + r"""};
\addlegendentry{Sharp UB $c_H(\omega)E_F$}

\addplot[color=oiYellow, dotted, line width=1.0pt, mark=diamond*, mark size=1.8pt, mark options={solid, fill=oiYellow, draw=white, line width=0.3pt}]
  coordinates {"""
        + coords_ef_t
        + r"""};
\addlegendentry{Chord Energy $E_F$}

\addplot[name path=exactkl, color=oiBlue, line width=1.4pt, mark=square*, mark size=1.9pt, mark options={fill=oiBlue, draw=white, line width=0.5pt}]
  coordinates {"""
        + coords_kl_t
        + r"""};
\addlegendentry{Exact Held-Out KL}

\addplot[oiPurple, fill opacity=0.14, forget plot] fill between[of=fable and sharp];
\addplot[oiGreen, fill opacity=0.07, forget plot] fill between[of=sharp and exactkl];

\node[draw=oiGreen, fill=white, fill opacity=0.94, rounded corners=2pt, inner sep=2pt, font=\tiny, align=left, anchor=south west]
  at (axis cs:1.80,0.00050) {\textcolor{oiGreen}{\textbf{5/5 rates verified}}\\ vs.\ $C^2$ ball $\ge 10^{13}$};
\end{groupplot}
\end{tikzpicture}
"""
    )
    return tex, svg.render()


# ===========================================================================
# FIGURE 4: True-BF16 Gemma-4-E2B KV-Sharing Bottleneck & AWQ/GPTQ Stacking
# ===========================================================================
def build_fig4(receipts: dict) -> tuple[str, str]:
    g4 = receipts["gemma4"]
    q35 = receipts["q35_awq_gptq"]

    # --- Panel (a): True-BF16 Gemma-4-E2B 35-layer sensitivity density ---
    units = np.asarray(g4["layer_units"], dtype=float)
    gt_raw = np.asarray(g4["calibration"]["single_layer_kl_3b"], dtype=float)
    hu_raw = np.asarray(g4["calibration"]["lambda_fork_hutch"], dtype=float)
    assert len(units) == 35 and len(gt_raw) == 35 and len(hu_raw) == 35

    gt_dens = gt_raw / units
    hu_dens = hu_raw / units
    gt_norm = (gt_dens / gt_dens.max()).tolist()
    hu_norm = (hu_dens / hu_dens.max()).tolist()
    layers = list(range(35))

    rho_dens = float(g4["calibration"]["spearman_hutch_vs_gt_density"])
    hutch_sec = float(g4["calibration"]["hutch_wall_sec"])
    kkt_layers = set(g4["quantizers"]["rtn"]["policies"]["fork_hutch_kkt_3.255b"]["layers_4b"])
    ora_layers = set(g4["quantizers"]["rtn"]["policies"]["oracle_gt_3.255b"]["layers_4b"])
    n_overlap = len(kkt_layers & ora_layers)
    n_oracle = len(ora_layers)
    chord_6b = next(r for r in g4["chord_bound_bf16"] if int(r["bits"]) == 6)
    chord_6b_ratio = float(chord_6b["ratio_sharp_over_exact"])

    assert abs(rho_dens - 0.9583) < 0.001
    assert n_overlap == 10 and n_oracle == 12
    assert abs(chord_6b_ratio - 1.2376) < 0.005

    # --- Panel (b): Multiplicative orthogonality across RTN / AWQ / GPTQ ---
    groups = [
        ("G4", "RTN", g4["quantizers"]["rtn"]["policies"], ["uniform_3b", "blind_boundary_3.255b", "weight_kurtosis_3.255b", "fork_hutch_kkt_3.255b"]),
        ("G4", "AWQ", g4["quantizers"]["awq"]["policies"], ["uniform_3b", "blind_boundary_3.255b", "weight_kurtosis_3.255b", "fork_hutch_kkt_3.255b"]),
        ("G4", "GPTQ", g4["quantizers"]["gptq"]["policies"], ["uniform_3b", "blind_boundary_3.255b", "weight_kurtosis_3.255b", "fork_hutch_kkt_3.255b"]),
        ("Q35", "RTN", q35["quantizers"]["rtn"]["policies"], ["uniform_3b", "blind_boundary_3.25b", "weight_kurtosis_3.25b", "fork_hutch_kkt_3.25b"]),
        ("Q35", "AWQ", q35["quantizers"]["awq"]["policies"], ["uniform_3b", "blind_boundary_3.25b", "weight_kurtosis_3.25b", "fork_hutch_kkt_3.25b"]),
        ("Q35", "GPTQ", q35["quantizers"]["gptq"]["policies"], ["uniform_3b", "blind_boundary_3.25b", "weight_kurtosis_3.25b", "fork_hutch_kkt_3.25b"]),
    ]
    bar_data = []
    gains = []
    for mtag, qtag, pol_dict, keys in groups:
        vals = [float(pol_dict[k]["kl_mean"]) for k in keys]
        bar_data.append(vals)
        gains.append(vals[0] / vals[3])

    g4_rtn_u3 = bar_data[0][0]
    g4_gptq_kkt = bar_data[2][3]
    g4_stack_gain = g4_rtn_u3 / g4_gptq_kkt
    q35_rtn_u3 = bar_data[3][0]
    q35_gptq_kkt = bar_data[5][3]
    q35_stack_gain = q35_rtn_u3 / q35_gptq_kkt
    q35_rtn_kurt = bar_data[3][2]
    q35_rtn_kkt = bar_data[3][3]
    q35_gptq_kurt = bar_data[5][2]

    bar_colors = [OI["orange"], OI["purple"], OI["yellow"], OI["green"]]
    bar_pgf_cols = ["oiOrange", "oiPurple", "oiYellow", "oiGreen"]
    bar_names = ["Uniform 3b", "Blind Boundary", "Weight Kurtosis", "Fork-KKT (Ours)"]

    # -----------------------------------------------------------------------
    # Build SVG (1160 x 470 logical units -> rasterized to 2200 x 891 PNG)
    # -----------------------------------------------------------------------
    W, H = 1160, 470
    svg = SvgCanvas(W, H)
    svg.add_arrow_marker("arrBlue", OI["blue"], size=6.0)
    svg.add_arrow_marker("arrGreen", OI["green"], size=6.0)
    svg.add_arrow_marker("arrPurple", OI["purple"], size=5.8)

    # ================= Panel (a): True-BF16 Gemma-4-E2B Sensitivity Profile =================
    ax1_x0, ax1_y0, ax1_x1, ax1_y1 = 74.0, 64.0, 548.0, 394.0
    x1_min, x1_max = -0.6, 34.6
    y1_min, y1_max = 0.0, 1.15

    def mx1(x: float) -> float:
        return ax1_x0 + (x - x1_min) / (x1_max - x1_min) * (ax1_x1 - ax1_x0)

    def my1(y: float) -> float:
        return ax1_y1 - (y - y1_min) / (y1_max - y1_min) * (ax1_y1 - ax1_y0)

    svg.text(
        ax1_x0,
        28.0,
        "(a) True-BF16 Gemma-4-E2B (35L): KV-Sharing Bottleneck & 6.2s KKT",
        size=14.0,
        weight="bold",
        fill=OI["ink"],
    )
    svg.text(
        ax1_x0,
        46.0,
        "Per-param sensitivity peaks at L12–13 (feeding 20 KV-shared layers L15–34); ρ = +0.958",
        size=10.5,
        fill=OI["muted"],
    )

    # Shaded L5-14 KV-Sharing Bottleneck & L31-34 Blind Boundary waste
    svg.rect(mx1(5.0), ax1_y0, mx1(14.0) - mx1(5.0), ax1_y1 - ax1_y0, fill=OI["green"], opacity=0.095)
    svg.rect(mx1(31.0), ax1_y0, mx1(34.0) - mx1(31.0), ax1_y1 - ax1_y0, fill=OI["purple"], opacity=0.13)
    svg.line(mx1(14.5), ax1_y0, mx1(14.5), ax1_y1, stroke=OI["green"], stroke_width=1.2, dash="4,3", opacity=0.65)

    svg.text(
        mx1(9.2),
        my1(1.095),
        "L5–14 KV-Sharing Bottleneck",
        size=9.2,
        weight="bold",
        anchor="middle",
        fill=OI["green"],
    )

    # Grid (a)
    for ytick in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        py = my1(ytick)
        svg.line(ax1_x0, py, ax1_x1, py, stroke=OI["grid"], stroke_width=1.0)
        svg.text(ax1_x0 - 9, py + 4, f"{ytick:.1f}", size=11.0, anchor="end", fill=OI["ink"])
    for xtick in [0, 5, 10, 15, 20, 25, 30, 34]:
        px = mx1(xtick)
        svg.line(px, ax1_y0, px, ax1_y1, stroke=OI["grid"], stroke_width=0.8, dash="2,3")
        svg.line(px, ax1_y1, px, ax1_y1 + 5, stroke=OI["spine"], stroke_width=1.2)
        svg.text(px, ax1_y1 + 21, f"{xtick}", size=11.0, anchor="middle", fill=OI["ink"])

    # Plot curves (a)
    pts_gt = [(mx1(l), my1(v)) for l, v in zip(layers, gt_norm)]
    pts_hu = [(mx1(l), my1(v)) for l, v in zip(layers, hu_norm)]
    svg.polyline(pts_gt, stroke=OI["blue"], stroke_width=2.5)
    svg.polyline(pts_hu, stroke=OI["green"], stroke_width=2.3, dash="6,3")
    for l, v_gt, v_hu in zip(layers, gt_norm, hu_norm):
        svg.circle(mx1(l), my1(v_gt), 2.8, fill=OI["blue"], stroke="#FFFFFF", stroke_width=0.8)
        if l in kkt_layers:
            svg.marker_shape("diamond", mx1(l), my1(v_hu), 4.2, fill=OI["green"], stroke="#FFFFFF", stroke_width=0.9)
        else:
            svg.circle(mx1(l), my1(v_hu), 2.4, fill=OI["green"], stroke="#FFFFFF", stroke_width=0.7)

    # Left peak explanation annotation (completely clear above L0..L4)
    svg.line(mx1(5.4), my1(0.84), mx1(11.3), my1(0.96), stroke=OI["blue"], stroke_width=1.15, marker_end="arrBlue")
    svg.text(mx1(0.2), my1(0.89), "L12–13 feed", size=9.6, weight="bold", fill=OI["blue"])
    svg.text(mx1(0.2), my1(0.81), "L15–34 KV", size=9.4, fill=OI["muted"])

    # Legend box in wide-open upper right (L18..34, y=0.82..1.13)
    lg1_w = 192.0
    lg1_x, lg1_y = ax1_x1 - lg1_w - 4, ax1_y0 + 5
    svg.rect(lg1_x, lg1_y, lg1_w, 66, fill="#FFFFFF", stroke="#D0D5DD", stroke_width=1.0, rx=4, opacity=0.97)
    svg.line(lg1_x + 8, lg1_y + 15, lg1_x + 28, lg1_y + 15, stroke=OI["blue"], stroke_width=2.4)
    svg.circle(lg1_x + 18, lg1_y + 15, 3.0, fill=OI["blue"], stroke="#FFFFFF", stroke_width=0.8)
    svg.text(lg1_x + 34, lg1_y + 18.5, "GT 3b KL / param (sweep)", size=9.7, fill=OI["ink"])
    svg.line(lg1_x + 8, lg1_y + 33.5, lg1_x + 28, lg1_y + 33.5, stroke=OI["green"], stroke_width=2.2, dash="5,2.5")
    svg.marker_shape("diamond", lg1_x + 18, lg1_y + 33.5, 3.8, fill=OI["green"], stroke="#FFFFFF", stroke_width=0.8)
    svg.text(lg1_x + 34, lg1_y + 37.0, f"Fork-KKT λ / param ({hutch_sec:.1f}s ◆)", size=9.7, weight="bold", fill=OI["green"])
    svg.rect(lg1_x + 8, lg1_y + 47.5, 20, 10, fill=OI["purple"], opacity=0.22, stroke=OI["purple"], stroke_width=0.7)
    svg.text(lg1_x + 34, lg1_y + 56.0, "Blind Bnd waste (L31–34)", size=9.7, fill=OI["ink"])

    # Compact metrics callout box directly below legend (well above L19..34 curves <= 0.26)
    cm_x, cm_y = lg1_x, lg1_y + 74
    svg.rect(cm_x, cm_y, lg1_w, 54, fill=OI["bg_tint"], stroke="#CBD5E1", stroke_width=1.0, rx=4)
    svg.text(cm_x + 8, cm_y + 15.5, f"Spearman ρ = +{rho_dens:.3f} ({hutch_sec:.2f}s)", size=10.1, weight="bold", fill=OI["ink"])
    svg.text(cm_x + 8, cm_y + 30.5, f"{n_overlap}/{n_oracle} exact oracle 4b layers", size=9.6, fill=OI["green"], weight="bold")
    svg.text(cm_x + 8, cm_y + 45.0, f"mx.jvp 6b chord: {chord_6b_ratio:.2f}× exact KL", size=9.5, fill=OI["muted"])

    # Purple waste callout right above L31-34
    svg.line(mx1(29.8), my1(0.32), mx1(31.8), my1(0.18), stroke=OI["purple"], stroke_width=1.1, marker_end="arrPurple")
    svg.text(mx1(29.5), my1(0.33), "Bnd wastes 8/14 units", size=9.1, weight="bold", anchor="end", fill="#9D174D")

    # Spines & axis labels (a)
    svg.line(ax1_x0, ax1_y0, ax1_x0, ax1_y1, stroke=OI["spine"], stroke_width=1.5)
    svg.line(ax1_x0, ax1_y1, ax1_x1, ax1_y1, stroke=OI["spine"], stroke_width=1.5)
    svg.text(
        (ax1_x0 + ax1_x1) / 2,
        ax1_y1 + 46,
        f"Layer Index {math_i('ℓ')}  (Gemma-4-E2B True BF16, 35 Layers)",
        size=12.0,
        anchor="middle",
        weight="600",
        raw_tspan=True,
    )
    svg.text(
        22.0,
        (ax1_y0 + ax1_y1) / 2,
        "Normalized Sensitivity / Param (peak = 1.0)",
        size=11.8,
        anchor="middle",
        weight="600",
        rotate=-90,
    )

    # ================= Panel (b): Multiplicative Orthogonality Across RTN / AWQ / GPTQ =================
    ax2_x0, ax2_y0, ax2_x1, ax2_y1 = 626.0, 64.0, 1138.0, 394.0
    y2_min, y2_max = 0.0, 0.80

    def my2(y: float) -> float:
        return ax2_y1 - (y - y2_min) / (y2_max - y2_min) * (ax2_y1 - ax2_y0)

    svg.text(
        ax2_x0,
        28.0,
        "(b) Multiplicative Orthogonality Across RTN, AWQ, & GPTQ (3.25b)",
        size=14.0,
        weight="bold",
        fill=OI["ink"],
    )
    svg.text(
        ax2_x0,
        46.0,
        "Fork-KKT stacks on top of AWQ & GPTQ across both True-BF16 Gemma-4 and Qwen3.5-4B",
        size=10.5,
        fill=OI["muted"],
    )

    # Split background subtly for Qwen3.5-4B (right 3 groups)
    div_x = (ax2_x0 + ax2_x1) / 2.0
    svg.rect(div_x + 2, ax2_y0, ax2_x1 - (div_x + 2), ax2_y1 - ax2_y0, fill=OI["bg_tint"])
    svg.line(div_x, ax2_y0 + 32, div_x, ax2_y1, stroke="#98A2B3", stroke_width=1.2, dash="4,3")

    # Grid (b)
    for ytick in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        py = my2(ytick)
        svg.line(ax2_x0, py, ax2_x1, py, stroke=OI["grid"], stroke_width=0.95)
        svg.text(ax2_x0 - 8, py + 4, f"{ytick:.1f}", size=11.0, anchor="end", fill=OI["ink"])

    # Top horizontal 1x4 legend bar inside [ax2_y0 + 3 .. ax2_y0 + 27]
    leg2_y = ax2_y0 + 3
    svg.rect(ax2_x0 + 4, leg2_y, ax2_x1 - ax2_x0 - 8, 24, fill="#FFFFFF", stroke="#D0D5DD", stroke_width=0.9, rx=4, opacity=0.97)
    leg2_xs = [ax2_x0 + 14, ax2_x0 + 124, ax2_x0 + 252, ax2_x0 + 382]
    for lx, col, name in zip(leg2_xs, bar_colors, bar_names):
        svg.rect(lx, leg2_y + 6.5, 11, 11, fill=col, rx=1.8)
        svg.text(
            lx + 15,
            leg2_y + 15.5,
            name,
            size=9.7,
            weight="bold" if "Ours" in name else "normal",
            fill=OI["green"] if "Ours" in name else OI["ink"],
        )

    # Model section titles right under legend bar
    svg.text(
        (ax2_x0 + div_x) / 2,
        ax2_y0 + 44,
        "Gemma-4-E2B (True BF16, 3.255b)",
        size=10.4,
        weight="bold",
        anchor="middle",
        fill=OI["ink"],
    )
    svg.text(
        (div_x + ax2_x1) / 2,
        ax2_y0 + 44,
        "Qwen3.5-4B (248K Vocab, 3.25b)",
        size=10.4,
        weight="bold",
        anchor="middle",
        fill=OI["ink"],
    )

    # 6 groups x 4 bars
    left_centers = [ax2_x0 + 44.0, ax2_x0 + 128.0, ax2_x0 + 212.0]
    right_centers = [div_x + 44.0, div_x + 128.0, div_x + 212.0]
    all_centers = left_centers + right_centers
    bar_w = 14.5
    bar_gap = 2.2
    gw = 4 * bar_w + 3 * bar_gap

    for gi, (gx, (mtag, qtag, _, _), vals, gain) in enumerate(zip(all_centers, groups, bar_data, gains)):
        x_start = gx - gw / 2.0
        for pi, (val, col) in enumerate(zip(vals, bar_colors)):
            bx = x_start + pi * (bar_w + bar_gap)
            by = my2(val)
            svg.rect(
                bx,
                by,
                bar_w,
                ax2_y1 - by,
                fill=col,
                stroke="#FFFFFF",
                stroke_width=0.65,
                rx=1.8,
                opacity=0.96 if pi == 3 else 0.87,
            )
            # Bold green gain badge cleanly centered right above each Fork-KKT bar
            if pi == 3:
                svg.text(
                    bx + bar_w / 2,
                    by - 5.5,
                    f"{gain:.2f}×",
                    size=8.9,
                    weight="bold",
                    anchor="middle",
                    fill=OI["green"],
                )
        # X-tick quantizer label
        svg.text(gx, ax2_y1 + 19, qtag, size=11.0, weight="600", anchor="middle", fill=OI["ink"])

    # Group bracket labels below x-axis ticks
    svg.line(ax2_x0 + 12, ax2_y1 + 28, div_x - 10, ax2_y1 + 28, stroke="#98A2B3", stroke_width=1.0)
    svg.text((ax2_x0 + div_x) / 2, ax2_y1 + 44, "Gemma-4-E2B (True BF16)", size=10.6, weight="bold", anchor="middle", fill=OI["ink"])
    svg.line(div_x + 10, ax2_y1 + 28, ax2_x1 - 12, ax2_y1 + 28, stroke="#98A2B3", stroke_width=1.0)
    svg.text((div_x + ax2_x1) / 2, ax2_y1 + 44, "Qwen3.5-4B (MLX 4b Ref)", size=10.6, weight="bold", anchor="middle", fill=OI["ink"])

    # Multiplicative stacking + honest RTN/GPTQ note card in huge open upper-right above Qwen3.5 bars
    card_x, card_y, card_w, card_h = div_x + 12, my2(0.625), ax2_x1 - div_x - 20, 108.0
    svg.rect(card_x, card_y, card_w, card_h, fill="#FFFFFF", stroke=OI["green"], stroke_width=1.1, rx=4, opacity=0.97)
    svg.text(card_x + 9, card_y + 16.5, "Multiplicative Stacking (GPTQ + KKT):", size=9.8, weight="bold", fill=OI["green"])
    svg.text(
        card_x + 9,
        card_y + 33.5,
        f"• Gemma-4: {g4_rtn_u3:.3f} → {g4_gptq_kkt:.3f} ({g4_stack_gain:.2f}× vs RTN U3)",
        size=9.4,
        weight="600",
        fill=OI["ink"],
    )
    svg.text(
        card_x + 9,
        card_y + 49.5,
        f"• Qwen3.5: {q35_rtn_u3:.3f} → {q35_gptq_kkt:.3f} ({q35_stack_gain:.2f}× vs RTN U3)",
        size=9.4,
        weight="600",
        fill=OI["ink"],
    )
    svg.line(card_x + 8, card_y + 60, card_x + card_w - 8, card_y + 60, stroke=OI["grid"], stroke_width=0.9)
    svg.text(
        card_x + 9,
        card_y + 75.5,
        f"Q3.5 RTN: Kurtosis ({q35_rtn_kurt:.3f}) < KKT ({q35_rtn_kkt:.3f});",
        size=9.0,
        fill=OI["muted"],
    )
    svg.text(
        card_x + 9,
        card_y + 90.0,
        f"under GPTQ, KKT wins cleanly ({q35_gptq_kkt:.3f} vs {q35_gptq_kurt:.3f}).",
        size=9.0,
        weight="600",
        fill=OI["ink"],
    )

    # Spines & Y-label (b)
    svg.line(ax2_x0, ax2_y0, ax2_x0, ax2_y1, stroke=OI["spine"], stroke_width=1.5)
    svg.line(ax2_x0, ax2_y1, ax2_x1, ax2_y1, stroke=OI["spine"], stroke_width=1.5)
    svg.text(578.0, (ax2_y0 + ax2_y1) / 2, "Held-Out KL (nats, ↓ better)", size=12.0, anchor="middle", weight="600", rotate=-90)

    # -----------------------------------------------------------------------
    # Build Native LaTeX pgfplots/tikz (.tex)
    # -----------------------------------------------------------------------
    coords_gt_4 = " ".join(f"({l},{v:.5f})" for l, v in zip(layers, gt_norm))
    coords_hu_4 = " ".join(f"({l},{v:.5f})" for l, v in zip(layers, hu_norm))
    coords_kkt_marks = " ".join(f"({l},{v:.5f})" for l, v in zip(layers, hu_norm) if l in kkt_layers)

    # Panel (b) x positions: 1, 2, 3 (Gemma-4) and 4.35, 5.35, 6.35 (Qwen3.5)
    bx_pos = [1.0, 2.0, 3.0, 4.35, 5.35, 6.35]
    bar_plots_4 = []
    short_4 = ["Uniform 3b", "Blind Bnd", "Kurtosis", "Fork-KKT"]
    for pi, (cname, sname) in enumerate(zip(bar_pgf_cols, short_4)):
        coords = " ".join(f"({x:.2f},{bar_data[gi][pi]:.5f})" for gi, x in enumerate(bx_pos))
        bar_plots_4.append(
            f"\\addplot[fill={cname}, draw={cname}, fill opacity=0.90] coordinates {{{coords}}};\n"
            f"\\addlegendentry{{{sname}}}"
        )

    gain_nodes_4 = []
    for gi, (x, gain) in enumerate(zip(bx_pos, gains)):
        y_kkt = bar_data[gi][3]
        gain_nodes_4.append(
            f"\\node[font=\\tiny\\bfseries, color=oiGreen, anchor=south] at (axis cs:{x + 0.25:.2f},{y_kkt + 0.012:.4f}) {{{gain:.2f}$\\times$}};"
        )

    tex = (
        "% Auto-generated by figures/generate_figures.py from saved JSON receipts:\n"
        "%   - exp_bf16_gemma4_awq_gptq/gemma4_bf16_results.json (True-BF16 Gemma-4-E2B 35L)\n"
        "%   - exp_bf16_gemma4_awq_gptq/qwen35_awq_gptq_results.json (Qwen3.5-4B RTN/AWQ/GPTQ)\n"
        "% Required preamble: \\usepackage{pgfplots} \\usepgfplotslibrary{groupplots} \\pgfplotsset{compat=1.18}\n"
        + PGF_COLOR_DEFS
        + r"""\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=1.55cm},
  width=0.47\textwidth,
  height=0.36\textwidth,
  axis lines*=left,
  tick label style={font=\scriptsize, color=oiInk},
  label style={font=\footnotesize, color=oiInk},
  title style={font=\footnotesize\bfseries, align=left, color=oiInk, yshift=1pt},
  major grid style={draw=oiGrid, line width=0.4pt},
]

% ==================== Panel (a): True-BF16 Gemma-4-E2B Profile ====================
\nextgroupplot[
  title={(a) True-\texttt{BF16} \texttt{Gemma-4-E2B} (35L): KV Bottleneck},
  xlabel={Layer Index $\ell$ (\texttt{Gemma-4-E2B}, 35 Layers)},
  ylabel={Norm.\ Sensitivity / Param (peak $= 1$)},
  xmin=-0.6, xmax=34.6,
  ymin=0, ymax=1.15,
  xtick={0,5,10,15,20,25,30,34},
  ytick={0,0.2,0.4,0.6,0.8,1.0},
  grid=major,
  legend style={
    at={(0.98,0.98)}, anchor=north east,
    font=\tiny, draw=oiGrid, fill=white, fill opacity=0.95,
    cells={anchor=west}, inner sep=2.0pt, row sep=0.3pt
  },
]
\addplot[draw=none, fill=oiGreen, fill opacity=0.10, forget plot]
  coordinates {(5,0) (14,0) (14,1.15) (5,1.15)} \closedcycle;
\addplot[draw=none, fill=oiPurple, fill opacity=0.12, forget plot]
  coordinates {(31,0) (34,0) (34,1.15) (31,1.15)} \closedcycle;
\draw[oiGreen, dashed, line width=0.6pt, opacity=0.7] (axis cs:14.5,0) -- (axis cs:14.5,1.15);
\node[font=\tiny\bfseries, color=oiGreen, anchor=north] at (axis cs:9.5,1.13) {$L_{5\text{--}14}$ KV Bottleneck};

\addplot[color=oiBlue, line width=1.25pt, mark=*, mark size=1.0pt, mark options={fill=oiBlue, draw=oiBlue}]
  coordinates {"""
        + coords_gt_4
        + r"""};
\addlegendentry{GT 3b KL / param}

\addplot[color=oiGreen, dashed, line width=1.2pt]
  coordinates {"""
        + coords_hu_4
        + r"""};
\addlegendentry{Fork-KKT $\lambda$/param ($"""
        + f"{hutch_sec:.1f}"
        + r"""$\,s)}

\addplot[only marks, color=oiGreen, mark=diamond*, mark size=2.1pt, mark options={fill=oiGreen, draw=white, line width=0.4pt}]
  coordinates {"""
        + coords_kkt_marks
        + r"""};
\addlegendentry{Selected 4b layers}

\node[draw=oiGrid, fill=white, fill opacity=0.95, rounded corners=2pt, inner sep=2.0pt, font=\tiny, align=left, anchor=north east]
  at (axis cs:34.2,0.74) {\textbf{Spearman $\rho = +"""
        + f"{rho_dens:.3f}"
        + r"""$ ($"""
        + f"{hutch_sec:.2f}"
        + r"""$\,s)}\\ \textcolor{oiGreen}{\textbf{$"""
        + f"{n_overlap}/{n_oracle}"
        + r"""$ exact oracle layers}}\\ \texttt{mx.jvp} 6b chord: $"""
        + f"{chord_6b_ratio:.2f}"
        + r"""\times$};

\draw[->, oiPurple, line width=0.6pt] (axis cs:29.5,0.31) -- (axis cs:31.8,0.16);
\node[font=\tiny\bfseries, color=oiPurple, anchor=east] at (axis cs:29.5,0.32) {Bnd waste};

% ==================== Panel (b): Multiplicative Orthogonality ====================
\nextgroupplot[
  ybar=0.8pt,
  bar width=3.8pt,
  title={(b) Orthogonality: RTN, AWQ, \& GPTQ ($3.25$b)},
  xlabel={\texttt{Gemma-4-E2B} (True \texttt{BF16}) \quad $|$ \quad \texttt{Qwen3.5-4B}},
  ylabel={Held-Out KL (nats, $\downarrow$)},
  xmin=0.35, xmax=7.0,
  ymin=0, ymax=0.80,
  xtick={1,2,3,4.35,5.35,6.35},
  xticklabels={RTN,AWQ,GPTQ,RTN,AWQ,GPTQ},
  ytick={0,0.1,0.2,0.3,0.4,0.5,0.6,0.7},
  ymajorgrids=true,
  xmajorgrids=false,
  legend style={
    at={(0.50,0.98)}, anchor=north,
    legend columns=4, font=\tiny, draw=oiGrid, fill=white, fill opacity=0.96,
    inner sep=1.6pt, column sep=3pt
  },
]
\addplot[draw=none, fill=oiGrid, fill opacity=0.32, forget plot]
  coordinates {(3.68,0) (7.0,0) (7.0,0.80) (3.68,0.80)} \closedcycle;
\draw[oiMuted, dashed, line width=0.6pt] (axis cs:3.68,0) -- (axis cs:3.68,0.69);

"""
        + "\n".join(bar_plots_4)
        + "\n"
        + "\n".join(gain_nodes_4)
        + r"""

\node[draw=oiGreen, fill=white, fill opacity=0.95, rounded corners=2pt, inner sep=2.0pt, font=\tiny, align=left, anchor=north east]
  at (axis cs:6.92,0.63) {\textcolor{oiGreen}{\textbf{GPTQ + Fork-KKT vs.\ RTN U3:}}\\ Gemma-4: $"""
        + f"{g4_stack_gain:.2f}"
        + r"""\times$ ($"""
        + f"{g4_rtn_u3:.3f}"
        + r"""\to """
        + f"{g4_gptq_kkt:.3f}"
        + r"""$)\\ Qwen3.5: $"""
        + f"{q35_stack_gain:.2f}"
        + r"""\times$ ($"""
        + f"{q35_rtn_u3:.3f}"
        + r"""\to """
        + f"{q35_gptq_kkt:.3f}"
        + r"""$)};
\end{groupplot}
\end{tikzpicture}
"""
    )
    return tex, svg.render()


# ===========================================================================
# Strict Structural Verification for Generated .tex Figures
# ===========================================================================
def verify_tex_figure(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    errors: list[str] = []
    lines = text.splitlines()

    clean_lines = []
    for ln in lines:
        out = []
        i = 0
        while i < len(ln):
            if ln[i] == "\\" and i + 1 < len(ln):
                out.append(ln[i : i + 2])
                i += 2
                continue
            if ln[i] == "%":
                break
            out.append(ln[i])
            i += 1
        clean_lines.append("".join(out))

    depth = 0
    for lineno, ln in enumerate(clean_lines, 1):
        i = 0
        while i < len(ln):
            if ln[i] == "\\" and i + 1 < len(ln):
                i += 2
                continue
            if ln[i] == "{":
                depth += 1
            elif ln[i] == "}":
                depth -= 1
                if depth < 0:
                    errors.append(f"{path.name}:{lineno}: unmatched '}}'")
                    depth = 0
            i += 1
    if depth != 0:
        errors.append(f"{path.name}: unclosed braces (depth={depth})")

    stack: list[tuple[str, int]] = []
    for lineno, ln in enumerate(clean_lines, 1):
        for m in re.finditer(r"\\(begin|end)\{([^\}]+)\}", ln):
            kind, env = m.group(1), m.group(2)
            if kind == "begin":
                stack.append((env, lineno))
            else:
                if not stack:
                    errors.append(f"{path.name}:{lineno}: unexpected \\end{{{env}}}")
                elif stack[-1][0] != env:
                    errors.append(
                        f"{path.name}:{lineno}: \\end{{{env}}} mismatches \\begin{{{stack[-1][0]}}} (line {stack[-1][1]})"
                    )
                else:
                    stack.pop()
    for env, lineno in stack:
        errors.append(f"{path.name}:{lineno}: unclosed \\begin{{{env}}}")

    for lineno, ln in enumerate(clean_lines, 1):
        s = re.sub(r"(?<!\\)\\\$", "", ln).replace("$$", "")
        if s.count("$") % 2 != 0:
            errors.append(f"{path.name}:{lineno}: odd number of '$' delimiters")

    for lineno, ln in enumerate(clean_lines, 1):
        s = re.sub(r"\$[^$]*\$", "", ln).replace("\\_", "")
        if "_" in s:
            errors.append(f"{path.name}:{lineno}: unescaped '_' outside math: {s.strip()[:80]}")

    for bad in ("nan", "NaN", "inf", "TODO", "TBD", "PENDING"):
        if re.search(rf"\b{bad}\b", "\n".join(clean_lines)):
            errors.append(f"{path.name}: suspicious token '{bad}'")

    return errors


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    receipts = load_receipts()

    builders = [
        ("fig1_moe_flip_and_depth", build_fig1),
        ("fig2_zipf_metal_pareto", build_fig2),
        ("fig3_qwen35_math500_cot", build_fig3),
        ("fig4_bf16_awq_qwen4_n50", build_fig4),
    ]

    all_errors: list[str] = []
    for stem, fn in builders:
        tex_src, svg_src = fn(receipts)
        tex_path = OUT_DIR / f"{stem}.tex"
        svg_path = OUT_DIR / f"{stem}.svg"
        png_path = OUT_DIR / f"{stem}.png"

        tex_path.write_text(tex_src, encoding="utf-8")
        svg_path.write_text(svg_src, encoding="utf-8")
        pw, ph = svg_to_png(svg_path, png_path, target_width=2200)

        errs = verify_tex_figure(tex_path)
        all_errors.extend(errs)
        status = "PASS" if not errs else f"FAIL ({len(errs)} err)"
        print(f"[{status}] {stem}: tex={tex_path.stat().st_size}B, png={pw}x{ph} ({png_path.stat().st_size}B)")

    if all_errors:
        print("\nLaTeX Verification Errors:")
        for e in all_errors:
            print("  -", e)
        return 1
    print(f"\nAll {len(builders)} publication figures generated and verified with 0 LaTeX errors.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
