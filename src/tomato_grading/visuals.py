"""Enterprise B2B visual generators using Matplotlib vector plots and real field photos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image, ImageOps

from tomato_grading.schema import resolve_repo_root

# Corporate Swiss / German B2B Industrial Palette (aligned with docs/reports/assets)
HEX_CANVAS = "#F8FAFC"
HEX_CARD = "#FFFFFF"
HEX_HEADER = "#0F172A"
HEX_BORDER = "#CBD5E1"
HEX_GRID = "#E2E8F0"
HEX_INK = "#0F172A"
HEX_MUTED = "#475569"
HEX_SUBTLE = "#64748B"
HEX_BLUE = "#0284C7"
HEX_PASS_FG = "#14532D"
HEX_PASS_BORDER = "#15803D"
HEX_PASS_BG = "#ECFDF5"
HEX_FAIL_FG = "#7F1D1D"
HEX_FAIL_BORDER = "#B91C1C"
HEX_FAIL_BG = "#FEF2F2"
HEX_SCAN_BG = "#F1F5F9"
HEX_AMBER = "#D97706"

STAGE_COLORS: tuple[str, ...] = (
    "#2EA043",
    "#9BB830",
    "#E89C25",
    "#EB5A28",
    "#D62828",
)
STAGE_SHORT_LABELS: tuple[str, ...] = (
    "0% Green",
    "25% Breaker",
    "50% Turning",
    "75% Red-Org",
    "100% Full Red",
)


@dataclass(frozen=True, slots=True)
class _FieldSampleSpec:
    """Authentic field tomato transit paired with its macro conveyor photo and PLC output."""

    sample_tag: str
    photo_filename: str
    stage_name: str
    grade_code: str
    channel_id: int
    nozzle_id: int
    enc_start: int
    enc_trigger: int
    transit_steps: int
    # Authentic multi-slice kADC profiles (IR3, IR1, Red, Green, Blue) from data/raw/
    ir3_kadc: tuple[float, ...]
    ir1_kadc: tuple[float, ...]
    red_kadc: tuple[float, ...]
    green_kadc: tuple[float, ...]
    blue_kadc: tuple[float, ...]
    r_chrom: float
    g_chrom: float
    rg_ndvi: float
    hue_deg: float
    probs: tuple[float, float, float, float, float]
    ripeness_pct: float
    confidence_pct: float
    keep: bool
    reason_label: str


_REAL_FIELD_SAMPLES: tuple[_FieldSampleSpec, ...] = (
    _FieldSampleSpec(
        sample_tag="LOT #104-A",
        photo_filename="01_green.jpg",
        stage_name="0% Green (Unripe)",
        grade_code="STD_GREEN",
        channel_id=16,
        nozzle_id=7,
        enc_start=61513,
        enc_trigger=61582,
        transit_steps=24,
        ir3_kadc=(2.41, 3.45, 4.27, 4.48, 3.88, 2.90, 1.75, 0.81),
        ir1_kadc=(2.40, 3.39, 4.18, 4.35, 3.79, 2.82, 1.73, 0.83),
        red_kadc=(1.55, 2.30, 2.83, 3.02, 2.71, 2.07, 1.28, 0.63),
        green_kadc=(1.20, 1.79, 2.23, 2.39, 2.17, 1.67, 1.05, 0.53),
        blue_kadc=(0.49, 0.79, 0.96, 1.01, 0.90, 0.71, 0.39, 0.21),
        r_chrom=0.472,
        g_chrom=0.371,
        rg_ndvi=0.120,
        hue_deg=101.2,
        probs=(0.591, 0.397, 0.012, 0.000, 0.000),
        ripeness_pct=10.5,
        confidence_pct=59.1,
        keep=False,
        reason_label="BELOW_MIN_RIPENESS (< 70.0%)",
    ),
    _FieldSampleSpec(
        sample_tag="LOT #104-B",
        photo_filename="03_orange_yellow.jpg",
        stage_name="50% Orange-Yellow",
        grade_code="STD_TURNING",
        channel_id=15,
        nozzle_id=4,
        enc_start=13362,
        enc_trigger=13434,
        transit_steps=24,
        ir3_kadc=(1.30, 1.75, 1.92, 1.77, 1.36, 0.83),
        ir1_kadc=(1.24, 1.63, 1.81, 1.68, 1.30, 0.83),
        red_kadc=(0.71, 0.96, 1.11, 1.07, 0.86, 0.58),
        green_kadc=(0.42, 0.53, 0.59, 0.55, 0.43, 0.29),
        blue_kadc=(0.17, 0.20, 0.21, 0.19, 0.17, 0.14),
        r_chrom=0.583,
        g_chrom=0.308,
        rg_ndvi=0.309,
        hue_deg=59.8,
        probs=(0.000, 0.238, 0.750, 0.012, 0.000),
        ripeness_pct=44.3,
        confidence_pct=75.0,
        keep=False,
        reason_label="BELOW_MIN_RIPENESS (< 70.0%)",
    ),
    _FieldSampleSpec(
        sample_tag="LOT #104-C",
        photo_filename="04_red_orange.jpg",
        stage_name="75% Red-Orange",
        grade_code="STD_LIGHT_RED",
        channel_id=16,
        nozzle_id=5,
        enc_start=42550,
        enc_trigger=42620,
        transit_steps=27,
        ir3_kadc=(2.67, 3.77, 4.56, 4.65, 4.09, 2.93),
        ir1_kadc=(2.36, 3.33, 3.99, 4.06, 3.55, 2.55),
        red_kadc=(2.12, 3.12, 3.85, 4.04, 3.62, 2.72),
        green_kadc=(0.29, 0.49, 0.60, 0.62, 0.57, 0.42),
        blue_kadc=(0.13, 0.29, 0.32, 0.33, 0.33, 0.19),
        r_chrom=0.808,
        g_chrom=0.126,
        rg_ndvi=0.730,
        hue_deg=11.4,
        probs=(0.000, 0.000, 0.029, 0.588, 0.383),
        ripeness_pct=83.9,
        confidence_pct=58.8,
        keep=True,
        reason_label="NONE (WITHIN 70%–100% SPEC)",
    ),
    _FieldSampleSpec(
        sample_tag="LOT #104-D",
        photo_filename="05_full_red.jpg",
        stage_name="100% Full Red",
        grade_code="STD_MATURE_RED",
        channel_id=15,
        nozzle_id=3,
        enc_start=28070,
        enc_trigger=28140,
        transit_steps=21,
        ir3_kadc=(2.10, 2.60, 3.12, 3.14, 2.65, 1.92),
        ir1_kadc=(1.78, 2.23, 2.68, 2.70, 2.28, 1.66),
        red_kadc=(1.68, 2.15, 2.67, 2.78, 2.42, 1.80),
        green_kadc=(0.14, 0.16, 0.18, 0.17, 0.17, 0.14),
        blue_kadc=(0.09, 0.11, 0.10, 0.12, 0.12, 0.09),
        r_chrom=0.896,
        g_chrom=0.064,
        rg_ndvi=0.867,
        hue_deg=3.1,
        probs=(0.000, 0.000, 0.016, 0.344, 0.640),
        ripeness_pct=90.6,
        confidence_pct=64.0,
        keep=True,
        reason_label="NONE (WITHIN 70%–100% SPEC)",
    ),
)


def _load_cropped_conveyor_photo(
    photos_dir: Path,
    filename: str,
    size: tuple[int, int],
) -> np.ndarray:
    """Load and center-crop a real conveyor tomato photograph with Lanczos resampling."""
    photo_path = photos_dir / filename
    if photo_path.exists():
        with Image.open(photo_path) as raw_img:
            rgb = ImageOps.exif_transpose(raw_img).convert("RGB")
            w, h = rgb.size
            # Tight center crop framing the fruit on the black grooved sorting belt
            crop_side = int(min(w, h) * 0.72)
            left = (w - crop_side) // 2
            top = (h - crop_side) // 2
            cropped = rgb.crop((left, top, left + crop_side, top + crop_side))
            resized = cropped.resize(size, Image.Resampling.LANCZOS)
            return np.asarray(resized, dtype=np.uint8)

    # Deterministic fallback test pattern only if called in isolated temp dir without data/photos
    arr = np.full((size[1], size[0], 3), 38, dtype=np.uint8)
    return arr


def _fig_to_pil_rgb(fig: Figure, target_size: tuple[int, int]) -> Image.Image:
    """Render a high-DPI Matplotlib vector figure and downsample 2x with Lanczos filter."""
    canvas: Any = FigureCanvasAgg(fig)
    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba(), dtype=np.uint8)
    img = Image.fromarray(buf[:, :, :3], mode="RGB")
    if img.size != target_size:
        img = img.resize(target_size, Image.Resampling.LANCZOS)
    return img


def _draw_card(fig: Figure, x: float, y: float, w: float, h: float) -> None:
    """Add a clean 1px-bordered white instrument panel in figure coordinates."""
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        transform=fig.transFigure,
        facecolor=HEX_CARD,
        edgecolor=HEX_BORDER,
        linewidth=1.0,
        zorder=1,
    )
    fig.patches.append(card)


def _render_hero_frame(
    sample: _FieldSampleSpec,
    photo_arr: np.ndarray,
    scan_progress: float,
    locked: bool,
    sample_idx: int,
    total_samples: int,
) -> Image.Image:
    """Render one 2x-supersampled (1840x880 -> 920x440) clinical telemetry frame."""
    fig = Figure(figsize=(9.2, 4.4), dpi=200, facecolor=HEX_CANVAS)

    # Top Corporate Instrument Header Bar
    header = Rectangle(
        (0.0, 0.915),
        1.0,
        0.085,
        transform=fig.transFigure,
        facecolor=HEX_HEADER,
        edgecolor="none",
        zorder=2,
    )
    fig.patches.append(header)
    fig.text(
        0.020,
        0.957,
        "TOMATO GRADING ML  |  OPTICAL LINE-SCAN TELEMETRY & PLC DIAGNOSTICS",
        color="#F8FAFC",
        fontsize=7.6,
        fontweight="bold",
        va="center",
        zorder=3,
    )
    fig.text(
        0.980,
        0.957,
        "C99 • C++17 • IEC 61131-3 ST   |   63.70 KB ROM • 0 B HEAP • < 1 µs",
        color="#CBD5E1",
        fontsize=7.0,
        fontweight="bold",
        ha="right",
        va="center",
        zorder=3,
    )

    # Three Instrument Panels
    _draw_card(fig, 0.016, 0.030, 0.270, 0.862)
    _draw_card(fig, 0.298, 0.030, 0.362, 0.862)
    _draw_card(fig, 0.672, 0.030, 0.312, 0.862)

    # ---------------- PANEL 1: REAL CONVEYOR CAMERA FRAME ----------------
    fig.text(
        0.030,
        0.858,
        f"1. LINE-SCAN OPTICAL FRAME ({sample_idx + 1}/{total_samples})",
        color=HEX_INK,
        fontsize=7.8,
        fontweight="bold",
        zorder=4,
    )
    fig.text(
        0.030,
        0.826,
        f"{sample.sample_tag}  •  {sample.stage_name}",
        color=HEX_MUTED,
        fontsize=7.2,
        zorder=4,
    )

    ax_photo = fig.add_axes((0.032, 0.255, 0.238, 0.545), zorder=4)
    ax_photo.imshow(photo_arr)
    ph_h, ph_w = photo_arr.shape[:2]

    # Precision Cognex/Keyence-style ROI brackets
    m_x, m_y = ph_w * 0.08, ph_h * 0.08
    b_len = ph_w * 0.12
    bracket_color = "#F8FAFC"
    for cx, sx in ((m_x, 1.0), (ph_w - m_x, -1.0)):
        for cy, sy in ((m_y, 1.0), (ph_h - m_y, -1.0)):
            ax_photo.plot([cx, cx + sx * b_len], [cy, cy], color=bracket_color, lw=1.3, alpha=0.85)
            ax_photo.plot([cx, cx], [cy, cy + sy * b_len], color=bracket_color, lw=1.3, alpha=0.85)

    # Vertical optical line-scan laser reticle sweeping across the real specimen
    scan_x = ph_w * (0.14 + 0.72 * scan_progress)
    reticle_col = "#38BDF8" if not locked else ("#22C55E" if sample.keep else "#EF4444")
    ax_photo.axvline(scan_x, color=reticle_col, linewidth=1.6, linestyle="-", alpha=0.92)

    n_slices = len(sample.ir3_kadc)
    cur_slice = max(1, min(n_slices, int(round(1 + scan_progress * (n_slices - 1)))))
    cur_enc = sample.enc_start + (cur_slice - 1) * 3
    ax_photo.text(
        0.04,
        0.94,
        f"SLICE {cur_slice}/{n_slices}  |  ENC {cur_enc}",
        transform=ax_photo.transAxes,
        color="#F8FAFC",
        fontsize=6.6,
        fontweight="bold",
        va="top",
        bbox={
            "boxstyle": "square,pad=0.25",
            "facecolor": "#0F172A",
            "edgecolor": "none",
            "alpha": 0.78,
        },
    )
    ax_photo.set_xticks([])
    ax_photo.set_yticks([])
    for spine in ax_photo.spines.values():
        spine.set_edgecolor(HEX_BORDER)
        spine.set_linewidth(1.0)

    # Clean hardware metadata rows below photo
    meta_rows = [
        ("Lane / Nozzle", f"CH-{sample.channel_id:02d} / VLV #{sample.nozzle_id}"),
        ("Transit Span", f"{sample.transit_steps} enc steps ({n_slices} slices)"),
        ("Gatekeeper", "PEEL (FLAG = 0)"),
        ("Reference Class", f"{sample.grade_code}"),
    ]
    for idx, (k_lbl, v_lbl) in enumerate(meta_rows):
        yy = 0.205 - idx * 0.041
        fig.text(0.032, yy, k_lbl, color=HEX_SUBTLE, fontsize=6.4, zorder=4)
        fig.text(
            0.268,
            yy,
            v_lbl,
            color=HEX_INK,
            fontsize=6.4,
            fontweight="bold",
            ha="right",
            zorder=4,
        )

    # ---------------- PANEL 2: 6-BAND VIS/NIR REFLECTANCE PROFILE ----------------
    fig.text(
        0.312,
        0.858,
        "2. MULTI-SPECTRAL SLICE PROFILE (VIS/NIR)",
        color=HEX_INK,
        fontsize=7.8,
        fontweight="bold",
        zorder=4,
    )
    fig.text(
        0.312,
        0.826,
        "Progressive O(1) Welford accumulation across belt slices",
        color=HEX_MUTED,
        fontsize=7.2,
        zorder=4,
    )

    ax_wave = fig.add_axes((0.348, 0.345, 0.294, 0.440), zorder=4)
    ax_wave.set_facecolor("#F8FAFC")
    ax_wave.grid(True, linestyle="--", linewidth=0.6, color=HEX_GRID)
    ax_wave.spines["top"].set_visible(False)
    ax_wave.spines["right"].set_visible(False)
    ax_wave.spines["left"].set_color(HEX_BORDER)
    ax_wave.spines["bottom"].set_color(HEX_BORDER)

    xs_all = np.arange(1, n_slices + 1, dtype=np.float64)
    vis_end = cur_slice
    channels = [
        (sample.ir3_kadc, "NIR-3", "#0F172A", "-"),
        (sample.ir1_kadc, "NIR-1", "#64748B", "--"),
        (sample.red_kadc, "Red", "#DC2626", "-"),
        (sample.green_kadc, "Green", "#16A34A", "-"),
        (sample.blue_kadc, "Blue", "#0284C7", "-"),
    ]
    for series, lbl, col, ls in channels:
        arr_y = np.asarray(series, dtype=np.float64)
        # Faint full reference envelope + solid active scan trace
        ax_wave.plot(xs_all, arr_y, color=col, linestyle=ls, linewidth=0.8, alpha=0.18)
        ax_wave.plot(
            xs_all[:vis_end],
            arr_y[:vis_end],
            color=col,
            linestyle=ls,
            linewidth=1.7,
            marker="o",
            markersize=3.0,
            label=lbl,
        )

    ax_wave.axvline(float(cur_slice), color=HEX_BLUE, linewidth=1.1, linestyle=":")
    ax_wave.set_xlim(0.7, n_slices + 0.3)
    ax_wave.set_ylim(0.0, 5.1)
    ax_wave.set_xticks(list(range(1, n_slices + 1)))
    ax_wave.tick_params(axis="both", labelsize=6.6, colors=HEX_MUTED)
    ax_wave.set_xlabel("Slice Index (frame_id)", fontsize=6.9, color=HEX_MUTED, labelpad=2)
    ax_wave.set_ylabel("Reflectance (kADC)", fontsize=6.9, color=HEX_MUTED, labelpad=3)
    ax_wave.legend(
        loc="upper right",
         ncol=3,
        fontsize=5.9,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor=HEX_BORDER,
    )

    # Illumination-Invariant Welford Feature Strip below plot
    fig.text(
        0.312,
        0.242,
        "INVARIANT SPECTRAL RATIOS (ZERO-ADC SHIFT)",
        color=HEX_SUBTLE,
        fontsize=6.7,
        fontweight="bold",
        zorder=4,
    )
    inv_metrics = [
        ("R-Chromaticity", f"{sample.r_chrom:.3f}"),
        ("G-Chromaticity", f"{sample.g_chrom:.3f}"),
        ("RG-NDVI Index", f"{sample.rg_ndvi:+.3f}"),
        ("Equatorial Hue", f"{sample.hue_deg:.1f}°"),
    ]
    for idx, (m_name, m_val) in enumerate(inv_metrics):
        col_x = 0.312 + (idx % 2) * 0.172
        row_y = 0.168 - (idx // 2) * 0.088
        pill = FancyBboxPatch(
            (col_x, row_y - 0.020),
            0.160,
            0.068,
            boxstyle="round,pad=0.0,rounding_size=0.006",
            transform=fig.transFigure,
            facecolor="#F8FAFC",
            edgecolor=HEX_GRID,
            linewidth=0.9,
            zorder=3,
        )
        fig.patches.append(pill)
        fig.text(col_x + 0.010, row_y + 0.028, m_name, color=HEX_SUBTLE, fontsize=6.4, zorder=4)
        fig.text(
            col_x + 0.010,
            row_y - 0.004,
            m_val,
            color=HEX_INK,
            fontsize=8.2,
            fontweight="bold",
            zorder=4,
        )

    # ---------------- PANEL 3: PLC FUNCTION BLOCK & BUYER RECIPE ----------------
    fig.text(
        0.686,
        0.858,
        "3. PLC DECISION (FB_TomatoSorter)",
        color=HEX_INK,
        fontsize=7.8,
        fontweight="bold",
        zorder=4,
    )
    fig.text(
        0.686,
        0.826,
        "Active Spec: Retail Ready (Keep >= 70.0%)",
        color=HEX_BLUE,
        fontsize=7.2,
        fontweight="bold",
        zorder=4,
    )

    # Posterior Class Probability Horizontal Bar Chart
    ax_prob = fig.add_axes((0.748, 0.525, 0.218, 0.265), zorder=4)
    ax_prob.set_facecolor("#FFFFFF")
    ax_prob.spines["top"].set_visible(False)
    ax_prob.spines["right"].set_visible(False)
    ax_prob.spines["left"].set_color(HEX_BORDER)
    ax_prob.spines["bottom"].set_color(HEX_BORDER)
    ax_prob.grid(True, axis="x", linestyle="--", linewidth=0.5, color=HEX_GRID)

    y_pos = np.arange(5)
    scale_factor = 1.0 if locked else (0.45 + 0.55 * scan_progress)
    disp_probs = [p * 100.0 * scale_factor for p in sample.probs]
    ax_prob.barh(
        y_pos,
        disp_probs,
        color=STAGE_COLORS,
        height=0.60,
        edgecolor="#0F172A",
        linewidth=0.4,
    )
    ax_prob.set_yticks(y_pos)
    ax_prob.set_yticklabels(STAGE_SHORT_LABELS, fontsize=6.2, color=HEX_INK)
    ax_prob.invert_yaxis()
    ax_prob.set_xlim(0, 112)
    ax_prob.set_xticks([0, 50, 100])
    ax_prob.tick_params(axis="x", labelsize=6.0, colors=HEX_MUTED)
    ax_prob.set_xlabel("FP32 Forest Probability (%)", fontsize=6.2, color=HEX_MUTED, labelpad=2)
    for yi, pv in enumerate(disp_probs):
        if pv >= 1.0:
            ax_prob.text(
                min(96.0, pv + 2.5),
                yi,
                f"{pv:.1f}%",
                va="center",
                fontsize=5.9,
                color=HEX_INK,
            )

    # Linear Expected Ripeness Calibration Gauge (0% - 100%)
    fig.text(
        0.686,
        0.415,
        f"Expected Ripeness: {sample.ripeness_pct:.1f}%  (Cutoff: 70.0%)",
        color=HEX_INK,
        fontsize=6.6,
        fontweight="bold",
        zorder=4,
    )
    ax_gauge = fig.add_axes((0.686, 0.332, 0.284, 0.055), zorder=4)
    ax_gauge.set_xlim(0, 100)
    ax_gauge.set_ylim(0, 1)
    ax_gauge.axvspan(0, 70, color="#F1F5F9", alpha=1.0)
    ax_gauge.axvspan(70, 100, color="#DCFCE7", alpha=0.95)
    ax_gauge.axvline(70.0, color=HEX_AMBER, linewidth=1.6, linestyle="--")

    disp_rip = (
        sample.ripeness_pct
        if locked
        else (sample.ripeness_pct * (0.6 + 0.4 * scan_progress))
    )
    bar_col = HEX_PASS_BORDER if sample.keep else HEX_FAIL_BORDER
    ax_gauge.barh([0.5], [disp_rip], height=0.52, color=bar_col, alpha=0.88)
    ax_gauge.set_yticks([])
    ax_gauge.set_xticks([0, 25, 50, 70, 100])
    ax_gauge.set_xticklabels(["0%", "25%", "50%", "70%", "100%"], fontsize=6.1, color=HEX_MUTED)
    for sp in ax_gauge.spines.values():
        sp.set_edgecolor(HEX_BORDER)
        sp.set_linewidth(0.9)

    # Deterministic PLC Output Register Status Block
    if not locked:
        box_bg, box_bd, box_fg = HEX_SCAN_BG, HEX_BORDER, HEX_MUTED
        headline = f"ACQUIRING SLICES ({cur_slice}/{n_slices})..."
        subline = "Updating Welford mean/M2 registers (368 B/lane)"
    elif sample.keep:
        box_bg, box_bd, box_fg = HEX_PASS_BG, HEX_PASS_BORDER, HEX_PASS_FG
        headline = "PLC OUTPUT: KEEP  (VALVE CLOSED)"
        subline = f"Conf {sample.confidence_pct:.1f}%  •  {sample.reason_label}"
    else:
        box_bg, box_bd, box_fg = HEX_FAIL_BG, HEX_FAIL_BORDER, HEX_FAIL_FG
        headline = f"PLC OUTPUT: EJECT  (VLV #{sample.nozzle_id} @ {sample.enc_trigger})"
        subline = f"Conf {sample.confidence_pct:.1f}%  •  {sample.reason_label}"

    out_box = FancyBboxPatch(
        (0.686, 0.055),
        0.284,
        0.185,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        transform=fig.transFigure,
        facecolor=box_bg,
        edgecolor=box_bd,
        linewidth=1.4,
        zorder=3,
    )
    fig.patches.append(out_box)
    fig.text(
        0.828,
        0.176,
        headline,
        color=box_fg,
        fontsize=7.8,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )
    fig.text(
        0.828,
        0.122,
        subline,
        color=box_fg,
        fontsize=6.5,
        ha="center",
        va="center",
        zorder=4,
    )
    fig.text(
        0.828,
        0.078,
        "Register: tg_eject_command_t / ST_TgDecision",
        color=HEX_SUBTLE,
        fontsize=6.1,
        ha="center",
        va="center",
        zorder=4,
    )

    return _fig_to_pil_rgb(fig, (920, 440))


def generate_hero_gif(output_path: Path) -> Path:
    """Render a crisp 920x440 B2B engineering telemetry GIF using real photos & Matplotlib plots."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    photos_dir = resolve_repo_root() / "data" / "photos"

    loaded_photos = [
        _load_cropped_conveyor_photo(photos_dir, spec.photo_filename, (360, 360))
        for spec in _REAL_FIELD_SAMPLES
    ]

    rgb_frames: list[Image.Image] = []
    durations_ms: list[int] = []
    n_samples = len(_REAL_FIELD_SAMPLES)

    # Open on 75% Red-Orange (KEEP) and rotate so Frame 0 displays the locked PLC decision
    ordered_pairs = [
        (_REAL_FIELD_SAMPLES[2], loaded_photos[2]),
        (_REAL_FIELD_SAMPLES[0], loaded_photos[0]),
        (_REAL_FIELD_SAMPLES[3], loaded_photos[3]),
        (_REAL_FIELD_SAMPLES[1], loaded_photos[1]),
    ]

    # 5 unique progressive scan steps per sample (4 * 5 = 20 unique frames; locked step holds 1.35s)
    for s_idx, (spec, photo_arr) in enumerate(ordered_pairs):
        for prog in (0.25, 0.45, 0.65, 0.85, 1.00):
            is_done = prog >= 1.0
            rgb_frames.append(
                _render_hero_frame(
                    spec,
                    photo_arr,
                    prog,
                    locked=is_done,
                    sample_idx=s_idx,
                    total_samples=n_samples,
                )
            )
            durations_ms.append(1350 if is_done else 170)

    # Rotate by 4 frames so Frame 0 opens on the locked KEEP readout for static thumbnails
    rgb_frames = rgb_frames[4:] + rgb_frames[:4]
    durations_ms = durations_ms[4:] + durations_ms[:4]

    # Per-frame local 256-color quantization preserves smooth photographic gradients & clean UI
    quantized_frames = [
        frame.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        for frame in rgb_frames
    ]

    quantized_frames[0].save(
        output_path,
        format="GIF",
        save_all=True,
        append_images=quantized_frames[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
    )
    return output_path


def generate_social_preview_png(output_path: Path) -> Path:
    """Render a 1280x640 corporate B2B OpenGraph technical datasheet banner."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    photos_dir = resolve_repo_root() / "data" / "photos"

    fig = Figure(figsize=(12.8, 6.4), dpi=200, facecolor=HEX_CANVAS)

    # Top Navy Corporate Accent Band
    top_band = Rectangle(
        (0.0, 0.965),
        1.0,
        0.035,
        transform=fig.transFigure,
        facecolor=HEX_HEADER,
        edgecolor="none",
        zorder=2,
    )
    fig.patches.append(top_band)

    # Title & Executive Positioning
    fig.text(
        0.042,
        0.892,
        "Tomato Grading ML",
        color=HEX_INK,
        fontsize=24.0,
        fontweight="bold",
        va="center",
    )
    fig.text(
        0.958,
        0.895,
        "MIT OPEN-SOURCE INDUSTRIAL PLATFORM",
        color=HEX_BLUE,
        fontsize=9.2,
        fontweight="bold",
        ha="right",
        va="center",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": "#E0F2FE",
            "edgecolor": "#BAE6FD",
            "linewidth": 1.0,
        },
    )
    fig.text(
        0.042,
        0.828,
        (
            "Multi-Spectral Optical Line-Scan Sorting   •   "
            "Zero-Heap ISO C99 / C++17 & IEC 61131-3 PLC SDK   •   "
            "Touchscreen SCADA HMI"
        ),
        color=HEX_MUTED,
        fontsize=10.8,
        va="center",
    )

    # Left Card: 5 Real Conveyor Ripeness Photographs + Continuous Calibration Scale
    _draw_card(fig, 0.042, 0.285, 0.595, 0.495)
    fig.text(
        0.060,
        0.738,
        "OPTICAL RIPENESS CALIBRATION SCALE  (REAL LINE-SCAN SPECIMENS • 0% TO 100%)",
        color=HEX_INK,
        fontsize=8.8,
        fontweight="bold",
    )

    photo_specs = [
        ("01_green.jpg", "0% Green", "STD_GREEN", "#2EA043"),
        ("02_yellow_green.jpg", "25% Breaker", "STD_BREAKER", "#9BB830"),
        ("03_orange_yellow.jpg", "50% Turning", "STD_TURNING", "#E89C25"),
        ("04_red_orange.jpg", "75% Red-Orange", "STD_LIGHT_RED", "#EB5A28"),
        ("05_full_red.jpg", "100% Full Red", "STD_MATURE_RED", "#D62828"),
    ]
    for idx, (fname, title_lbl, code_lbl, col_hex) in enumerate(photo_specs):
        px = 0.060 + idx * 0.114
        arr = _load_cropped_conveyor_photo(photos_dir, fname, (240, 240))
        ax_p = fig.add_axes((px, 0.445, 0.100, 0.255), zorder=4)
        ax_p.imshow(arr)
        ax_p.set_xticks([])
        ax_p.set_yticks([])
        for sp in ax_p.spines.values():
            sp.set_edgecolor(col_hex)
            sp.set_linewidth(2.0)
        fig.text(
            px + 0.050,
            0.412,
            title_lbl,
            color=HEX_INK,
            fontsize=7.8,
            fontweight="bold",
            ha="center",
        )
        fig.text(
            px + 0.050,
            0.383,
            code_lbl,
            color=HEX_SUBTLE,
            fontsize=6.6,
            ha="center",
        )

    # Continuous Threshold Bar under the 5 photos
    ax_bar = fig.add_axes((0.060, 0.326, 0.558, 0.036), zorder=4)
    grad = np.linspace(0, 1, 256).reshape(1, 256)
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("ripeness", list(STAGE_COLORS))
    ax_bar.imshow(grad, aspect="auto", cmap=cmap, extent=(0, 100, 0, 1))
    ax_bar.axvline(70.0, color="#0F172A", linewidth=2.2)
    ax_bar.set_yticks([])
    ax_bar.set_xticks([0, 25, 50, 70, 100])
    ax_bar.set_xticklabels(
        ["0%", "25%", "50%", "70% Retail Cutoff", "100%"],
        fontsize=7.0,
        fontweight="bold",
        color=HEX_INK,
    )
    for sp in ax_bar.spines.values():
        sp.set_edgecolor(HEX_BORDER)

    # Right Card: Cherry Cultivar Matrix & PLC Target Architecture
    _draw_card(fig, 0.655, 0.285, 0.303, 0.495)
    fig.text(
        0.673,
        0.738,
        "GOURMET CHERRY CULTIVARS & PLC TARGETS",
        color=HEX_INK,
        fontsize=8.8,
        fontweight="bold",
    )
    cherry_rows = [
        ("Yellow Cherry (CHR_YELLOW)", "100.0% CV", "#F4C430"),
        ("Red Cherry (CHR_RED)", "100.0% CV", "#D92525"),
        ("Dark Green Specialty (CHR_DARK_GREEN)", "100.0% CV", "#2F6F4E"),
    ]
    for idx, (c_name, c_acc, c_hex) in enumerate(cherry_rows):
        ry = 0.655 - idx * 0.082
        sw = Rectangle(
            (0.673, ry - 0.012),
            0.014,
            0.045,
            transform=fig.transFigure,
            facecolor=c_hex,
            edgecolor=HEX_INK,
            linewidth=0.6,
            zorder=4,
        )
        fig.patches.append(sw)
        fig.text(
            0.696,
            ry + 0.016,
            c_name,
            color=HEX_INK,
            fontsize=7.6,
            fontweight="bold",
            zorder=4,
        )
        fig.text(
            0.696,
            ry - 0.009,
            f"Multi-color bitmask selection  •  {c_acc}",
            color=HEX_SUBTLE,
            fontsize=6.7,
            zorder=4,
        )

    fig.text(
        0.673,
        0.415,
        "DIRECT DETERMINISTIC PLC CODEGEN",
        color=HEX_SUBTLE,
        fontsize=7.2,
        fontweight="bold",
        zorder=4,
    )
    targets = [
        "• ISO C99 & C++17 (-fno-exceptions -fno-rtti)",
        "• IEC 61131-3 Structured Text (CODESYS / TwinCAT / SCL)",
        "• ESP32 Embedded & WebAssembly Digital Twin",
    ]
    for idx, t_str in enumerate(targets):
        fig.text(0.673, 0.378 - idx * 0.032, t_str, color=HEX_INK, fontsize=7.1, zorder=4)

    # Bottom 4 Corporate Engineering KPI Tiles
    kpis = [
        (
            "100.0%",
            "Cross-Campaign Parity",
            "Day 1 -> Day 2 shift (vs 89.2% raw ADC)",
            HEX_PASS_BORDER,
        ),
        (
            "98.88%",
            "Ordinal ±1 Stage Accuracy",
            "QWK 0.953  •  95.15% @ >= 70% cutoff",
            HEX_BLUE,
        ),
        (
            "63.70 KB",
            "Static Flash ROM Tables",
            "3,678 8-byte nodes  •  368 B/lane RAM",
            HEX_INK,
        ),
        (
            "0 B / < 1 µs",
            "Zero Heap Allocation",
            "Deterministic WCET across 32 lanes",
            HEX_BLUE,
        ),
    ]
    for idx, (big_num, k_title, k_sub, accent_col) in enumerate(kpis):
        kx = 0.042 + idx * 0.236
        _draw_card(fig, kx, 0.048, 0.218, 0.198)
        top_bar = Rectangle(
            (kx, 0.238),
            0.218,
            0.008,
            transform=fig.transFigure,
            facecolor=accent_col,
            edgecolor="none",
            zorder=3,
        )
        fig.patches.append(top_bar)
        fig.text(
            kx + 0.018,
            0.182,
            big_num,
            color=accent_col,
            fontsize=17.5,
            fontweight="bold",
            zorder=4,
        )
        fig.text(
            kx + 0.018,
            0.122,
            k_title,
            color=HEX_INK,
            fontsize=8.4,
            fontweight="bold",
            zorder=4,
        )
        fig.text(kx + 0.018, 0.080, k_sub, color=HEX_SUBTLE, fontsize=6.9, zorder=4)

    out_img = _fig_to_pil_rgb(fig, (1280, 640))
    out_img.save(output_path, format="PNG", optimize=True)
    return output_path
