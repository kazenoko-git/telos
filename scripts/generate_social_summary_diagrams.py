#!/usr/bin/env python3
"""
Télos Social Media & Publication Diagram Generator (X / Twitter & LinkedIn).

Generates two presentation-grade, high-DPI (16:9 aspect ratio) visual cards
matching the Télos research paper cream/ivory design system:
  1. `figures/telos_social_overall_leaderboard.png`:
     The Definitive 5-Model Edge LLM Leaderboard & "Best Overall" Verdict Card.
     (Overall scores, suite wins, memory footprint, and categorical winner badges).
  2. `figures/telos_social_repetition_analysis.png`:
     Generation Dynamics, Repetition & Degenerate Infinite Loop Analysis Card.
     (Runaway loop rates, token generation lengths, and the 2-bit reasoning audit).

Design System Tokens:
  - Canvas: #FDF9F5 (Warm cream/ivory)
  - Card: #F4EBE1 (Parchment card background)
  - Border: #E8DFD5 (Subtle sepia borders)
  - Typography: Outfit / Avenir Next / Helvetica Neue / Sans-Serif
  - Contrast: #2D2A26 (Deep espresso text), #5C554D (Muted taupe)
"""

import os
import sys
import textwrap
from pathlib import Path
from typing import Dict, Any, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
LOGO_PATH = PROJECT_ROOT / "logos" / "telos_logo.png"

OUTPUT_LEADERBOARD_PNG = FIGURES_DIR / "telos_social_overall_leaderboard.png"
OUTPUT_REPETITION_PNG = FIGURES_DIR / "telos_social_repetition_analysis.png"

# Color tokens extracted from Télos paper styling
COLOR_BG_PAGE = "#FDF9F5"       # Warm ivory page background
COLOR_BG_CARD = "#F4EBE1"       # Soft parchment container
COLOR_BG_INNER = "#EFE5D9"      # Inner card / pill fill
COLOR_TEXT_MAIN = "#2D2A26"     # Deep espresso charcoal text
COLOR_TEXT_MUTED = "#5C554D"    # Muted warm taupe text
COLOR_BORDER = "#E8DFD5"        # Delicate border tone
COLOR_BORDER_STRONG = "#D8CDBD" # Stronger card border
COLOR_GRID = "#E5D9C5"          # Cartesian dotted grid
COLOR_SPINE = "#C8BFB4"         # Axis spine

# Model Identity Palette
MODEL_COLORS = {
    "IBM Granite 4.2 3B": "#D97706",         # Warm Terracotta Amber
    "Apple AFM-3 Core Adv": "#2563EB",       # Royal Blue
    "Google Gemma 4 E4B": "#7C3AED",         # Deep Amethyst Purple
    "Ternary Bonsai 4B": "#0284C7",          # Electric Cyan / Sky Blue
    "LiquidAI LFM 2.5 8B": "#059669",        # Forest Emerald Green
}

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Outfit", "Avenir Next", "Helvetica Neue", "Arial", "sans-serif"]
FONT_FAMILY = "sans-serif"


def get_clean_logo_image() -> Image.Image:
    """Extracts and tints the Télos logo for seamless blending on cream canvas."""
    if not LOGO_PATH.exists():
        return None
    img = Image.open(LOGO_PATH).convert("RGBA")
    arr = np.array(img).copy()
    
    # White background (RGB > 240) becomes transparent
    mask = (arr[:, :, 0] > 240) & (arr[:, :, 1] > 240) & (arr[:, :, 2] > 240)
    arr[mask, 3] = 0

    # Non-white pixels tinted towards deep espresso #2D2A26
    non_transparent = ~mask
    for c, target_val in enumerate([45, 42, 38]):
        arr[non_transparent, c] = target_val

    return Image.fromarray(arr)


# ==============================================================================
# DIAGRAM 1: OVERALL LEADERBOARD & "BEST OVERALL" VERDICT (SOCIAL 16:9)
# ==============================================================================

def generate_social_overall_leaderboard():
    """
    Renders the definitive 5-model comparative leaderboard & verdict card.
    Optimized for viral readability on X (Twitter) and LinkedIn feeds (16:9).
    """
    fig = plt.figure(figsize=(16.0, 9.0), dpi=300, facecolor=COLOR_BG_PAGE)

    # Background canvas axis (zorder=0) so card patches sit strictly behind all plots & text
    ax_bg = fig.add_axes([0, 0, 1, 1], zorder=0)
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")

    # -------------------------------------------------------------------------
    # 1. Top Header Band
    # -------------------------------------------------------------------------
    logo = get_clean_logo_image()
    if logo is not None:
        logo_ax = fig.add_axes([0.045, 0.900, 0.12, 0.065], anchor="NW", zorder=5)
        logo_ax.imshow(logo)
        logo_ax.axis("off")

    fig.text(0.175, 0.938, "TÉLOS EDGE LLM BENCHMARK: 5-MODEL SHOWDOWN",
             fontsize=19, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, va="center", zorder=5)
    fig.text(0.175, 0.908, "3,147 Standardized Benchmark Tasks Across 7 Domains | Apple Silicon Unified Memory Evaluation",
             fontsize=10.5, fontfamily=FONT_FAMILY, color=COLOR_TEXT_MUTED, va="center", zorder=5)

    # Header Tag Pill (Right)
    badge_rect = patches.FancyBboxPatch(
        (0.73, 0.900), 0.225, 0.050,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        facecolor=COLOR_BG_CARD, edgecolor=COLOR_BORDER, linewidth=1.2
    )
    ax_bg.add_patch(badge_rect)
    fig.text(0.8425, 0.925, "OFFICIAL EVALUATION AUDIT • 2026",
             fontsize=8.5, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN,
             ha="center", va="center", zorder=5)

    # -------------------------------------------------------------------------
    # 2. Left Container: Leaderboard Bar Chart (X: 0.045 to 0.585, Y: 0.08 to 0.875)
    # -------------------------------------------------------------------------
    left_card = patches.FancyBboxPatch(
        (0.045, 0.080), 0.540, 0.795,
        boxstyle="round,pad=0.012,rounding_size=0.016",
        facecolor=COLOR_BG_CARD, edgecolor=COLOR_BORDER, linewidth=1.2
    )
    ax_bg.add_patch(left_card)

    fig.text(0.068, 0.840, "Aggregate Multi-Suite Leaderboard (Pass@1 Accuracy)",
             fontsize=13.5, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, zorder=5)
    fig.text(0.068, 0.816, "Ranked by aggregate accuracy across 3,147 standardized tasks (ARC, MMLU, GPQA, MATH, Code, Tools, Cyber)",
             fontsize=9.0, fontfamily=FONT_FAMILY, color=COLOR_TEXT_MUTED, zorder=5)

    # Leaderboard Data
    models = [
        "IBM Granite 4.2 3B",
        "Apple AFM-3 Core Adv",
        "Google Gemma 4 E4B",
        "Ternary Bonsai 4B",
        "LiquidAI LFM 2.5 8B"
    ]
    scores = [68.99, 66.00, 64.00, 57.17, 55.90]
    tasks_passed = ["2,171 / 3,147 solved", "2,077 / 3,147 solved", "2,014 / 3,147 solved", "1,799 / 3,147 solved", "1,759 / 3,147 solved"]
    memory_info = ["4-bit MLX • 2.1 GB", "System IPC • ~1.3 GB", "4-bit MLX • 3.2 GB", "2-bit MLX • 1.2 GB", "4-bit MLX • 4.8 GB"]
    badges = [
        "[#1 AGGREGATE] Volume Leader",
        "[#2 GENERALIST] OS Integrated",
        "[WINNER: 5/7] Top Reasoning",
        "[2-BIT KING] Extreme Efficiency",
        "[STEM WINNER] Science Specialist"
    ]

    # Horizontal Bar Plot Axes with generous vertical breathing room
    ax_bar = fig.add_axes([0.068, 0.245, 0.495, 0.545], zorder=4)
    ax_bar.set_facecolor(COLOR_BG_CARD)
    ax_bar.grid(True, axis="x", linestyle=(0, (3, 3)), color=COLOR_GRID, linewidth=1.1, zorder=0)
    ax_bar.set_axisbelow(True)

    for sp in ["top", "right", "left", "bottom"]:
        ax_bar.spines[sp].set_visible(False)

    y_pos = np.arange(len(models))
    y_pos_rev = y_pos[::-1]  # Top model on top

    bar_height = 0.32
    for idx, (model, score, color) in enumerate(zip(models, scores, [MODEL_COLORS[m] for m in models])):
        y = y_pos_rev[idx]
        
        # Track background
        ax_bar.barh(y, 100, height=bar_height, color=COLOR_BG_INNER, edgecolor="none", zorder=1)
        
        # Filled score bar
        ax_bar.barh(y, score, height=bar_height, color=color, edgecolor="none", zorder=2)

        # Label above bar: Model name on left, badge on right
        ax_bar.text(
            0.5, y + 0.26,
            f"{model}",
            fontsize=10.8, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, va="bottom"
        )
        ax_bar.text(
            100.0, y + 0.26,
            badges[idx],
            fontsize=8.5, fontweight="bold", fontfamily=FONT_FAMILY, color=color, ha="right", va="bottom"
        )

        # Subtext below bar: Memory footprint & tasks solved
        ax_bar.text(
            0.5, y - 0.25,
            f"{memory_info[idx]}   |   {tasks_passed[idx]}",
            fontsize=8.2, fontfamily=FONT_FAMILY, color=COLOR_TEXT_MUTED, va="top"
        )

        # Score percentage annotation
        ax_bar.text(
            score + 1.2, y,
            f"{score:.2f}%",
            fontsize=11.5, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, va="center"
        )

    ax_bar.set_xlim(0, 108)
    ax_bar.set_ylim(-0.8, 4.6)
    ax_bar.set_xticks([0, 20, 40, 60, 80, 100])
    ax_bar.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=8.5, color=COLOR_TEXT_MUTED)
    ax_bar.set_yticks([])

    # Suite Wins Breakdown Strip inside Left Card (Y: 0.098 to 0.215)
    strip_rect = patches.FancyBboxPatch(
        (0.065, 0.098), 0.500, 0.120,
        boxstyle="round,pad=0.008,rounding_size=0.010",
        facecolor=COLOR_BG_INNER, edgecolor=COLOR_BORDER, linewidth=1.0
    )
    ax_bg.add_patch(strip_rect)

    fig.text(0.078, 0.194, "SUITE DOMINANCE & FIRST-PLACE WINS (7 BENCHMARK SUITES):",
             fontsize=8.5, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, zorder=5)
    
    medals_lines = [
        ("• Google Gemma 4 E4B:", "Won 5 of 7 Suites (HumanEval 82.3%, MATH 67.1%, GPQA 43.9%, Tools 80.0%, Cyber 56.0%)"),
        ("• IBM Granite 4.2 3B:", "Won 1 Suite  (ARC Challenge 86.6% Champion, #2 in MATH at 64.7%)"),
        ("• LiquidAI LFM 2.5 8B:", "Won 1 Suite  (MMLU Science & STEM 73.1% Champion)"),
        ("• Ternary Bonsai 4B:", "2x Runner-Up (HumanEval 73.8%, GPQA 32.3%, Beats Granite/Gemma in MMLU 63.8%)")
    ]
    for i, (head, body) in enumerate(medals_lines):
        y_line = 0.172 - i * 0.020
        fig.text(0.078, y_line, head, fontsize=7.8, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, zorder=5)
        fig.text(0.185, y_line, body, fontsize=7.8, fontfamily=FONT_FAMILY, color=COLOR_TEXT_MUTED, zorder=5)

    # -------------------------------------------------------------------------
    # 3. Right Container: "Which Model is Best Overall?" (X: 0.605 to 0.955)
    # -------------------------------------------------------------------------
    right_card = patches.FancyBboxPatch(
        (0.605, 0.080), 0.350, 0.795,
        boxstyle="round,pad=0.012,rounding_size=0.016",
        facecolor=COLOR_BG_CARD, edgecolor=COLOR_BORDER, linewidth=1.2
    )
    ax_bg.add_patch(right_card)

    fig.text(0.622, 0.840, "Final Verdict: Which Model is Best Overall?",
             fontsize=13.5, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, zorder=5)
    fig.text(0.622, 0.816, "Empirical recommendation based on operational deployment requirements:",
             fontsize=9.0, fontfamily=FONT_FAMILY, color=COLOR_TEXT_MUTED, zorder=5)

    # 4 Categorical Winner Cards (perfectly spaced within Y: 0.15 to 0.78)
    verdict_cards = [
        {
            "category": "BEST REASONING & AGENTIC POWER",
            "winner": "Google Gemma 4 E4B",
            "color": MODEL_COLORS["Google Gemma 4 E4B"],
            "badge": "[5 OF 7 SUITES WON]",
            "body": "Swept 5 out of 7 benchmarks. Highest coding (HumanEval 82.3%), highest MATH (67.1%), and highest PhD Science (GPQA 43.9%). The definitive choice for autonomous agents, tool use, and multi-step reasoning.",
            "y": 0.640
        },
        {
            "category": "HIGHEST AGGREGATE ACCURACY",
            "winner": "IBM Granite 4.2 3B",
            "color": MODEL_COLORS["IBM Granite 4.2 3B"],
            "badge": "[#1 OVERALL: 68.99%]",
            "body": "Solved 2,171 of 3,147 tasks (68.99%). Undisputed champion in ARC common sense (86.6%) and strong in math (64.7%). Best choice for high-throughput single-turn question answering.",
            "y": 0.480
        },
        {
            "category": "EDGE & VRAM EFFICIENCY KING",
            "winner": "Ternary Bonsai 4B",
            "color": MODEL_COLORS["Ternary Bonsai 4B"],
            "badge": "[47.6% ACC / GB VRAM]",
            "body": "Extreme 2-bit quantization (~1.2 GB VRAM). Achieves 57.17% overall, outperforming 4-bit models in MMLU Science (63.8%) and HumanEval (73.8%). 2.4x more memory efficient than standard 4-bit models.",
            "y": 0.320
        },
        {
            "category": "STEM & ACADEMIC SCIENCE SPECIALIST",
            "winner": "LiquidAI LFM 2.5 8B",
            "color": MODEL_COLORS["LiquidAI LFM 2.5 8B"],
            "badge": "[#1 MMLU: 73.11%]",
            "body": "Hybrid convolution-attention architecture achieves the single highest MMLU Science score (73.11%), outperforming all other models in domain-specific academic science.",
            "y": 0.160
        }
    ]

    card_h = 0.136
    for vc in verdict_cards:
        y_bottom = vc["y"]
        
        # Mini Card Box
        mini_card = patches.FancyBboxPatch(
            (0.620, y_bottom), 0.320, card_h,
            boxstyle="round,pad=0.008,rounding_size=0.010",
            facecolor=COLOR_BG_PAGE, edgecolor=vc["color"], linewidth=1.5
        )
        ax_bg.add_patch(mini_card)

        # Header Category
        fig.text(0.632, y_bottom + card_h - 0.022, vc["category"],
                 fontsize=7.8, fontweight="bold", fontfamily=FONT_FAMILY, color=vc["color"], zorder=5)
        
        # Winner & Badge
        fig.text(0.632, y_bottom + card_h - 0.046, vc["winner"],
                 fontsize=11.2, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, zorder=5)
        fig.text(0.925, y_bottom + card_h - 0.046, vc["badge"],
                 fontsize=8.0, fontweight="bold", fontfamily=FONT_FAMILY, color=vc["color"], ha="right", zorder=5)

        # Wrapped Body Description
        wrapped_body = textwrap.fill(vc["body"], width=54)
        fig.text(0.632, y_bottom + card_h - 0.064, wrapped_body,
                 fontsize=7.6, fontfamily=FONT_FAMILY, color=COLOR_TEXT_MUTED, linespacing=1.28, va="top", zorder=5)

    # -------------------------------------------------------------------------
    # 4. Bottom Footer Ribbon
    # -------------------------------------------------------------------------
    fig.text(0.045, 0.035, "TÉLOS FOUNDATION BENCHMARK • 3,147 TASKS ON APPLE M5 PRO • STANDARDIZED EVALUATION SUITE • REPRODUCIBLE AT GITHUB.COM/TELOS-AI/TELOS",
             fontsize=8.0, fontweight="600", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MUTED, zorder=5)

    plt.savefig(OUTPUT_LEADERBOARD_PNG, facecolor=COLOR_BG_PAGE, edgecolor="none", dpi=300)
    plt.close()
    print(f"[OK] Generated Social Overall Leaderboard: {OUTPUT_LEADERBOARD_PNG}")


# ==============================================================================
# DIAGRAM 2: REPETITION ANALYSIS & GENERATION DYNAMICS (SOCIAL 16:9)
# ==============================================================================

def generate_social_repetition_analysis():
    """
    Renders the dedicated Repetition Dynamics, Degenerate Runaway Loops,
    and 2-Bit Reasoning Audit Card for social media sharing (16:9).
    """
    fig = plt.figure(figsize=(16.0, 9.0), dpi=300, facecolor=COLOR_BG_PAGE)

    ax_bg = fig.add_axes([0, 0, 1, 1], zorder=0)
    ax_bg.set_xlim(0, 1)
    ax_bg.set_ylim(0, 1)
    ax_bg.axis("off")

    # -------------------------------------------------------------------------
    # 1. Top Header Band
    # -------------------------------------------------------------------------
    logo = get_clean_logo_image()
    if logo is not None:
        logo_ax = fig.add_axes([0.045, 0.900, 0.12, 0.065], anchor="NW", zorder=5)
        logo_ax.imshow(logo)
        logo_ax.axis("off")

    fig.text(0.175, 0.938, "TÉLOS AUDIT: GENERATION DYNAMICS & REPETITION ANALYSIS",
             fontsize=19, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, va="center", zorder=5)
    fig.text(0.175, 0.908, "Investigating Reasoning Depth vs. Degenerate Infinite Loops across 5 Edge Architectures (3,147 Tasks)",
             fontsize=10.5, fontfamily=FONT_FAMILY, color=COLOR_TEXT_MUTED, va="center", zorder=5)

    # Header Tag Badge (Right)
    badge_rect = patches.FancyBboxPatch(
        (0.72, 0.900), 0.235, 0.050,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        facecolor=COLOR_BG_CARD, edgecolor=COLOR_BORDER, linewidth=1.2
    )
    ax_bg.add_patch(badge_rect)
    fig.text(0.8375, 0.925, "TOKEN QUALITY & LOOP AUDIT",
             fontsize=8.5, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN,
             ha="center", va="center", zorder=5)

    # -------------------------------------------------------------------------
    # 2. Panel A: Degenerate Runaway Loop Rate (X: 0.045 to 0.335)
    # -------------------------------------------------------------------------
    card_a = patches.FancyBboxPatch(
        (0.045, 0.235), 0.290, 0.640,
        boxstyle="round,pad=0.012,rounding_size=0.016",
        facecolor=COLOR_BG_CARD, edgecolor=COLOR_BORDER, linewidth=1.2
    )
    ax_bg.add_patch(card_a)

    fig.text(0.065, 0.840, "Panel A: Degenerate Runaway Loop Rate",
             fontsize=12.0, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, zorder=5)
    fig.text(0.065, 0.816, "% of tasks failing in infinite loops (Lower is Better, 0% = Flawless)",
             fontsize=8.2, fontfamily=FONT_FAMILY, color=COLOR_TEXT_MUTED, zorder=5)

    models_loop = [
        "Ternary Bonsai 4B",
        "Google Gemma 4 E4B",
        "Apple AFM-3 Core",
        "LiquidAI LFM 8B",
        "IBM Granite 4.2 3B"
    ]
    loop_rates = [0.81, 4.10, 23.40, 28.50, 36.80]
    loop_colors = ["#0284C7", "#7C3AED", "#2563EB", "#059669", "#D97706"]
    loop_notes = [
        "Only 5 loops in 616 length-cutoffs (99.2% real derivations!)",
        "Remarkably stable; clean stopping tokens",
        "Loops on 67.2% GPQA & 73.3% MATH",
        "Loops on 90.9% GPQA & 61.6% MATH",
        "Severe circular reasoning in GPQA/MATH"
    ]

    ax_a = fig.add_axes([0.068, 0.260, 0.245, 0.530], zorder=4)
    ax_a.set_facecolor(COLOR_BG_CARD)
    ax_a.grid(True, axis="x", linestyle=(0, (3, 3)), color=COLOR_GRID, linewidth=1.1, zorder=0)
    ax_a.set_axisbelow(True)

    for sp in ["top", "right", "left", "bottom"]:
        ax_a.spines[sp].set_visible(False)

    y_loop = np.arange(len(models_loop))[::-1]
    for idx, (m, r, c) in enumerate(zip(models_loop, loop_rates, loop_colors)):
        y = y_loop[idx]
        ax_a.barh(y, 45, height=0.34, color=COLOR_BG_INNER, edgecolor="none", zorder=1)
        ax_a.barh(y, r, height=0.34, color=c, edgecolor="none", zorder=2)

        ax_a.text(0.8, y + 0.25, m, fontsize=9.5, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, va="bottom")
        ax_a.text(0.8, y - 0.24, loop_notes[idx], fontsize=7.2, fontfamily=FONT_FAMILY, color=COLOR_TEXT_MUTED, va="top")
        ax_a.text(r + 1.0, y, f"{r:.2f}%", fontsize=10.0, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, va="center")

    ax_a.set_xlim(0, 48)
    ax_a.set_ylim(-0.8, 4.6)
    ax_a.set_xticks([0, 10, 20, 30, 40])
    ax_a.set_xticklabels(["0%", "10%", "20%", "30%", "40%"], fontsize=8.0, color=COLOR_TEXT_MUTED)
    ax_a.set_yticks([])

    # -------------------------------------------------------------------------
    # 3. Panel B: Average Generated Token Length (X: 0.355 to 0.655)
    # -------------------------------------------------------------------------
    card_b = patches.FancyBboxPatch(
        (0.355, 0.235), 0.300, 0.640,
        boxstyle="round,pad=0.012,rounding_size=0.016",
        facecolor=COLOR_BG_CARD, edgecolor=COLOR_BORDER, linewidth=1.2
    )
    ax_bg.add_patch(card_b)

    fig.text(0.375, 0.840, "Panel B: Average Generated Token Length",
             fontsize=12.0, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, zorder=5)
    fig.text(0.375, 0.816, "Average tokens per response (Chain-of-thought depth vs. direct output)",
             fontsize=8.2, fontfamily=FONT_FAMILY, color=COLOR_TEXT_MUTED, zorder=5)

    models_len = [
        "Ternary Bonsai 4B",
        "Google Gemma 4 E4B",
        "LiquidAI LFM 8B",
        "IBM Granite 4.2 3B",
        "Apple AFM-3 Core"
    ]
    avg_tokens = [3740, 1520, 785, 705, 590]
    tokens_peak = [
        "Peaks: 10,500 (GPQA) / 4,200 (MATH)",
        "Peaks: 3,200 (GPQA) / 2,800 (MATH)",
        "Peaks: 1,450 (MMLU) / 950 (MATH)",
        "Peaks: 2.9 (ARC) / 1,200 (MATH)",
        "Peaks: 120 (ARC) / 850 (MATH)"
    ]
    len_colors = ["#0284C7", "#7C3AED", "#059669", "#D97706", "#2563EB"]

    ax_b = fig.add_axes([0.378, 0.260, 0.255, 0.530], zorder=4)
    ax_b.set_facecolor(COLOR_BG_CARD)
    ax_b.grid(True, axis="x", linestyle=(0, (3, 3)), color=COLOR_GRID, linewidth=1.1, zorder=0)
    ax_b.set_axisbelow(True)

    for sp in ["top", "right", "left", "bottom"]:
        ax_b.spines[sp].set_visible(False)

    y_len = np.arange(len(models_len))[::-1]
    for idx, (m, t, c) in enumerate(zip(models_len, avg_tokens, len_colors)):
        y = y_len[idx]
        ax_b.barh(y, 4500, height=0.34, color=COLOR_BG_INNER, edgecolor="none", zorder=1)
        ax_b.barh(y, t, height=0.34, color=c, edgecolor="none", zorder=2)

        ax_b.text(80, y + 0.25, m, fontsize=9.5, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, va="bottom")
        ax_b.text(80, y - 0.24, tokens_peak[idx], fontsize=7.2, fontfamily=FONT_FAMILY, color=COLOR_TEXT_MUTED, va="top")
        ax_b.text(t + 80, y, f"{t:,} tok", fontsize=9.8, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, va="center")

    ax_b.set_xlim(0, 4800)
    ax_b.set_ylim(-0.8, 4.6)
    ax_b.set_xticks([0, 1000, 2000, 3000, 4000])
    ax_b.set_xticklabels(["0", "1k", "2k", "3k", "4k"], fontsize=8.0, color=COLOR_TEXT_MUTED)
    ax_b.set_yticks([])

    # -------------------------------------------------------------------------
    # 4. Panel C: Multi-Granular Lexical Repetition (X: 0.675 to 0.955)
    # -------------------------------------------------------------------------
    card_c = patches.FancyBboxPatch(
        (0.675, 0.235), 0.280, 0.640,
        boxstyle="round,pad=0.012,rounding_size=0.016",
        facecolor=COLOR_BG_CARD, edgecolor=COLOR_BORDER, linewidth=1.2
    )
    ax_bg.add_patch(card_c)

    fig.text(0.695, 0.840, "Panel C: Lexical Repetition Dynamics",
             fontsize=12.0, fontweight="bold", fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, zorder=5)
    fig.text(0.695, 0.816, "3-Gram Repetition % in scratchpads (N-gram reuse != circular loop)",
             fontsize=8.2, fontfamily=FONT_FAMILY, color=COLOR_TEXT_MUTED, zorder=5)

    ax_c = fig.add_axes([0.702, 0.275, 0.235, 0.505], zorder=4)
    ax_c.set_facecolor(COLOR_BG_CARD)
    ax_c.grid(True, axis="y", linestyle=(0, (3, 3)), color=COLOR_GRID, linewidth=1.1, zorder=0)
    ax_c.set_axisbelow(True)

    for sp in ["top", "right"]:
        ax_c.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax_c.spines[sp].set_color(COLOR_SPINE)

    x_c = np.arange(len(models_loop))
    rep_3gram = [32.5, 21.0, 13.2, 21.6, 11.0]  # Bonsai, Gemma, AFM-3, LFM, Granite
    w = 0.50

    bars_c = ax_c.bar(x_c, rep_3gram, width=w, color=loop_colors, edgecolor="none", zorder=3)
    for bar, val in zip(bars_c, rep_3gram):
        ax_c.annotate(f"{val:.1f}%",
                      xy=(bar.get_x() + bar.get_width() / 2, val),
                      xytext=(0, 4), textcoords="offset points",
                      ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=COLOR_TEXT_MAIN)

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(["Bonsai 4B\n(Ternary)", "Gemma 4\n(4-bit)", "AFM-3\n(System)", "LFM 8B\n(4-bit)", "Granite\n(4-bit)"],
                         fontsize=7.8, fontweight="600", color=COLOR_TEXT_MAIN)
    ax_c.set_ylabel("3-Gram Repetition (%)", fontsize=8.8, color=COLOR_TEXT_MUTED)
    ax_c.set_ylim(0, 40)

    # -------------------------------------------------------------------------
    # 5. Bottom Highlight Box: The 2-Bit Length Truncation Fallacy (Full Width)
    # -------------------------------------------------------------------------
    bottom_box = patches.FancyBboxPatch(
        (0.045, 0.050), 0.910, 0.160,
        boxstyle="round,pad=0.010,rounding_size=0.014",
        facecolor=COLOR_BG_CARD, edgecolor="#0284C7", linewidth=1.6
    )
    ax_bg.add_patch(bottom_box)

    fig.text(0.065, 0.178, "[EMPIRICAL AUDIT] THE 2-BIT TERNARY LENGTH TRUNCATION FINDING",
             fontsize=10.5, fontweight="bold", fontfamily=FONT_FAMILY, color="#0284C7", zorder=5)

    callout_body = (
        "Are edge foundation models hitting length limits because of degenerate tail repetition? We audited all 616 length-truncated\n"
        "tasks in Ternary Bonsai 4B across GPQA Diamond and Competition MATH. Only 5 tasks (0.81%) were genuine circular loops.\n"
        "The remaining 99.19% were productive, coherent multi-step mathematical derivations. Expanding the token budget unlocked +43 net passes,\n"
        "lifting Bonsai's overall Pass@1 from 55.80% to 57.17%. Lexical 3-gram reuse in Bonsai reflects deep variable tracking, NOT degenerative collapse."
    )
    fig.text(0.065, 0.150, callout_body,
             fontsize=8.5, fontfamily=FONT_FAMILY, color=COLOR_TEXT_MAIN, linespacing=1.35, va="top", zorder=5)

    plt.savefig(OUTPUT_REPETITION_PNG, facecolor=COLOR_BG_PAGE, edgecolor="none", dpi=300)
    plt.close()
    print(f"[OK] Generated Social Repetition Analysis: {OUTPUT_REPETITION_PNG}")


if __name__ == "__main__":
    generate_social_overall_leaderboard()
    generate_social_repetition_analysis()
