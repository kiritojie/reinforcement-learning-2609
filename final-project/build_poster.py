#!/usr/bin/env python3
"""Build the 1-page A1 Landscape English Academic Poster (docs/POSTER.pptx).

Matches the white-base + light-blue visual system and Team 7 roster.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
CHARTS = ROOT / "output" / "slides_en_charts"
OUT_POSTER = ROOT / "docs" / "POSTER.pptx"

FONT_MAIN = "Segoe UI"
FONT_MONO = "Consolas"

# White-base + Light-Blue & Analogous Cool Palette
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_ICE = RGBColor(0xF0, 0xF7, 0xFF)
C_PALE_SKY = RGBColor(0xE0, 0xF2, 0xFE)
C_MIST = RGBColor(0xF8, 0xFA, 0xFC)
C_SOFT_TEAL = RGBColor(0xEC, 0xFE, 0xFF)

C_SKY = RGBColor(0x38, 0xBD, 0xF8)
C_CERULEAN = RGBColor(0x02, 0x84, 0xC7)
C_ROYAL = RGBColor(0x25, 0x63, 0xEB)
C_TEAL = RGBColor(0x08, 0x91, 0xB2)
C_INDIGO = RGBColor(0x4F, 0x46, 0xE5)
C_NAVY = RGBColor(0x1E, 0x3A, 0x5F)
C_TEXT = RGBColor(0x0F, 0x17, 0x2A)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_BORDER_BLUE = RGBColor(0xBA, 0xE6, 0xFD)

POSTER_W = Inches(33.11)
POSTER_H = Inches(23.39)


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    line_color: RGBColor | None = None,
    line_pt: float = 1.5,
    rounded: bool = False,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if line_color is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    if rounded and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.03
    return shp


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    *,
    font_size: float = 18,
    bold: bool = False,
    color: RGBColor = C_TEXT,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    font_name: str = FONT_MAIN,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.10)
    tf.margin_right = Inches(0.10)
    tf.margin_top = Inches(0.05)
    tf.margin_bottom = Inches(0.05)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = 1.18
        r = p.add_run()
        r.text = text
        r.font.name = font_name
        r.font.size = Pt(font_size)
        r.font.bold = bold
        r.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    *,
    font_size: float = 17.5,
    lead_color: RGBColor = C_CERULEAN,
    body_color: RGBColor = C_TEXT,
    space_after: float = 10,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.10)
    tf.margin_right = Inches(0.10)
    tf.margin_top = Inches(0.05)
    tf.margin_bottom = Inches(0.05)
    for idx, (prefix, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        if prefix:
            r1 = p.add_run()
            r1.text = prefix
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = lead_color
        if body:
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = body_color
    return tb


def add_section_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    *,
    accent: RGBColor = C_CERULEAN,
    bg: RGBColor = C_WHITE,
):
    add_rect(slide, left, top, width, height, bg, line_color=C_BORDER_BLUE, line_pt=1.8, rounded=True)
    add_rect(slide, left, top, width, 0.72, accent)
    add_textbox(
        slide,
        left + 0.18,
        top + 0.04,
        width - 0.36,
        0.64,
        title,
        font_size=22,
        bold=True,
        color=C_WHITE,
        valign=MSO_ANCHOR.MIDDLE,
    )


def add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    if not img_path.is_file():
        raise FileNotFoundError(f"Missing image: {img_path}")
    with Image.open(img_path) as im:
        px_w, px_h = im.size
    ratio = px_w / px_h
    box_ratio = max_w / max_h
    if ratio >= box_ratio:
        w = max_w
        h = max_w / ratio
    else:
        h = max_h
        w = max_h * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def build_poster() -> Path:
    prs = Presentation()
    prs.slide_width = POSTER_W
    prs.slide_height = POSTER_H
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = C_WHITE

    # ------------------------------------------------------------------
    # HEADER BANNER (0.0 -> 3.25 in)
    # ------------------------------------------------------------------
    add_rect(slide, 0, 0, 33.11, 3.22, C_ICE)
    add_rect(slide, 0, 0, 33.11, 0.18, C_CERULEAN)
    add_rect(slide, 0, 3.22, 33.11, 0.04, C_SKY)

    add_rect(slide, 0.55, 0.40, 10.6, 0.56, C_PALE_SKY, line_color=C_CERULEAN, line_pt=1.5, rounded=True)
    add_textbox(
        slide,
        0.55,
        0.40,
        10.6,
        0.56,
        "MUST Reinforcement Learning · Semester 2609 · BSAI402EX1-6D3A1E · Team 7",
        font_size=18,
        bold=True,
        color=C_CERULEAN,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_textbox(
        slide,
        0.55,
        1.10,
        32.0,
        1.05,
        "Deep Q-Network for 100m Bipedal Running: Reward Shaping, Controlled Analysis & Failure Study",
        font_size=40,
        bold=True,
        color=C_NAVY,
    )
    add_textbox(
        slide,
        0.55,
        2.25,
        32.0,
        0.72,
        "LI Zhijie (#1240011385, Env)   ·   LUO Tao (#1240010368, DQN)   ·   YE Haoming (#1240011062, Reward)   ·   WANG Jiuzhou (#1240028606, Analysis)   ·   ZHA Shuxiang (#1240010243, Eval & Demo)",
        font_size=19,
        bold=True,
        color=C_ROYAL,
        valign=MSO_ANCHOR.MIDDLE,
    )

    col_w = 10.41
    c1_x = 0.45
    c2_x = 11.35
    c3_x = 22.25

    # ==================================================================
    # COLUMN 1: Problem & Methods
    # ==================================================================
    # Card 1: Problem & Classroom Scope (3.55 -> 7.65)
    add_section_card(slide, c1_x, 3.55, col_w, 4.10, "1. Problem Statement & Classroom DQN Scope", accent=C_NAVY, bg=C_MIST)
    add_bullets(
        slide,
        c1_x + 0.22,
        4.40,
        col_w - 0.44,
        2.35,
        [
            ("• Task & Rules: ", "Control a 12-rigid-body QWOP runner (30 Hz DLL, 16 Q/W/O/P key masks) across a 50m hurdle to a 100m sandpit jump within 120s."),
            ("• Pass Condition: ", "Strict jump_landed && !failed && !timeout (distance ≥ 100m alone is insufficient)."),
            ("• Course Scope: ", "Strictly classroom value-based DQN (Week 8 / Lab 3); upstream PPO excluded."),
        ],
        font_size=16.5,
        space_after=6,
    )
    add_rect(slide, c1_x + 0.28, 6.84, col_w - 0.56, 0.62, C_PALE_SKY, line_color=C_CERULEAN, line_pt=1.3, rounded=True)
    add_textbox(
        slide,
        c1_x + 0.40,
        6.84,
        col_w - 0.80,
        0.62,
        "Random Baseline (AR=8, 20 eps): Mean 0.55 m · 100% Early Falls · 0% Pass",
        font_size=17.0,
        bold=True,
        color=C_NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Card 2: Interface, DQN & Winning Reward (8.00 -> 14.90)
    add_section_card(slide, c1_x, 8.00, col_w, 6.90, "2. Interface, DQN Architecture & Winning Reward", accent=C_CERULEAN, bg=C_WHITE)

    # Mini flow row inside Card 2
    flow = [
        ("68-d State", "12×5 Body\n+ 8 Task", C_SKY),
        ("MLP Q-Net", "128 → 128\nReLU → 16 Q", C_CERULEAN),
        ("AR = 8", "Hold 0.27s\nReplay 100k", C_ROYAL),
        ("Target Sync", "500f Sync\nε→0.05 @500k", C_TEAL),
    ]
    fw = 2.15
    fgap = 0.36
    for idx, (ft, fb, fc) in enumerate(flow):
        fx = c1_x + 0.32 + idx * (fw + fgap)
        add_rect(slide, fx, 8.95, fw, 1.58, C_ICE, line_color=fc, line_pt=1.5, rounded=True)
        add_rect(slide, fx, 8.95, fw, 0.48, fc)
        add_textbox(slide, fx, 8.95, fw, 0.48, ft, font_size=16, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(slide, fx + 0.08, 9.52, fw - 0.16, 0.94, fb, font_size=15, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        if idx < 3:
            arr = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(fx + fw + 0.06), Inches(9.62), Inches(0.24), Inches(0.30))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_SKY
            arr.line.fill.background()

    # Winning Formula Box inside Card 2
    add_rect(slide, c1_x + 0.32, 10.78, col_w - 0.64, 1.72, C_PALE_SKY, line_color=C_ROYAL, line_pt=1.8, rounded=True)
    add_textbox(
        slide,
        c1_x + 0.48,
        10.86,
        col_w - 0.96,
        0.44,
        "WINNING REWARD · v3a_f10 (Raw-Frame Decoupled, 15 Unit Tests + 1,916 Steps Verified)",
        font_size=15,
        bold=True,
        color=C_ROYAL,
        align=PP_ALIGN.CENTER,
    )
    add_textbox(
        slide,
        c1_x + 0.48,
        11.34,
        col_w - 0.96,
        0.96,
        "r = 5 × (Δx / 400)  −  0.01 × Δτ  −  10 F  +  10 S",
        font_size=24,
        bold=True,
        color=C_NAVY,
        font_name=FONT_MONO,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_bullets(
        slide,
        c1_x + 0.24,
        12.70,
        col_w - 0.48,
        2.05,
        [
            ("• State Encoders: ", "classic68_v1 (all 176 training runs) & classic80_sincos_v1 (interface verified)."),
            ("• Checkpoint Policy: ", "Saves best_model.pt via success_then_distance; full resume_model.pt to 3M frames."),
            ("• Unsuccessful Variants: ", "Sparse baseline (0% pass), DDQN (57.3m < Vanilla 67.1m), 25k replay (69.4m)."),
        ],
        font_size=16.5,
        space_after=8,
    )

    # Card 3: V1-V16 Sweeps (15.25 -> 22.35)
    add_section_card(slide, c1_x, 15.25, col_w, 7.10, "3. V1–V16 Experimental Sweeps (176 Runs)", accent=C_ROYAL, bg=C_WHITE)
    add_picture_fit(slide, CHARTS / "en_hyperparam_sweeps.png", c1_x + 0.25, 16.12, col_w - 0.50, 4.95)
    add_rect(slide, c1_x + 0.30, 21.25, col_w - 0.60, 0.86, C_ICE, line_color=C_CERULEAN, line_pt=1.2, rounded=True)
    add_textbox(
        slide,
        c1_x + 0.45,
        21.25,
        col_w - 0.90,
        0.86,
        "Turning Point: Early ε decay (500k → 76.7m) + 100k Replay (77.5m vs 69.4m) unlocked V11–V16 clearance.",
        font_size=16.5,
        bold=True,
        color=C_NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # ==================================================================
    # COLUMN 2: Verified Results & Emergent Gait
    # ==================================================================
    # Card 4: Verified Performance KPIs (3.55 -> 7.65)
    add_section_card(slide, c2_x, 3.55, col_w, 4.10, "4. Verified Model Metrics (258 DLL Episodes)", accent=C_ROYAL, bg=C_WHITE)
    kpis = [
        ("7 / 7 (100%)", "Winning Greedy Pass Rate\nSHA-256 & DLL Verified", C_ROYAL),
        ("100.53 ± 0.34 m", "Mean Finish Distance\nMax: 101.10 m (Seed 6)", C_CERULEAN),
        ("70.30 s / 82.75 s", "Fastest / Mean Sim Time\nSeed 4 in 2,109 Frames", C_TEAL),
        ("183× vs Random", "100.53 m vs 0.55 m\n(Random AR=8 Baseline)", C_INDIGO),
    ]
    kw, kh = 4.78, 1.44
    for idx, (kv, ks, kc) in enumerate(kpis):
        col = idx % 2
        row = idx // 2
        kx = c2_x + 0.28 + col * (kw + 0.28)
        ky = 4.46 + row * (kh + 0.20)
        add_rect(slide, kx, ky, kw, kh, C_ICE, line_color=kc, line_pt=1.5, rounded=True)
        add_textbox(slide, kx + 0.12, ky + 0.10, kw - 0.24, 0.62, kv, font_size=28, bold=True, color=kc, align=PP_ALIGN.CENTER)
        add_textbox(slide, kx + 0.12, ky + 0.74, kw - 0.24, 0.62, ks, font_size=14.5, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Card 5: 10m Speed Profile & Native Browser Replay (8.00 -> 14.90)
    add_section_card(slide, c2_x, 8.00, col_w, 6.90, "5. 10m Speed Profile & Native Replay Demo", accent=C_TEAL, bg=C_WHITE)
    add_picture_fit(slide, CHARTS / "en_speed_splits_all7.png", c2_x + 0.25, 8.85, col_w - 0.50, 4.78)
    add_rect(slide, c2_x + 0.28, 13.78, col_w - 0.56, 0.90, C_PALE_SKY, line_color=C_TEAL, line_pt=1.3, rounded=True)
    add_textbox(
        slide,
        c2_x + 0.42,
        13.78,
        col_w - 0.84,
        0.90,
        "Demo Highlights: Seed 4 finishes in 70.30s (peaking at 1.765 m/s in 80–90m); Seed 6 reaches 101.10m (1.435 m/s avg). All 7 RUNR v1 .bin replays verified on local DLL & playable at run.lyihub.com.",
        font_size=15.5,
        bold=True,
        color=C_NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Card 6: Benchmarks & Emergent Stride Combos (15.25 -> 22.35)
    add_section_card(slide, c2_x, 15.25, col_w, 7.10, "6. Policy Benchmarks & Emergent Stride Combos", accent=C_CERULEAN, bg=C_WHITE)
    add_picture_fit(slide, CHARTS / "en_policy_comparison.png", c2_x + 0.20, 16.12, 4.75, 4.88)
    add_picture_fit(slide, CHARTS / "en_action_heatmap.png", c2_x + 5.05, 16.12, 5.16, 4.88)
    add_rect(slide, c2_x + 0.28, 21.25, col_w - 0.56, 0.86, C_ICE, line_color=C_CERULEAN, line_pt=1.2, rounded=True)
    add_textbox(
        slide,
        c2_x + 0.42,
        21.25,
        col_w - 0.84,
        0.86,
        "Gait Insight: Winning policies converge on diagonal/3-key combos (14:WOP, 11:QWP, 6:WO, 9:QP, 2:W), forming stable cyclic strides.",
        font_size=16,
        bold=True,
        color=C_NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # ==================================================================
    # COLUMN 3: Failure Study, Forgetting & Conclusions
    # ==================================================================
    # Card 7: Failure Taxonomy (3.55 -> 9.65)
    add_section_card(slide, c3_x, 3.55, col_w, 6.10, "7. Failure Taxonomy (11,720 Archived Evals)", accent=C_INDIGO, bg=C_WHITE)
    add_picture_fit(slide, CHARTS / "en_failure_distribution.png", c3_x + 0.22, 4.40, col_w - 0.44, 4.18)
    add_rect(slide, c3_x + 0.28, 8.68, col_w - 0.56, 0.78, C_ICE, line_color=C_INDIGO, line_pt=1.2, rounded=True)
    add_textbox(
        slide,
        c3_x + 0.42,
        8.68,
        col_w - 0.84,
        0.78,
        "49.9% fall at 5–25m stride transition; v3a_f10 cuts 120s timeout 15.1% → 6.1%. Notable high-stage failures: 54.1m hurdle trip & 99.8m near-finish fall.",
        font_size=15.5,
        bold=True,
        color=C_NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Card 8: Catastrophic Forgetting & Noise Fragility (10.00 -> 16.55)
    add_section_card(slide, c3_x, 10.00, col_w, 6.55, "8. Catastrophic Forgetting & Noise Fragility", accent=C_ROYAL, bg=C_WHITE)
    add_picture_fit(slide, CHARTS / "en_degradation_timeline.png", c3_x + 0.18, 10.86, 5.28, 4.42)
    add_picture_fit(slide, CHARTS / "en_robustness_curve.png", c3_x + 5.52, 10.86, 4.70, 4.42)
    add_rect(slide, c3_x + 0.28, 15.48, col_w - 0.56, 0.86, C_PALE_SKY, line_color=C_ROYAL, line_pt=1.2, rounded=True)
    add_textbox(
        slide,
        c3_x + 0.42,
        15.48,
        col_w - 0.84,
        0.86,
        "7/7 seeds failed at budget end (avg 36.1m; Seed 7 dropped 100.2m → 13.5m in 10k frames). ε=0.01 action noise cuts pass rate 100% → 8.6% (210 eps).",
        font_size=15.5,
        bold=True,
        color=C_NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Card 9: Conclusions, Honest Boundaries & Future Work (16.90 -> 22.35)
    add_section_card(slide, c3_x, 16.90, col_w, 5.45, "9. Conclusions, Honest Boundaries & Future Work", accent=C_TEAL, bg=C_SOFT_TEAL)
    add_bullets(
        slide,
        c3_x + 0.22,
        17.82,
        col_w - 0.44,
        4.35,
        [
            ("• Core Takeaways: ", "v3a_f10 shaping + early 500k ε decay + 100k replay + AR=8 cleared all 7 seeds; best-checkpoint selection is mandatory to prevent forgetting."),
            ("• Honest Scope: ", "No 80-d matched training runs (interface verified only), no PPO benchmark, and deterministic reset leads to narrow noise tolerance."),
            ("• Future Work: ", "Run 68-d vs 80-d under identical V14 settings, inject training perturbations for wider gait stability, and combine LR decay with --stop-on-success."),
        ],
        font_size=16.5,
        lead_color=C_TEAL,
        space_after=12,
    )

    # ------------------------------------------------------------------
    # FOOTER STRIP (22.55 -> 23.22 in)
    # ------------------------------------------------------------------
    add_rect(slide, 0.45, 22.55, 32.21, 0.62, C_ICE, line_color=C_BORDER_BLUE, line_pt=1.2, rounded=True)
    add_textbox(
        slide,
        0.70,
        22.55,
        21.0,
        0.62,
        "GitHub: github.com/kiritojie/reinforcement-learning-2609   |   All 7 Checkpoints & Replays SHA-256 + DLL Verified",
        font_size=16.5,
        bold=True,
        color=C_NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        slide,
        22.0,
        22.55,
        10.4,
        0.62,
        "MUST BSAI402EX1-6D3A1E · Team 7 · 2026-12-08",
        font_size=16.5,
        bold=True,
        color=C_CERULEAN,
        align=PP_ALIGN.RIGHT,
        valign=MSO_ANCHOR.MIDDLE,
    )

    OUT_POSTER.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_POSTER))
    return OUT_POSTER


if __name__ == "__main__":
    out = build_poster()
    print(f"Generated poster: {out}")
