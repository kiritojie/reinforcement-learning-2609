#!/usr/bin/env python3
"""Build the 100% English, high-visualization, white + light-blue 14-slide presentation.

Features:
  - Embedded lossless 1.5x Seed 4 replay MP4 (48 s, muted) on Slide 9
  - Native PowerPoint entrance animations modeled on the reference PPT:
      * Preset 42 (Float Up, 250ms): Slides 1, 14
      * Preset 10 (Crisp Fade, 220ms): Slides 3, 4, 5, 6
      * Preset 53 (Zoom In, 250ms): Slides 2, 7, 8, 9, 10, 11, 12, 13
  - Auto-starts on slide entry with rapid 45ms staggered beats (no click-blocking)
"""

from __future__ import annotations

from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
CHARTS = ROOT / "output" / "slides_en_charts"
VIDEO_1_5X = ROOT / "output" / "evaluation" / "seed4_demo_1.5x.mp4"
POSTER_PNG = CHARTS / "en_demo_poster.png"
OUT_PPTX = ROOT / "docs" / "PRESENTATION.pptx"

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

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
TOTAL_SLIDES = 14

P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"


def _p(tag: str, **attrib) -> etree._Element:
    el = etree.Element(f"{{{P_NS}}}{tag}")
    for k, v in attrib.items():
        el.set(k, str(v))
    return el


def _sub(parent: etree._Element, tag: str, **attrib) -> etree._Element:
    el = etree.SubElement(parent, f"{{{P_NS}}}{tag}")
    for k, v in attrib.items():
        el.set(k, str(v))
    return el


def apply_slide_animations(
    slide,
    beats: list[list],
    *,
    preset: str = "zoom",
    stagger_ms: int = 45,
) -> None:
    """Attach reference-PPT OOXML entrance animations auto-starting on slide entry.

    Preserves any existing <p:video> nodes (e.g., Slide 9 embedded MP4) and keeps
    cTn IDs strictly unique within the slide.
    """
    clean_beats = [[shp for shp in beat if getattr(shp, "shape_id", None) is not None] for beat in beats]
    clean_beats = [b for b in clean_beats if b]
    if not clean_beats:
        return

    sld_el = slide._element
    timing = sld_el.find(f"{{{P_NS}}}timing")
    existing_ids = [int(el.get("id")) for el in sld_el.findall(f".//{{{P_NS}}}cTn") if el.get("id", "").isdigit()]
    next_id = (max(existing_ids) + 1) if existing_ids else 1

    if timing is None:
        timing = _p("timing")
        sld_el.append(timing)
        tn_lst = _sub(timing, "tnLst")
        root_par = _sub(tn_lst, "par")
        _sub(root_par, "cTn", id=next_id, dur="indefinite", restart="never", nodeType="tmRoot")
        next_id += 1
        root_children = _sub(root_par.find(f"{{{P_NS}}}cTn"), "childTnLst")
    else:
        tm_root = timing.find(f".//{{{P_NS}}}cTn[@nodeType='tmRoot']")
        if tm_root is None:
            raise RuntimeError("Existing <p:timing> missing tmRoot.")
        root_children = tm_root.find(f"{{{P_NS}}}childTnLst")
        if root_children is None:
            root_children = _sub(tm_root, "childTnLst")

    # Build mainSeq matching reference PPT structure
    main_seq = _p("seq", concurrent="1", nextAc="seek")
    seq_id = next_id
    next_id += 1
    seq_ctn = _sub(main_seq, "cTn", id=seq_id, dur="indefinite", nodeType="mainSeq")
    seq_children = _sub(seq_ctn, "childTnLst")

    # Single auto-start wrapper triggered when mainSeq begins (no click needed)
    auto_par = _sub(seq_children, "par")
    auto_ctn = _sub(auto_par, "cTn", id=next_id, fill="hold")
    next_id += 1
    st = _sub(auto_ctn, "stCondLst")
    _sub(st, "cond", delay="indefinite")
    c_begin = _sub(st, "cond", evt="onBegin", delay="0")
    _sub(c_begin, "tn", val=seq_id)
    auto_children = _sub(auto_ctn, "childTnLst")

    preset_meta = {
        "float": ("42", "0", 250),
        "zoom": ("53", "16", 250),
        "fade": ("10", "0", 220),
    }
    pid, psub, eff_dur = preset_meta[preset]
    animated_spids: list[int] = []

    for b_idx, beat_shapes in enumerate(clean_beats):
        beat_par = _sub(auto_children, "par")
        beat_ctn = _sub(beat_par, "cTn", id=next_id, fill="hold")
        next_id += 1
        bst = _sub(beat_ctn, "stCondLst")
        _sub(bst, "cond", delay=0 if b_idx == 0 else b_idx * 140)
        beat_children = _sub(beat_ctn, "childTnLst")

        for s_idx, shp in enumerate(beat_shapes):
            spid = int(shp.shape_id)
            animated_spids.append(spid)
            node_type = "afterEffect" if (b_idx > 0 and s_idx == 0) else "withEffect"
            eff_delay = stagger_ms if node_type == "afterEffect" else 0

            eff_par = _sub(beat_children, "par")
            eff_ctn = _sub(
                eff_par,
                "cTn",
                id=next_id,
                presetID=pid,
                presetClass="entr",
                presetSubtype=psub,
                fill="hold",
                nodeType=node_type,
            )
            next_id += 1
            est = _sub(eff_ctn, "stCondLst")
            _sub(est, "cond", delay=eff_delay)
            ech = _sub(eff_ctn, "childTnLst")

            # Make shape visible at start of effect
            s_node = _sub(ech, "set")
            s_bhvr = _sub(s_node, "cBhvr")
            s_ctn = _sub(s_bhvr, "cTn", id=next_id, dur="1", fill="hold")
            next_id += 1
            _sub(_sub(s_ctn, "stCondLst"), "cond", delay="0")
            _sub(_sub(s_bhvr, "tgtEl"), "spTgt", spid=spid)
            _sub(_sub(s_bhvr, "attrNameLst"), "attrName").text = "style.visibility"
            _sub(_sub(s_node, "to"), "strVal", val="visible")

            if preset == "float":
                ae = _sub(ech, "animEffect", transition="in", filter="fade")
                ab = _sub(ae, "cBhvr")
                _sub(ab, "cTn", id=next_id, dur=eff_dur)
                next_id += 1
                _sub(_sub(ab, "tgtEl"), "spTgt", spid=spid)
                for attr, start_val, end_val in (
                    ("ppt_x", "#ppt_x", "#ppt_x"),
                    ("ppt_y", "#ppt_y+.06", "#ppt_y"),
                ):
                    an = _sub(ech, "anim", calcmode="lin", valueType="num")
                    anb = _sub(an, "cBhvr")
                    _sub(anb, "cTn", id=next_id, dur=eff_dur, fill="hold")
                    next_id += 1
                    _sub(_sub(anb, "tgtEl"), "spTgt", spid=spid)
                    _sub(_sub(anb, "attrNameLst"), "attrName").text = attr
                    tav_lst = _sub(an, "tavLst")
                    _sub(_sub(_sub(tav_lst, "tav", tm="0"), "val"), "strVal", val=start_val)
                    _sub(_sub(_sub(tav_lst, "tav", tm="100000"), "val"), "strVal", val=end_val)
            elif preset == "zoom":
                for attr in ("ppt_w", "ppt_h"):
                    an = _sub(ech, "anim", calcmode="lin", valueType="num")
                    anb = _sub(an, "cBhvr")
                    _sub(anb, "cTn", id=next_id, dur=eff_dur, fill="hold")
                    next_id += 1
                    _sub(_sub(anb, "tgtEl"), "spTgt", spid=spid)
                    _sub(_sub(anb, "attrNameLst"), "attrName").text = attr
                    tav_lst = _sub(an, "tavLst")
                    _sub(_sub(_sub(tav_lst, "tav", tm="0"), "val"), "fltVal", val="0")
                    _sub(_sub(_sub(tav_lst, "tav", tm="100000"), "val"), "strVal", val=f"#{attr}")
                ae = _sub(ech, "animEffect", transition="in", filter="fade")
                ab = _sub(ae, "cBhvr")
                _sub(ab, "cTn", id=next_id, dur=eff_dur)
                next_id += 1
                _sub(_sub(ab, "tgtEl"), "spTgt", spid=spid)
            else:  # fade
                ae = _sub(ech, "animEffect", transition="in", filter="fade")
                ab = _sub(ae, "cBhvr")
                _sub(ab, "cTn", id=next_id, dur=eff_dur)
                next_id += 1
                _sub(_sub(ab, "tgtEl"), "spTgt", spid=spid)

    prev_c = _sub(_sub(main_seq, "prevCondLst"), "cond", evt="onPrev", delay="0")
    _sub(_sub(prev_c, "tgtEl"), "sldTgt")
    next_c = _sub(_sub(main_seq, "nextCondLst"), "cond", evt="onNext", delay="0")
    _sub(_sub(next_c, "tgtEl"), "sldTgt")

    # Place mainSeq first inside tmRoot/childTnLst (preserving any <p:video> sibling)
    root_children.insert(0, main_seq)

    bld_lst = timing.find(f"{{{P_NS}}}bldLst")
    if bld_lst is None:
        bld_lst = _sub(timing, "bldLst")
    seen_spids = set()
    for spid in animated_spids:
        if spid not in seen_spids:
            _sub(bld_lst, "bldP", spid=spid, grpId="0", animBg="1")
            seen_spids.add(spid)


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    line_color: RGBColor | None = None,
    line_pt: float = 1.0,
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
        shp.adjustments[0] = 0.05
    return shp


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    *,
    font_size: float = 12.5,
    bold: bool = False,
    color: RGBColor = C_TEXT,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    font_name: str = FONT_MAIN,
    margin_lr: float = 0.06,
    margin_tb: float = 0.03,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = 1.15
        run = p.add_run()
        run.text = text
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    *,
    font_size: float = 12,
    lead_color: RGBColor = C_CERULEAN,
    body_color: RGBColor = C_TEXT,
    space_after: float = 7,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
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
            r2.font.bold = False
            r2.font.color.rgb = body_color
    return tb


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    *,
    accent_color: RGBColor = C_CERULEAN,
    bg_color: RGBColor = C_ICE,
    border_color: RGBColor = C_BORDER_BLUE,
    title_size: float = 13.5,
):
    add_rect(slide, left, top, width, height, bg_color, line_color=border_color, line_pt=1.0, rounded=True)
    add_rect(slide, left, top, width, 0.06, accent_color)
    add_textbox(
        slide,
        left + 0.14,
        top + 0.11,
        width - 0.28,
        0.34,
        title,
        font_size=title_size,
        bold=True,
        color=C_NAVY,
    )


def add_picture_fit(
    slide,
    img_path: Path,
    left: float,
    top: float,
    max_w: float,
    max_h: float,
):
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
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_header_footer(slide, page_num: int, section_tag: str, title: str, subtitle: str = "") -> None:
    set_bg(slide, C_WHITE)
    add_rect(slide, 0, 0, 13.333, 0.08, C_SKY)
    add_rect(slide, 0.45, 0.22, 2.35, 0.30, C_PALE_SKY, line_color=C_SKY, line_pt=0.9, rounded=True)
    add_textbox(
        slide,
        0.45,
        0.22,
        2.35,
        0.30,
        section_tag,
        font_size=10,
        bold=True,
        color=C_CERULEAN,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
        margin_lr=0.02,
        margin_tb=0.0,
    )
    add_textbox(slide, 2.94, 0.15, 9.95, 0.46, title, font_size=23, bold=True, color=C_NAVY)
    if subtitle:
        add_textbox(slide, 0.45, 0.63, 12.43, 0.28, subtitle, font_size=11.5, color=C_MUTED)
    add_rect(slide, 0.45, 0.95, 12.43, 0.015, C_BORDER_BLUE)

    # Footer
    add_rect(slide, 0.45, 7.12, 12.43, 0.012, C_BORDER_BLUE)
    add_textbox(
        slide,
        0.45,
        7.16,
        9.8,
        0.25,
        "MUST Reinforcement Learning Final Project (BSAI402EX1-6D3A1E | Semester 2609) | Classic 100m + Classroom DQN",
        font_size=9.5,
        color=C_MUTED,
    )
    add_textbox(
        slide,
        11.6,
        7.16,
        1.28,
        0.25,
        f"{page_num} / {TOTAL_SLIDES}",
        font_size=10,
        bold=True,
        color=C_CERULEAN,
        align=PP_ALIGN.RIGHT,
    )


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


def mark(slide) -> int:
    return len(slide.shapes)


def slice_shapes(slide, start_idx: int) -> list:
    return list(slide.shapes)[start_idx:]


def build_deck() -> Path:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # SLIDE 1: Section 0 - Title Slide (Float Up - Preset 42)
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_WHITE)
    add_rect(s1, 0, 0, 0.22, 7.5, C_SKY)
    add_rect(s1, 0.22, 0, 13.113, 0.09, C_CERULEAN)
    add_rect(s1, 0.22, 0.09, 13.113, 2.95, C_ICE)
    add_rect(s1, 0.22, 3.04, 13.113, 0.02, C_BORDER_BLUE)

    beats1 = []
    b = mark(s1)
    add_rect(s1, 0.72, 0.46, 5.4, 0.34, C_PALE_SKY, line_color=C_SKY, line_pt=1.0, rounded=True)
    add_textbox(
        s1,
        0.72,
        0.46,
        5.4,
        0.34,
        "MUST Reinforcement Learning · Semester 2609 · BSAI402EX1-6D3A1E",
        font_size=10.5,
        bold=True,
        color=C_CERULEAN,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(s1, 0.72, 0.96, 11.9, 0.72, "Deep Q-Network for 100m Bipedal Running", font_size=34, bold=True, color=C_NAVY)
    add_textbox(
        s1,
        0.72,
        1.72,
        11.9,
        0.40,
        "Physics Interface, Reward Shaping, 176 Controlled Runs, Failure Analysis & Native Replay Demo",
        font_size=15,
        color=C_MUTED,
    )
    beats1.append(slice_shapes(s1, b))

    b = mark(s1)
    add_rect(s1, 0.72, 2.28, 11.9, 0.52, C_WHITE, line_color=C_CERULEAN, line_pt=1.3, rounded=True)
    add_textbox(
        s1,
        0.92,
        2.28,
        11.5,
        0.52,
        "Team 7     |     Date: 2026-12-08     |     Duration: ~20 Minutes",
        font_size=13.5,
        bold=True,
        color=C_CERULEAN,
        valign=MSO_ANCHOR.MIDDLE,
    )
    beats1.append(slice_shapes(s1, b))

    members = [
        ("Role 1 · Environment", "LI Zhijie\n#1240011385", "Physics DLL & 68/80-d\nState Encoders", C_SKY),
        ("Role 2 · DQN Training", "LUO Tao\n#1240010368", "Q-Net, Replay, Target\n& Checkpoint Resume", C_CERULEAN),
        ("Role 3 · Reward Design", "YE Haoming\n#1240011062", "Baseline & v3a_f10\nShaping & Verification", C_TEAL),
        ("Role 4 · Experiments", "WANG Jiuzhou\n#1240028606", "176-Run Protocol\n& Integrated Report", C_ROYAL),
        ("Role 5 · Eval & Demo", "ZHA Shuxiang\n#1240010243", "Metrics, Failure Study\nReplays, Demo & PPT", C_INDIGO),
    ]
    cw = 2.26
    gap = 0.15
    b = mark(s1)
    for idx, (rtitle, mname, mdesc, acc) in enumerate(members):
        cx = 0.72 + idx * (cw + gap)
        add_rect(s1, cx, 3.38, cw, 2.95, C_MIST, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
        add_rect(s1, cx, 3.38, cw, 0.08, acc)
        add_textbox(s1, cx + 0.10, 3.55, cw - 0.20, 0.30, rtitle, font_size=11.5, bold=True, color=acc, align=PP_ALIGN.CENTER)
        add_rect(s1, cx + 0.12, 3.94, cw - 0.24, 0.74, C_WHITE, line_color=acc, line_pt=1.0, rounded=True)
        add_textbox(
            s1,
            cx + 0.12,
            3.94,
            cw - 0.24,
            0.74,
            mname,
            font_size=12,
            bold=True,
            color=C_NAVY,
            align=PP_ALIGN.CENTER,
            valign=MSO_ANCHOR.MIDDLE,
        )
        add_textbox(s1, cx + 0.12, 4.86, cw - 0.24, 1.30, mdesc, font_size=11.5, color=C_MUTED, align=PP_ALIGN.CENTER)
    beats1.append(slice_shapes(s1, b))

    add_textbox(
        s1,
        0.72,
        6.58,
        11.2,
        0.34,
        "Repository: github.com/kiritojie/reinforcement-learning-2609   ·   Classroom Value-Based DQN",
        font_size=10.5,
        color=C_MUTED,
    )
    add_textbox(s1, 11.8, 7.12, 1.0, 0.28, f"1 / {TOTAL_SLIDES}", font_size=10, bold=True, color=C_CERULEAN, align=PP_ALIGN.RIGHT)
    apply_slide_animations(s1, beats1, preset="float", stagger_ms=50)
    set_notes(
        s1,
        "[1.0 min | Role 1 (LI Zhijie) / Role 5 (ZHA Shuxiang)]\n"
        "Hello everyone, we are Team 7. Today we present our MUST RL Final Project: Deep Q-Network for 100m Bipedal Running.\n"
        "Team 7 Roster: Role 1 LI Zhijie (#1240011385), Role 2 LUO Tao (#1240010368), Role 3 YE Haoming (#1240011062), "
        "Role 4 WANG Jiuzhou (#1240028606), and Role 5 ZHA Shuxiang (#1240010243).",
    )

    # ------------------------------------------------------------------
    # SLIDE 2: Section 1 - Problem Statement (1/2) (Zoom - Preset 53)
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    add_header_footer(
        s2,
        2,
        "1 · PROBLEM STATEMENT (1/2)",
        "Classic 100m Physics Task & Core Control Challenges",
        "Control a 12-body underactuated runner from start to hurdle to long-jump landing within 120 seconds",
    )
    beats2 = []
    b = mark(s2)
    add_rect(s2, 0.45, 1.12, 12.43, 2.22, C_ICE, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
    add_textbox(s2, 0.65, 1.20, 7.0, 0.30, "Classic 100m Track & Physics Rules (30 Hz DLL)", font_size=13, bold=True, color=C_NAVY)
    add_rect(s2, 9.25, 1.20, 3.45, 0.34, C_PALE_SKY, line_color=C_CERULEAN, line_pt=0.9, rounded=True)
    add_textbox(s2, 9.25, 1.20, 3.45, 0.34, "Random AR=8 Baseline: 0.55m (100% Fall)", font_size=10.5, bold=True, color=C_CERULEAN, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s2, 0.85, 2.15, 11.6, 0.14, C_SKY, rounded=True)
    milestones = [
        (0.85, "0m · Start", "Deterministic Reset\n12 Rigid Bodies\n68-d / 80-d State", C_CERULEAN),
        (4.35, "0–50m · Sprint", "16 Q/W/O/P Masks\n4-bit Torso/Leg Torque\nHigh Fall Risk", C_ROYAL),
        (7.25, "50m · Hurdle", "Obstacle Clearance\nLeg-Lift Timing\nKey Bottleneck Zone", C_INDIGO),
        (10.35, "100m · Sandpit Jump", "Pass: jump_landed\n&& !failed && !timeout\n(Max 120s / 3,600f)", C_TEAL),
    ]
    for mx, mt, mb, mcol in milestones:
        dot = s2.shapes.add_shape(MSO_SHAPE.OVAL, Inches(mx), Inches(2.08), Inches(0.28), Inches(0.28))
        dot.fill.solid()
        dot.fill.fore_color.rgb = mcol
        dot.line.color.rgb = C_WHITE
        dot.line.width = Pt(1.5)
        add_textbox(s2, mx - 0.15, 1.66, 2.4, 0.32, mt, font_size=11.5, bold=True, color=mcol)
        add_textbox(s2, mx - 0.15, 2.42, 2.4, 0.82, mb, font_size=10.5, color=C_TEXT)
    beats2.append(slice_shapes(s2, b))

    chals = [
        ("1. Underactuated Nonlinear Balance", "12 coupled body segments controlled by only 4 binary keys; slight tilt causes irreversible falls within 1–3 s.", C_ROYAL, C_WHITE),
        ("2. Sparse Terminal Feedback", "Game score only rewards whole meters; naive agents either fall early or stall conservatively until 120s timeout.", C_CERULEAN, C_MIST),
        ("3. Multi-Stage Trajectory (2,000+ Frames)", "Must chain acceleration, steady rhythmic stride, 50m hurdle clearance, and sandpit jump without a single stumble.", C_TEAL, C_MIST),
        ("4. Deterministic Overfitting & Forgetting", "Fixed initial physics state invites narrow-path overfitting; continued training rapidly erases rare winning gaits.", C_INDIGO, C_WHITE),
    ]
    cw, ch = 6.10, 1.66
    for idx, (ct, cb, acc, bg) in enumerate(chals):
        col = idx % 2
        row = idx // 2
        cx = 0.45 + col * (cw + 0.23)
        cy = 3.54 + row * (ch + 0.18)
        b = mark(s2)
        add_card(s2, cx, cy, cw, ch, ct, accent_color=acc, bg_color=bg, border_color=C_BORDER_BLUE, title_size=13)
        add_textbox(s2, cx + 0.14, cy + 0.54, cw - 0.28, 1.0, cb, font_size=12, color=C_TEXT)
        beats2.append(slice_shapes(s2, b))

    apply_slide_animations(s2, beats2, preset="zoom", stagger_ms=40)
    set_notes(
        s2,
        "[1.5 min | Role 1 / Role 5]\n"
        "Slide 2 illustrates the 100m QWOP task visually: 12 rigid bodies, 16 Q/W/O/P key masks, a 50m hurdle, and a mandatory sandpit jump-landing at 100m within 120 seconds.\n"
        "Random actions with AR=8 average only 0.55m with 100% falls, highlighting four core challenges: balance coupling, sparse score signal, multi-stage transitions, and deterministic forgetting.",
    )

    # ------------------------------------------------------------------
    # SLIDE 3: Section 1 - Problem Statement (2/2) (Fade - Preset 10)
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    add_header_footer(
        s3,
        3,
        "1 · PROBLEM STATEMENT (2/2)",
        "Project Goals, Classroom Scope & 5-Role Pipeline",
        "Strict adherence to classroom value-based RL (Week 8 / Lab 3 DQN) with contract-driven team integration",
    )
    beats3 = []
    b = mark(s3)
    goals = [
        ("01", "Clean Physics Interface", "Direct ctypes DLL wrapper with deep-copied frames & switchable 68/80-d encoders.", C_SKY),
        ("02", "Controlled Classroom DQN", "Fixed frame budgets & seeds across 6 reward modes and DQN hyperparameters.", C_CERULEAN),
        ("03", "Verified Eval & Demo", "SHA-256 + DLL replay checks, 11,720-eval failure study, and browser replay.", C_TEAL),
    ]
    gw = 4.00
    for idx, (gnum, gtitle, gbody, gcol) in enumerate(goals):
        gx = 0.45 + idx * (gw + 0.215)
        add_rect(s3, gx, 1.14, gw, 2.02, C_ICE, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
        badge = s3.shapes.add_shape(MSO_SHAPE.OVAL, Inches(gx + 0.18), Inches(1.32), Inches(0.54), Inches(0.54))
        badge.fill.solid()
        badge.fill.fore_color.rgb = gcol
        badge.line.fill.background()
        add_textbox(s3, gx + 0.18, 1.32, 0.54, 0.54, gnum, font_size=14, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin_lr=0, margin_tb=0)
        add_textbox(s3, gx + 0.84, 1.36, gw - 1.0, 0.42, gtitle, font_size=14.5, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s3, gx + 0.20, 2.00, gw - 0.40, 1.02, gbody, font_size=12, color=C_TEXT)
    beats3.append(slice_shapes(s3, b))

    b = mark(s3)
    add_rect(s3, 0.45, 3.36, 12.43, 0.58, C_PALE_SKY, line_color=C_CERULEAN, line_pt=1.1, rounded=True)
    add_textbox(
        s3,
        0.65,
        3.36,
        12.03,
        0.58,
        "Course Scope Guardrail: Strictly classroom DQN (no upstream PPO training/wrapper); all data gaps disclosed honestly.",
        font_size=12.5,
        bold=True,
        color=C_NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    beats3.append(slice_shapes(s3, b))

    add_textbox(s3, 0.45, 4.16, 12.4, 0.34, "5-Member Contract-Driven Engineering Pipeline", font_size=14, bold=True, color=C_NAVY)
    roles_p = [
        ("Role 1 · LI Zhijie", "Env & Encoders", "RunningEnv\n68-d / 80-d\nDATA_CONTRACT", C_SKY),
        ("Role 2 · LUO Tao", "DQN Trainer", "Q-Net & Replay\nTarget & ε-Decay\nResume & Best", C_CERULEAN),
        ("Role 3 · YE Haoming", "Reward Shaping", "6 Modes\nRaw-Frame Sig.\nv3a_f10 Winner", C_TEAL),
        ("Role 4 · WANG Jiuzhou", "Experiments", "176-Run Index\nControlled Plots\nReport Lead", C_ROYAL),
        ("Role 5 · ZHA Shuxiang", "Eval & Demo", "DLL Eval (258)\nFailure Study\nReplays & PPT", C_INDIGO),
    ]
    rw = 2.26
    rgap = 0.28
    b = mark(s3)
    for idx, (rtag, rhead, rsub, rcol) in enumerate(roles_p):
        rx = 0.45 + idx * (rw + rgap)
        add_rect(s3, rx, 4.62, rw, 2.25, C_WHITE, line_color=rcol, line_pt=1.4, rounded=True)
        add_rect(s3, rx, 4.62, rw, 0.44, rcol)
        add_textbox(s3, rx, 4.62, rw, 0.44, rtag, font_size=12, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s3, rx + 0.08, 5.14, rw - 0.16, 0.36, rhead, font_size=12.5, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)
        add_textbox(s3, rx + 0.10, 5.56, rw - 0.20, 1.18, rsub, font_size=11.5, color=C_MUTED, align=PP_ALIGN.CENTER)
        if idx < 4:
            arr = s3.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(rx + rw + 0.05), Inches(5.60), Inches(0.18), Inches(0.24))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_SKY
            arr.line.fill.background()
    beats3.append(slice_shapes(s3, b))

    apply_slide_animations(s3, beats3, preset="fade", stagger_ms=45)
    set_notes(
        s3,
        "[1.5 min | Role 1 / Role 5]\n"
        "Slide 3 presents our three project objectives, our strict classroom DQN scope (excluding upstream PPO), and the 5-member modular pipeline.",
    )

    # ------------------------------------------------------------------
    # SLIDE 4: Section 2 - Methods (1/5) (Fade - Preset 10)
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    add_header_footer(
        s4,
        4,
        "2 · METHODS EXPLORED (1/5)",
        "Data Preparation & 68/80-Dim State Representation (Role 1)",
        "Single RunningEnv reset/step interface serving two interchangeable float32 state encodings",
    )
    beats4 = []
    b = mark(s4)
    add_card(s4, 0.45, 1.14, 7.65, 3.60, "Visual Comparison: classic68_v1 vs classic80_sincos_v1", accent_color=C_CERULEAN, bg_color=C_WHITE)
    add_textbox(s4, 0.65, 1.68, 2.2, 0.32, "classic68_v1 (68-d)", font_size=12, bold=True, color=C_NAVY)
    add_rect(s4, 0.65, 2.04, 4.95, 0.56, C_PALE_SKY, line_color=C_CERULEAN, line_pt=1.0)
    add_textbox(s4, 0.65, 2.04, 4.95, 0.56, "12 Bodies × 5 (x, y, rad, vx, vy) = 60", font_size=11.5, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s4, 5.64, 2.04, 1.10, 0.56, C_SKY, line_color=C_CERULEAN, line_pt=1.0)
    add_textbox(s4, 5.64, 2.04, 1.10, 0.56, "8 Task", font_size=11, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_textbox(s4, 0.65, 2.86, 2.8, 0.32, "classic80_sincos_v1 (80-d)", font_size=12, bold=True, color=C_TEAL)
    add_rect(s4, 0.65, 3.22, 3.96, 0.56, C_SOFT_TEAL, line_color=C_TEAL, line_pt=1.0)
    add_textbox(s4, 0.65, 3.22, 3.96, 0.56, "Pos & Vel = 48 (Identical)", font_size=11, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s4, 4.65, 3.22, 1.98, 0.56, C_TEAL, line_color=C_NAVY, line_pt=0.8)
    add_textbox(s4, 4.65, 3.22, 1.98, 0.56, "sin(θ), cos(θ) = 24", font_size=11, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s4, 6.67, 3.22, 1.10, 0.56, C_SKY, line_color=C_CERULEAN, line_pt=1.0)
    add_textbox(s4, 6.67, 3.22, 1.10, 0.56, "8 Task", font_size=11, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_textbox(
        s4,
        0.65,
        4.00,
        7.25,
        0.62,
        "8 Task Features: score, sim_time, relative hurdle & finish distances (/40), failed, jumped, left/right foot grounded.\nNote: 80-d replaces raw radians with periodic sin/cos; all 176 archived training runs used 68-d.",
        font_size=11,
        color=C_MUTED,
    )
    beats4.append(slice_shapes(s4, b))

    r_cards = [
        ("Deep-Copied Raw Frames", "ctypes reads DLL directly; callbacks receive deep copies so rewards cannot mutate env state.", C_SKY),
        ("Encoder-Decoupled Reward", "reward_fn(prev_frame, action, next_frame, info) operates on raw dicts—zero rewrite for 68/80-d.", C_CERULEAN),
        ("Strict Metadata Guard", "Checkpoints must declare state_dim & state_encoding explicitly; never silently default to 68.", C_INDIGO),
    ]
    b = mark(s4)
    for idx, (rt, rb, rc) in enumerate(r_cards):
        ry = 1.14 + idx * 1.24
        add_card(s4, 8.32, ry, 4.56, 1.12, rt, accent_color=rc, bg_color=C_ICE, title_size=12.5)
        add_textbox(s4, 8.46, ry + 0.44, 4.28, 0.62, rb, font_size=11, color=C_TEXT)
    beats4.append(slice_shapes(s4, b))

    b = mark(s4)
    add_rect(s4, 0.45, 4.96, 12.43, 1.92, C_MIST, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
    add_textbox(s4, 0.65, 5.06, 12.0, 0.32, "Pre-Training Interface Verification Passed (docs/VALIDATION.md)", font_size=13, bold=True, color=C_NAVY)
    v_pills = [
        ("16 Key Masks Verified", "Finite float32 outputs on live DLL across all 16 actions", C_ROYAL),
        ("sin/cos Math Check", "Exact periodic correspondence verified on synthetic angles", C_CERULEAN),
        ("DATA_CONTRACT v2", "Explicit schema_version=2 & physics_reset_randomized=False", C_TEAL),
    ]
    vpw = 3.88
    for idx, (vt, vb, vc) in enumerate(v_pills):
        vx = 0.65 + idx * (vpw + 0.20)
        add_rect(s4, vx, 5.48, vpw, 1.20, C_WHITE, line_color=vc, line_pt=1.1, rounded=True)
        add_textbox(s4, vx + 0.12, 5.58, vpw - 0.24, 0.32, vt, font_size=12, bold=True, color=vc, align=PP_ALIGN.CENTER)
        add_textbox(s4, vx + 0.12, 5.95, vpw - 0.24, 0.62, vb, font_size=11, color=C_TEXT, align=PP_ALIGN.CENTER)
    beats4.append(slice_shapes(s4, b))

    apply_slide_animations(s4, beats4, preset="fade", stagger_ms=45)
    set_notes(
        s4,
        "[1.5 min | Role 1 / Role 5]\n"
        "Slide 4 shows Role 1's environment and state representation. Both 68-d and 80-d encodings share the exact same RunningEnv and raw-frame reward signature.\n"
        "All 16 actions, finite float32 constraints, and strict metadata checks passed before training began.",
    )

    # ------------------------------------------------------------------
    # SLIDE 5: Section 2 - Methods (2/5) (Fade - Preset 10)
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    add_header_footer(
        s5,
        5,
        "2 · METHODS EXPLORED (2/5)",
        "Classroom DQN Architecture & Training Engineering (Role 2)",
        "Value-based Q-Learning (train_dqn.py) with experience replay, target sync, action repeat, and full-state resume",
    )
    beats5 = []
    b = mark(s5)
    add_rect(s5, 0.45, 1.14, 12.43, 2.08, C_ICE, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
    add_textbox(s5, 0.65, 1.22, 8.0, 0.30, "Q-Network & Decision Loop", font_size=13.5, bold=True, color=C_NAVY)
    nodes = [
        ("State s_t", "68-d float32", C_SKY),
        ("Linear 1", "68 → 128 + ReLU", C_CERULEAN),
        ("Linear 2", "128 → 128 + ReLU", C_ROYAL),
        ("Q-Values", "128 → 16 Actions", C_INDIGO),
        ("Action Repeat", "Hold 8 Frames (0.27s)", C_TEAL),
    ]
    nw = 2.12
    ngap = 0.34
    for idx, (nt, nb, nc) in enumerate(nodes):
        nx = 0.65 + idx * (nw + ngap)
        add_rect(s5, nx, 1.66, nw, 1.30, C_WHITE, line_color=nc, line_pt=1.8, rounded=True)
        add_rect(s5, nx, 1.66, nw, 0.42, nc)
        add_textbox(s5, nx, 1.66, nw, 0.42, nt, font_size=12, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s5, nx + 0.08, 2.22, nw - 0.16, 0.62, nb, font_size=11.5, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        if idx < 4:
            arr = s5.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(nx + nw + 0.06), Inches(2.18), Inches(0.22), Inches(0.26))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_CERULEAN
            arr.line.fill.background()
    beats5.append(slice_shapes(s5, b))

    eng_cards = [
        ("Replay Buffer & Target Sync", "100k Decisions", "Batch 64 · γ=0.99 · Adam lr=3e-4\nOnline update /4f · Target sync /500f", C_ROYAL),
        ("Early ε-Greedy Schedule", "ε → 0.05 @ 500k", "Linear decay in physics frames (not decisions)\nWarmup 1,000f before gradient updates", C_CERULEAN),
        ("Controlled Switches", "Vanilla / DDQN", "Optional n-step, grad clip, feature scaling\nOptional --stop-on-success on eval pass", C_TEAL),
        ("Checkpoint & Full Resume", "success_then_dist", "Saves best_model.pt (~114 KB delivery)\nFull resume_model.pt enables 3M scaling", C_INDIGO),
    ]
    ew, eh = 6.10, 1.72
    for idx, (et, emetric, edesc, ecol) in enumerate(eng_cards):
        col = idx % 2
        row = idx // 2
        ex = 0.45 + col * (ew + 0.23)
        ey = 3.40 + row * (eh + 0.18)
        b = mark(s5)
        add_rect(s5, ex, ey, ew, eh, C_WHITE, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
        add_rect(s5, ex, ey, 0.10, eh, ecol)
        add_textbox(s5, ex + 0.24, ey + 0.14, 3.1, 0.34, et, font_size=13, bold=True, color=C_NAVY)
        add_rect(s5, ex + 3.50, ey + 0.14, 2.42, 0.42, C_PALE_SKY, line_color=ecol, line_pt=0.9, rounded=True)
        add_textbox(s5, ex + 3.50, ey + 0.14, 2.42, 0.42, emetric, font_size=12, bold=True, color=ecol, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s5, ex + 0.24, ey + 0.64, ew - 0.40, 0.96, edesc, font_size=12, color=C_TEXT)
        beats5.append(slice_shapes(s5, b))

    apply_slide_animations(s5, beats5, preset="fade", stagger_ms=45)
    set_notes(
        s5,
        "[1.5 min | Role 2 / Role 5]\n"
        "Slide 5 covers Role 2's classroom DQN implementation: 68→128→128→16 MLP, Action Repeat=8, 100k decision replay buffer, target sync every 500 frames, early epsilon decay to 0.05 at 500k frames, and full-state resume.",
    )

    # ------------------------------------------------------------------
    # SLIDE 6: Section 2 - Methods (3/5) (Fade - Preset 10)
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    add_header_footer(
        s6,
        6,
        "2 · METHODS EXPLORED (3/5)",
        "Reward Function Evolution & Verification (Role 3)",
        "Six switchable raw-frame reward modes; v3a_f10 unlocked consistent 100m clearance",
    )
    beats6 = []
    b = mark(s6)
    add_rect(s6, 0.45, 1.14, 12.43, 1.66, C_ICE, line_color=C_CERULEAN, line_pt=1.6, rounded=True)
    add_rect(s6, 0.65, 1.28, 2.40, 0.32, C_CERULEAN, rounded=True)
    add_textbox(s6, 0.65, 1.28, 2.40, 0.32, "WINNING FORMULA · v3a_f10", font_size=10.5, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_textbox(
        s6,
        0.65,
        1.72,
        7.40,
        0.68,
        "r = 5 × (Δx / 400)  −  0.01 × Δτ  −  10 F  +  10 S",
        font_size=18,
        bold=True,
        color=C_NAVY,
        font_name=FONT_MONO,
        valign=MSO_ANCHOR.MIDDLE,
    )
    terms = [
        ("5(Δx/400)", "Dense horizontal velocity", C_ROYAL),
        ("−0.01 Δτ", "Time cost stops stalling", C_TEAL),
        ("−10F / +10S", "Strong fall penalty & win", C_INDIGO),
    ]
    for idx, (tk, tv, tc) in enumerate(terms):
        ty = 1.26 + idx * 0.48
        add_rect(s6, 8.20, ty, 4.48, 0.40, C_WHITE, line_color=tc, line_pt=1.0, rounded=True)
        add_textbox(s6, 8.32, ty, 1.45, 0.40, tk, font_size=11, bold=True, color=tc, font_name=FONT_MONO, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s6, 9.80, ty, 2.80, 0.40, tv, font_size=11, color=C_TEXT, valign=MSO_ANCHOR.MIDDLE)
    beats6.append(slice_shapes(s6, b))

    add_textbox(s6, 0.45, 2.98, 12.4, 0.34, "Iterative Design Progression (reward.py)", font_size=13.5, bold=True, color=C_NAVY)
    rew_steps = [
        ("baseline", "Δscore − 2F + 10S", "Sparse integer score\n0% pass (V4: 55.0m)", C_MUTED, C_MIST),
        ("improved", "Δx/400 + 0.2ΔH\n− 0.01Δτ − 2F + 10S", "Adds continuous x & posture\nWeak at 100k budget", C_SKY, C_WHITE),
        ("gait_v2 / v3", "Foot-stride signal g\nwith 1× or 5× scale", "Early gait shaping\nHigh early-fall rate", C_CERULEAN, C_WHITE),
        ("no_posture", "Δx/400 − 0.01Δτ\n− 2F + 10S", "Ablation: posture ΔH\nnot strictly needed", C_TEAL, C_WHITE),
        ("v3a_f10 ★", "5(Δx/400) − 0.01Δτ\n− 10F + 10S", "7/7 Seeds Cleared\nLowest timeout (6.1%)", C_ROYAL, C_PALE_SKY),
    ]
    rw2 = 2.26
    rgap2 = 0.28
    b = mark(s6)
    for idx, (rname, rform, rnote, rcol, rbg) in enumerate(rew_steps):
        rx = 0.45 + idx * (rw2 + rgap2)
        add_rect(s6, rx, 3.42, rw2, 2.38, rbg, line_color=rcol, line_pt=1.5 if idx == 4 else 1.0, rounded=True)
        add_rect(s6, rx, 3.42, rw2, 0.42, rcol)
        add_textbox(s6, rx, 3.42, rw2, 0.42, rname, font_size=12, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_textbox(s6, rx + 0.08, 3.96, rw2 - 0.16, 0.72, rform, font_size=10.5, bold=True, color=C_NAVY, font_name=FONT_MONO, align=PP_ALIGN.CENTER)
        add_rect(s6, rx + 0.14, 4.76, rw2 - 0.28, 0.015, C_BORDER_BLUE)
        add_textbox(s6, rx + 0.08, 4.86, rw2 - 0.16, 0.84, rnote, font_size=10.5, color=C_TEXT, align=PP_ALIGN.CENTER)
        if idx < 4:
            arr = s6.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(rx + rw2 + 0.05), Inches(4.48), Inches(0.18), Inches(0.24))
            arr.fill.solid()
            arr.fill.fore_color.rgb = C_SKY
            arr.line.fill.background()
    beats6.append(slice_shapes(s6, b))

    b = mark(s6)
    add_rect(s6, 0.45, 6.02, 6.10, 0.88, C_WHITE, line_color=C_CERULEAN, line_pt=1.0, rounded=True)
    add_textbox(s6, 0.62, 6.08, 5.76, 0.76, "Verified Correctness: 15 unit tests + 1,916 online/offline cross-encoding transitions match within floating-point tolerance.", font_size=11.5, color=C_TEXT, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s6, 6.78, 6.02, 6.10, 0.88, C_PALE_SKY, line_color=C_ROYAL, line_pt=1.0, rounded=True)
    add_textbox(s6, 6.95, 6.08, 5.76, 0.76, "Fairness Protocol: Raw returns across reward modes are non-comparable; all models are judged by distance (m) & pass rate.", font_size=11.5, bold=True, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)
    beats6.append(slice_shapes(s6, b))

    apply_slide_animations(s6, beats6, preset="fade", stagger_ms=45)
    set_notes(
        s6,
        "[1.5 min | Role 3 / Role 5]\n"
        "Slide 6 highlights Role 3's reward evolution from sparse baseline to our winning v3a_f10 formula: 5x continuous progress minus small time cost and -10 fall penalty.\n"
        "All 6 reward functions passed 15 unit tests and 1,916 cross-encoding checks.",
    )

    # ------------------------------------------------------------------
    # SLIDE 7: Section 2 - Methods (4/5) (Zoom - Preset 53)
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    add_header_footer(
        s7,
        7,
        "2 · METHODS EXPLORED (4/5)",
        "Experimental Protocol & V1–V16 Exploration Path (Role 4)",
        "176 archived runs under fixed physics-frame budgets, fixed seeds, and single-factor controls",
    )
    beats7 = []
    b = mark(s7)
    milestones_v = [
        ("V1–V3 Prototypes (66 Runs)", "Screened reward shaping & AR=8", C_MUTED),
        ("V4 Grid (46 Runs)", "Vanilla+v3a_f10 2M reached 67.1m", C_SKY),
        ("V5–V10 Sweeps (36 Runs)", "Early ε=500k & Replay=100k", C_CERULEAN),
        ("V11–V16 Clearance (28 Runs)", "Seed 3 @1.39M → All 7 Cleared", C_ROYAL),
    ]
    mw = 2.98
    mgap = 0.17
    for idx, (mt, mb, mc) in enumerate(milestones_v):
        mx = 0.45 + idx * (mw + mgap)
        add_rect(s7, mx, 1.12, mw, 0.96, C_ICE, line_color=mc, line_pt=1.2, rounded=True)
        add_textbox(s7, mx + 0.10, 1.20, mw - 0.20, 0.32, mt, font_size=11.5, bold=True, color=mc, align=PP_ALIGN.CENTER)
        add_textbox(s7, mx + 0.10, 1.56, mw - 0.20, 0.44, mb, font_size=11, color=C_TEXT, align=PP_ALIGN.CENTER)
    beats7.append(slice_shapes(s7, b))

    b = mark(s7)
    add_rect(s7, 0.45, 2.22, 12.43, 4.02, C_WHITE, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
    add_picture_fit(s7, CHARTS / "en_hyperparam_sweeps.png", 0.58, 2.30, 12.17, 3.86)
    beats7.append(slice_shapes(s7, b))

    b = mark(s7)
    add_rect(s7, 0.45, 6.38, 12.43, 0.56, C_PALE_SKY, line_color=C_CERULEAN, line_pt=1.0, rounded=True)
    add_textbox(
        s7,
        0.65,
        6.38,
        12.03,
        0.56,
        "Key Turning Point: Early ε decay (500k → 76.7m) + 100k Replay Buffer (77.5m vs 69.4m) unlocked V11–V16 100m clearance.",
        font_size=12,
        bold=True,
        color=C_NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    beats7.append(slice_shapes(s7, b))

    apply_slide_animations(s7, beats7, preset="zoom", stagger_ms=45)
    set_notes(
        s7,
        "[1.5 min | Role 4 / Role 5]\n"
        "Slide 7 summarizes Role 4's 176-run experimental roadmap. Moving from V4 to V10, two hyperparameter changes proved decisive: decaying epsilon to 0.05 by 500k frames and expanding replay capacity to 100k decisions.",
    )

    # ------------------------------------------------------------------
    # SLIDE 8: Section 2 - Methods (5/5) (Zoom - Preset 53)
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    add_header_footer(
        s8,
        8,
        "2 · METHODS EXPLORED (5/5)",
        "Unsuccessful Attempts & Honest Reflections (Required)",
        "All explored approaches—including underperforming variants—documented with quantitative evidence",
    )
    beats8 = []
    b = mark(s8)
    add_rect(s8, 0.45, 1.14, 6.85, 5.76, C_WHITE, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
    add_picture_fit(s8, CHARTS / "en_v4_algo_reward.png", 0.56, 1.24, 6.63, 4.40)
    add_rect(s8, 0.62, 5.80, 6.50, 0.94, C_ICE, line_color=C_SKY, line_pt=0.9, rounded=True)
    add_textbox(
        s8,
        0.74,
        5.86,
        6.26,
        0.82,
        "V4 Takeaway: Reward shaping (baseline → v3a_f10) drove far larger gains than changing Vanilla DQN to Double DQN. (Note: 1M grid omitted baseline.)",
        font_size=11.5,
        bold=True,
        color=C_NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )
    beats8.append(slice_shapes(s8, b))

    lessons = [
        ("1. Sparse Baseline Reward", "0% clearance across 2,000 evals (V4 2M: 55.0m); sparse integer score fails to shape early gait.", C_CERULEAN),
        ("2. Double DQN Did Not Beat Vanilla", "At 2M + v3a_f10, DDQN averaged 57.3m vs Vanilla's 67.1m; conservative Q targets slowed stride propagation.", C_ROYAL),
        ("3. Small Replay Buffer (25k) Forgets", "At 1M budget, 25k replay averaged 69.4m vs 77.5m for 100k; 300-decision episodes need long memory.", C_TEAL),
        ("4. Budget-End Weights & 80-d Gap", "All 7 winning runs failed at budget end (catastrophic forgetting). 80-d encoding lacks matched training runs.", C_INDIGO),
    ]
    for idx, (lt, lb, lc) in enumerate(lessons):
        ly = 1.14 + idx * 1.48
        b = mark(s8)
        add_card(s8, 7.52, ly, 5.36, 1.32, lt, accent_color=lc, bg_color=C_MIST, title_size=13)
        add_textbox(s8, 7.66, ly + 0.48, 5.08, 0.76, lb, font_size=11.5, color=C_TEXT)
        beats8.append(slice_shapes(s8, b))

    apply_slide_animations(s8, beats8, preset="zoom", stagger_ms=40)
    set_notes(
        s8,
        "[1.5 min | Role 4 / Role 5]\n"
        "Slide 8 transparently reports five methods/variants that fell short: sparse baseline reward, Double DQN underperforming Vanilla in this setup, 25k replay forgetting, budget-end weights collapsing, and the missing 80-d training benchmark.",
    )

    # ------------------------------------------------------------------
    # SLIDE 9: Section 3 - Results (1/5): Embedded 1.5x Video + 10m Speed Profile
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    add_header_footer(
        s9,
        9,
        "3 · RESULTS (1/5)",
        "Embedded 1.5× Demo Replay & 10m Speed Profile (Role 5)",
        "Seed 4 native replay shown at 1.5× speed (48 s, muted; real simulation time = 70.30 s) alongside 7-seed pacing",
    )

    # Left Video Theater Card (kept static so embedded movie is immediately visible & clickable)
    add_card(s9, 0.45, 1.14, 7.62, 5.78, "Seed 4 Native Replay Demo · 1.5× Speed (48 s | Real: 70.30 s)", accent_color=C_ROYAL, bg_color=C_ICE)
    if not VIDEO_1_5X.is_file():
        raise FileNotFoundError(f"Missing 1.5x demo video: {VIDEO_1_5X}")
    if not POSTER_PNG.is_file():
        raise FileNotFoundError(f"Missing poster PNG: {POSTER_PNG}")

    mv = s9.shapes.add_movie(
        str(VIDEO_1_5X),
        Inches(0.58),
        Inches(1.60),
        Inches(7.36),
        Inches(4.14),
        poster_frame_image=str(POSTER_PNG),
        mime_type="video/mp4",
    )
    # Explicitly set mute="1" on cMediaNode
    for cmn in s9._element.findall(f".//{{{P_NS}}}cMediaNode"):
        cmn.set("mute", "1")
    _ = mv  # keep static (not entrance-animated)

    beats9 = []
    b = mark(s9)
    add_rect(s9, 0.58, 5.88, 7.36, 0.90, C_WHITE, line_color=C_CERULEAN, line_pt=0.9, rounded=True)
    add_textbox(
        s9,
        0.70,
        5.92,
        7.12,
        0.82,
        "Click video above to play (muted for live voiceover). Watch: smooth acceleration → 50m hurdle clearance → 100m sandpit landing.\nLive Web Backup: https://run.lyihub.com/ (100m) → Upload replays/seed4_success.bin (Do NOT submit score).",
        font_size=10.3,
        color=C_TEXT,
        valign=MSO_ANCHOR.MIDDLE,
    )
    beats9.append(slice_shapes(s9, b))

    # Right Top: 10m Speed Profile Chart
    b = mark(s9)
    add_rect(s9, 8.25, 1.14, 4.63, 3.74, C_WHITE, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
    add_picture_fit(s9, CHARTS / "en_speed_splits_all7.png", 8.31, 1.20, 4.51, 3.62)
    beats9.append(slice_shapes(s9, b))

    # Right Bottom: Replay & Pacing Key Facts
    b = mark(s9)
    add_card(s9, 8.25, 5.02, 4.63, 1.90, "Replay & Pacing Highlights", accent_color=C_TEAL, bg_color=C_PALE_SKY, title_size=12.5)
    add_bullets(
        s9,
        8.37,
        5.42,
        4.39,
        1.42,
        [
            ("• Seed 4 (Demo): ", "70.30s, peaks 1.765 m/s (80–90m)."),
            ("• Seed 6 (Alt): ", "70.43s, 101.10m, top avg 1.435 m/s."),
            ("• RUNR v1 Verified: ", "1,069 B .bin + 7-seed splits."),
        ],
        font_size=10.8,
        space_after=4,
    )
    beats9.append(slice_shapes(s9, b))

    apply_slide_animations(s9, beats9, preset="zoom", stagger_ms=45)
    set_notes(
        s9,
        "[3.0 min incl. 48s Demo | Role 5 (ZHA Shuxiang)]\n"
        "Slide 9 plays our embedded Seed 4 Demo video directly—click the video to start.\n"
        "IMPORTANT: Explicitly announce 'This replay is shown at 1.5x speed for pacing; actual simulation time is 70.30 seconds over 2,109 frames.'\n"
        "Walk through start acceleration, the 50m hurdle at ~24s, the 80-90m sprint peak (1.765 m/s), and the sandpit jump landing. Backup: run.lyihub.com with seed4_success.bin.",
    )

    # ------------------------------------------------------------------
    # SLIDE 10: Section 3 - Results (2/5) (Zoom - Preset 53)
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    add_header_footer(
        s10,
        10,
        "3 · RESULTS (2/5)",
        "Verified Model Metrics & Emergent Gait Analysis (Role 5)",
        "258 DLL-verified episodes confirm 100% greedy pass rate across Seeds 1–7 and coordinated key specialization",
    )
    beats10 = []
    kpis = [
        ("7 / 7 (100%)", "Greedy Pass Rate\nSHA-256 & DLL Verified", C_ROYAL),
        ("100.53 ± 0.34 m", "Mean Finish Distance\nMax: 101.10 m (Seed 6)", C_CERULEAN),
        ("70.30 s / 82.75 s", "Fastest / Mean Time\nSeed 4 in 2,109 Frames", C_TEAL),
        ("183× vs Random", "100.53 m vs 0.55 m\n(Random AR=8 Baseline)", C_INDIGO),
    ]
    kw = 2.95
    kgap = 0.21
    b = mark(s10)
    for idx, (kv, ks, kc) in enumerate(kpis):
        kx = 0.45 + idx * (kw + kgap)
        add_rect(s10, kx, 1.12, kw, 1.12, C_ICE, line_color=kc, line_pt=1.3, rounded=True)
        add_textbox(s10, kx + 0.08, 1.18, kw - 0.16, 0.48, kv, font_size=20, bold=True, color=kc, align=PP_ALIGN.CENTER)
        add_textbox(s10, kx + 0.08, 1.70, kw - 0.16, 0.48, ks, font_size=10.5, color=C_MUTED, align=PP_ALIGN.CENTER)
    beats10.append(slice_shapes(s10, b))

    b = mark(s10)
    add_rect(s10, 0.45, 2.40, 5.75, 4.52, C_WHITE, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
    add_picture_fit(s10, CHARTS / "en_policy_comparison.png", 0.54, 2.48, 5.57, 3.65)
    add_textbox(
        s10,
        0.60,
        6.20,
        5.45,
        0.64,
        "v3a_f10 Return: 508.6 ± 2.3 (Winning) vs -8.7 (Random AR=8) & 20.9* (Smoke68, baseline).",
        font_size=11,
        bold=True,
        color=C_NAVY,
        align=PP_ALIGN.CENTER,
    )
    beats10.append(slice_shapes(s10, b))

    b = mark(s10)
    add_rect(s10, 6.38, 2.40, 6.50, 4.52, C_WHITE, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
    add_picture_fit(s10, CHARTS / "en_action_heatmap.png", 6.46, 2.46, 6.34, 3.45)
    add_rect(s10, 6.54, 6.00, 6.18, 0.80, C_PALE_SKY, line_color=C_CERULEAN, line_pt=0.9, rounded=True)
    add_textbox(
        s10,
        6.66,
        6.04,
        5.94,
        0.72,
        "Gait Commentary: Policies reject uniform random keys and concentrate on coordinated combinations (14:WOP, 11:QWP, 6:WO, 9:QP, 2:W), forming cyclic alternating strides.",
        font_size=10.8,
        bold=True,
        color=C_NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )
    beats10.append(slice_shapes(s10, b))

    apply_slide_animations(s10, beats10, preset="zoom", stagger_ms=45)
    set_notes(
        s10,
        "[2.0 min | Role 5]\n"
        "Slide 10 presents quantitative evaluation metrics across 258 live DLL episodes. Winning policies achieve 100.53m average distance vs 0.55m for random AR=8.\n"
        "The heatmap on the right proves all 7 seeds converged on structured multi-key stride combos like WOP, QWP, WO, and QP.",
    )

    # ------------------------------------------------------------------
    # SLIDE 11: Section 3 - Results (3/5) (Zoom - Preset 53)
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    add_header_footer(
        s11,
        11,
        "3 · RESULTS (3/5)",
        "Controlled Comparisons & Multi-Seed Scaling (Role 4)",
        "Same-seed learning trajectories (Seed 2, 2M) and V14–V16 multi-seed clearance vs budget-end drop",
    )
    beats11 = []
    b = mark(s11)
    add_rect(s11, 0.45, 1.14, 6.12, 4.52, C_WHITE, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
    add_picture_fit(s11, CHARTS / "en_seed2_curves.png", 0.55, 1.24, 5.92, 4.30)
    add_rect(s11, 0.45, 5.80, 6.12, 1.12, C_ICE, line_color=C_ROYAL, line_pt=1.0, rounded=True)
    add_textbox(
        s11,
        0.62,
        5.86,
        5.78,
        1.00,
        "Commentary (V4 2M): On identical Seed 2 & 2M budget, Vanilla+v3a_f10 reaches 67.1m mean best across Seeds 1–3 vs 55.0m for baseline. High evaluation variance confirms need for best-model tracking.",
        font_size=11.5,
        color=C_TEXT,
        valign=MSO_ANCHOR.MIDDLE,
    )
    beats11.append(slice_shapes(s11, b))

    b = mark(s11)
    add_rect(s11, 6.76, 1.14, 6.12, 4.52, C_WHITE, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
    add_picture_fit(s11, CHARTS / "en_v14_multiseed.png", 6.86, 1.24, 5.92, 4.30)
    add_rect(s11, 6.76, 5.80, 6.12, 1.12, C_PALE_SKY, line_color=C_CERULEAN, line_pt=1.0, rounded=True)
    add_textbox(
        s11,
        6.93,
        5.86,
        5.78,
        1.00,
        "Commentary (V14–V16): Seeds 2, 5, 7 cleared within 2M frames; Seeds 1, 4, 6 reached 94.8–99.8m then cleared after 2.5M–3M resume—yet ALL 6 budget-end bars collapsed.",
        font_size=11.5,
        bold=True,
        color=C_NAVY,
        valign=MSO_ANCHOR.MIDDLE,
    )
    beats11.append(slice_shapes(s11, b))

    apply_slide_animations(s11, beats11, preset="zoom", stagger_ms=45)
    set_notes(
        s11,
        "[1.5 min | Role 4 / Role 5]\n"
        "Slide 11 highlights Role 4's controlled comparisons: v3a_f10 consistently lifts the ceiling over baseline on the same seed, and V14–V16 scales clearance across all 7 seeds—while exposing universal budget-end regression.",
    )

    # ------------------------------------------------------------------
    # SLIDE 12: Section 3 - Results (4/5) (Zoom - Preset 53)
    # ------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    add_header_footer(
        s12,
        12,
        "3 · RESULTS (4/5)",
        "Failure Mode Analysis Across 11,720 Evaluations (Role 5)",
        "Mutually exclusive failure taxonomy over 176 archived runs pinpoints where & why policies break down",
    )
    beats12 = []
    b = mark(s12)
    add_rect(s12, 0.45, 1.14, 6.82, 3.88, C_WHITE, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
    add_picture_fit(s12, CHARTS / "en_failure_distribution.png", 0.52, 1.22, 6.68, 3.72)
    beats12.append(slice_shapes(s12, b))

    b = mark(s12)
    add_rect(s12, 7.45, 1.14, 5.43, 3.88, C_WHITE, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
    add_picture_fit(s12, CHARTS / "en_failure_by_reward.png", 7.52, 1.22, 5.29, 3.72)
    beats12.append(slice_shapes(s12, b))

    f_pills = [
        ("Primary Bottleneck: 5–25m", "49.9% (5,844 evals) fall in short-range stride transition; 18.3% fall at <5m start.", C_ROYAL),
        ("v3a_f10 Reshapes Outcomes", "Cuts 120s timeout from 15.1% (baseline) to 6.1%, doubling mean distance to 20.7m (12/12 wins).", C_CERULEAN),
        ("Late-Stage Failure Cases", "54.1m hurdle trip (V4 Seed 1 @1.63M) & 99.8m near-finish fall without sandpit landing (V14 Seed 6).", C_INDIGO),
    ]
    fw = 4.00
    b = mark(s12)
    for idx, (ft, fb, fc) in enumerate(f_pills):
        fx = 0.45 + idx * (fw + 0.215)
        add_card(s12, fx, 5.20, fw, 1.72, ft, accent_color=fc, bg_color=C_ICE, title_size=13)
        add_textbox(s12, fx + 0.14, 5.66, fw - 0.28, 1.16, fb, font_size=11.5, color=C_TEXT)
    beats12.append(slice_shapes(s12, b))

    apply_slide_animations(s12, beats12, preset="zoom", stagger_ms=45)
    set_notes(
        s12,
        "[1.5 min | Role 5]\n"
        "Slide 12 details Role 5's failure study over 11,720 archived greedy evaluations. Nearly half (49.9%) of failures occur between 5 and 25 meters.\n"
        "Comparing reward families shows v3a_f10 sharply reduces both start falls and conservative timeouts, pushing agents to the 50m hurdle and 100m jump.",
    )

    # ------------------------------------------------------------------
    # SLIDE 13: Section 3 - Results (5/5) (Zoom - Preset 53)
    # ------------------------------------------------------------------
    s13 = prs.slides.add_slide(blank)
    add_header_footer(
        s13,
        13,
        "3 · RESULTS (5/5)",
        "Catastrophic Forgetting & Noise Robustness (Role 5)",
        "Why budget-end weights fail 100% of the time and how sensitive deterministic policies are to tiny action noise",
    )
    beats13 = []
    b = mark(s13)
    add_rect(s13, 0.45, 1.14, 6.72, 4.18, C_WHITE, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
    add_picture_fit(s13, CHARTS / "en_degradation_timeline.png", 0.52, 1.22, 6.58, 4.02)
    add_card(s13, 0.45, 5.48, 6.72, 1.44, "Commentary 1 · Post-Clearance Catastrophic Forgetting", accent_color=C_CERULEAN, bg_color=C_ICE, title_size=12.5)
    add_textbox(
        s13,
        0.59,
        5.92,
        6.44,
        0.92,
        "7/7 seeds collapsed at budget end (mean 36.1m; Seed 7 dropped 100.2m → 13.5m in 10k frames). Fixed ε=0.05 updates overwrite rare winning gaits, proving best_model.pt selection essential.",
        font_size=11.3,
        color=C_TEXT,
    )
    beats13.append(slice_shapes(s13, b))

    b = mark(s13)
    add_rect(s13, 7.35, 1.14, 5.53, 4.18, C_WHITE, line_color=C_BORDER_BLUE, line_pt=1.0, rounded=True)
    add_picture_fit(s13, CHARTS / "en_robustness_curve.png", 7.42, 1.22, 5.39, 4.02)
    add_card(s13, 7.35, 5.48, 5.53, 1.44, "Commentary 2 · Action-Noise Stress Test (210 Episodes)", accent_color=C_INDIGO, bg_color=C_PALE_SKY, title_size=12.5)
    add_textbox(
        s13,
        7.49,
        5.92,
        5.25,
        0.92,
        "Tiny ε=0.01 noise drops pass rate 100% → 8.6% (mean 55.5m); ε=0.05 drops it to 1.4% (24.4m). Deterministic reset yields narrow-manifold policies.",
        font_size=11.3,
        color=C_TEXT,
    )
    beats13.append(slice_shapes(s13, b))

    apply_slide_animations(s13, beats13, preset="zoom", stagger_ms=45)
    set_notes(
        s13,
        "[2.0 min | Role 5]\n"
        "Slide 13 presents two key engineering insights from Role 5: first, all 7 seeds suffer catastrophic forgetting if trained past clearance (Seed 7 fell from 100.2m to 13.5m in just 10k frames).\n"
        "Second, across 210 perturbation episodes, even 1% random key noise collapses pass rate from 100% to 8.6%, highlighting narrow-trajectory fragility.",
    )

    # ------------------------------------------------------------------
    # SLIDE 14: Section 4 - Conclusion (Float Up - Preset 42)
    # ------------------------------------------------------------------
    s14 = prs.slides.add_slide(blank)
    add_header_footer(
        s14,
        14,
        "4 · CONCLUSION",
        "Key Conclusions, Honest Scope & Future Directions",
        "Complete classroom DQN engineering loop verified from physics DLL to browser replay",
    )
    beats14 = []
    cols = [
        ("Key Conclusions", C_ROYAL, C_ICE, [
            ("1. End-to-End Classroom DQN: ", "Delivered clean interface, 6 rewards, 176 runs, 7 winning checkpoints & verified .bin replays."),
            ("2. Winning Recipe: ", "v3a_f10 + early ε decay (500k) + 100k replay + AR=8 cleared all 7 seeds (best 70.30s)."),
            ("3. Best-Checkpoint Rule: ", "Mandatory to avoid post-clearance forgetting (all 7 budget ends failed at 36.1m avg)."),
        ]),
        ("Honest Boundaries", C_CERULEAN, C_MIST, [
            ("1. No 80-d Training Runs: ", "classic80_sincos_v1 interface verified, but all 176 runs used 68-d; no superiority claimed."),
            ("2. No PPO Benchmark: ", "Strictly scoped to classroom value-based DQN; upstream PPO excluded."),
            ("3. Narrow Noise Margin: ", "Deterministic physics yields brittle trajectories (8.6% pass at ε=0.01 noise)."),
        ]),
        ("Future Work", C_TEAL, C_SOFT_TEAL, [
            ("1. Matched 80-d Study: ", "Run 68-d vs 80-d under identical v3a_f10, 2M budget, and Seeds 1–7."),
            ("2. Robustness Training: ", "Inject small action noise or initial pushes during training to widen safe gait basin."),
            ("3. Decay & Auto-Stop: ", "Pair LR annealing with --stop-on-success to preserve peak winning policies."),
        ]),
    ]
    cw3 = 4.00
    for idx, (ct, cc, cbg, citems) in enumerate(cols):
        cx = 0.45 + idx * (cw3 + 0.215)
        b = mark(s14)
        add_card(s14, cx, 1.16, cw3, 4.78, ct, accent_color=cc, bg_color=cbg, title_size=14.5)
        add_bullets(s14, cx + 0.14, 1.72, cw3 - 0.28, 4.05, citems, font_size=12.5, lead_color=cc, space_after=14)
        beats14.append(slice_shapes(s14, b))

    b = mark(s14)
    add_rect(s14, 0.45, 6.14, 12.43, 0.78, C_PALE_SKY, line_color=C_CERULEAN, line_pt=1.4, rounded=True)
    add_textbox(
        s14,
        0.65,
        6.14,
        12.03,
        0.78,
        "Thank You!  Questions & Discussion (Q & A)   |   GitHub: kiritojie/reinforcement-learning-2609",
        font_size=15,
        bold=True,
        color=C_NAVY,
        align=PP_ALIGN.CENTER,
        valign=MSO_ANCHOR.MIDDLE,
    )
    beats14.append(slice_shapes(s14, b))

    apply_slide_animations(s14, beats14, preset="float", stagger_ms=50)
    set_notes(
        s14,
        "[1.5 min | Role 5]\n"
        "Slide 14 wraps up with our three verified conclusions, honest scope boundaries, and concrete next steps. Thank you—we welcome your questions!",
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    return OUT_PPTX


if __name__ == "__main__":
    out = build_deck()
    print(f"Generated {out} ({TOTAL_SLIDES} slides)")
