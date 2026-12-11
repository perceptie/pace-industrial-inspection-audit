#!/usr/bin/env python3
"""
Unified Native Editable PPTX Figure Generator for AEI Paper:
  - graphical_abstract.pptx  (180 x 72 mm, 2.5:1 -> mandatory GA PDF & >=2500x1000 PNG)
  - fig1_scenario.pptx       (180 x 68 mm -> Blender 3D cutaway + editable PPTX overlay)
  - fig2_information_model.pptx (180 x 72 mm -> 5-Layer PROV-O Info Model + 3-Backend Projection)
  - fig3_pace_calculus.pptx  (180 x 58 mm -> 4-Stage Verify->Quantify->Repair->Act + Feedback Rail)

Palette A (Navy & Teal Engineering Informatics House Style), 100% matched to Figs. 4-10.
Every text box, container, badge, diamond, and arrow is a native editable PowerPoint shape.
"""
import os
import shutil
import subprocess
from PIL import Image, ImageEnhance
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Mm, Pt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
BLENDER_RAW = os.path.join(OUT_DIR, "fig1_blender_tunnel.png")
BLENDER_PRINT = os.path.join(OUT_DIR, "fig1_blender_tunnel_print.png")

# Exact Palette A RGB constants
def rgb(h):
    h = h.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

NAVY      = rgb("#173B57")
NAVY_BG   = rgb("#E8EFF5")
NAVY_MID  = rgb("#3A617F")
TEAL      = rgb("#006E65")
TEAL_BG   = rgb("#E6F3F1")
VERMIL    = rgb("#A9421A")
VERMIL_BG = rgb("#FAECE6")
OCHRE     = rgb("#8B6300")
OCHRE_BG  = rgb("#FBF4E0")
SLATE     = rgb("#586674")
SLATE_BG  = rgb("#F2F5F7")
PLUM      = rgb("#655085")
PLUM_BG   = rgb("#F2EEF6")
INK       = rgb("#18232A")
BORDER    = rgb("#C2CFD8")
WHITE     = rgb("#FFFFFF")

FONT = "Liberation Sans"

def prepare_blender_print():
    im = Image.open(BLENDER_RAW).convert("RGB")
    # Crisp gallery-paper lift (+22% brightness, +12% contrast) so tunnel reads brightly on white Elsevier paper
    im = ImageEnhance.Brightness(im).enhance(1.22)
    im = ImageEnhance.Contrast(im).enhance(1.10)
    im.save(BLENDER_PRINT, quality=95)

def new_deck(w_mm, h_mm):
    prs = Presentation()
    prs.core_properties.author = "Zixi Wang, Weimin Wu"
    prs.core_properties.last_modified_by = "Zixi Wang, Weimin Wu"
    prs.core_properties.title = "PACE AEI Figure"
    prs.slide_width = Mm(w_mm)
    prs.slide_height = Mm(h_mm)
    blank = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank)
    # Clean white slide background
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = WHITE
    return prs, slide

def add_rect(slide, x, y, w, h, fill_c=WHITE, line_c=BORDER, line_pt=0.75, rounded=True, dash=False):
    st = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(st, Mm(x), Mm(y), Mm(w), Mm(h))
    if rounded:
        sh.adjustments[0] = 0.08
    if fill_c is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_c
    if line_c is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line_c
        sh.line.width = Pt(line_pt)
        if dash:
            from pptx.enum.dml import MSO_LINE_DASH_STYLE
            sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    return sh

def add_diamond(slide, cx, cy, sz, fill_c=OCHRE_BG, line_c=OCHRE, line_pt=1.0, text="?"):
    sh = slide.shapes.add_shape(MSO_SHAPE.DIAMOND, Mm(cx - sz/2), Mm(cy - sz/2), Mm(sz), Mm(sz))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_c
    sh.line.color.rgb = line_c
    sh.line.width = Pt(line_pt)
    tf = sh.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(7.2)
    r.font.bold = True
    r.font.color.rgb = line_c
    return sh

def add_text(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, fill_c=None, line_c=None, pad_mm=0.4):
    """lines: list of (text, pt, bold, color, italic_optional)"""
    tb = slide.shapes.add_textbox(Mm(x), Mm(y), Mm(w), Mm(h))
    if fill_c is not None:
        tb.fill.solid()
        tb.fill.fore_color.rgb = fill_c
    if line_c is not None:
        tb.line.color.rgb = line_c
        tb.line.width = Pt(0.6)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Mm(pad_mm)
    tf.margin_right = Mm(pad_mm)
    tf.margin_top = Mm(pad_mm * 0.6)
    tf.margin_bottom = Mm(pad_mm * 0.6)
    for idx, spec in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_before = Pt(0)
        p.space_after = Pt(1.0)
        if isinstance(spec, list):
            # Multi-run inline paragraph
            for seg in spec:
                txt, pt, bold, col = seg[:4]
                ital = seg[4] if len(seg) > 4 else False
                sup = seg[5] if len(seg) > 5 else False
                r = p.add_run()
                r.text = txt
                r.font.name = FONT
                r.font.size = Pt(pt)
                r.font.bold = bold
                r.font.italic = ital
                r.font.color.rgb = col
                if sup:
                    r._r.get_or_add_rPr().set("baseline", "30000")
        else:
            txt, pt, bold, col = spec[:4]
            ital = spec[4] if len(spec) > 4 else False
            r = p.add_run()
            r.text = txt
            r.font.name = FONT
            r.font.size = Pt(pt)
            r.font.bold = bold
            r.font.italic = ital
            r.font.color.rgb = col
    return tb

def add_arrow_block(slide, x, y, w, h, fill_c=NAVY, direction="right"):
    st = {
        "right": MSO_SHAPE.RIGHT_ARROW,
        "down":  MSO_SHAPE.DOWN_ARROW,
        "left":  MSO_SHAPE.LEFT_ARROW,
    }[direction]
    sh = slide.shapes.add_shape(st, Mm(x), Mm(y), Mm(w), Mm(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_c
    sh.line.fill.background()
    if direction in ("right", "left"):
        sh.adjustments[0] = 0.45
        sh.adjustments[1] = 0.45
    return sh

def add_line_arrow(slide, x1, y1, x2, y2, color=NAVY, pt=1.1, dash=False, end_arrow=True, start_arrow=False):
    from pptx.oxml.xmlchemy import OxmlElement
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Mm(x1), Mm(y1), Mm(x2), Mm(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(pt)
    if dash:
        from pptx.enum.dml import MSO_LINE_DASH_STYLE
        conn.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    ln = conn.line._get_or_add_ln()
    if end_arrow:
        t = OxmlElement("a:tailEnd")
        t.set("type", "triangle")
        t.set("w", "med")
        t.set("len", "med")
        ln.append(t)
    if start_arrow:
        h = OxmlElement("a:headEnd")
        h.set("type", "triangle")
        h.set("w", "med")
        h.set("len", "med")
        ln.append(h)
    return conn


# ==============================================================================
# 1. GRAPHICAL ABSTRACT (180 x 72 mm, 2.5:1) - Anchor: GA Option A
# ==============================================================================
def build_ga():
    prs, s = new_deck(180.0, 72.0)

    # Subtle top title bar
    add_text(s, 3.0, 1.8, 174.0, 6.2, [
        [("PACE: ", 10.0, True, NAVY),
         ("Provenance-Aware Release Auditing & Active Ranking Certification for Industrial Visual Inspection", 9.4, True, INK)]
    ], align=PP_ALIGN.CENTER)
    add_line_arrow(s, 6.0, 8.6, 174.0, 8.6, color=BORDER, pt=0.75, end_arrow=False)

    # --- STATION 1 (Left, x=3..54): Industrial Captures & Open Identity ---
    add_rect(s, 3.0, 11.0, 51.0, 49.5, fill_c=SLATE_BG, line_c=BORDER, line_pt=0.8)
    add_text(s, 4.5, 12.2, 48.0, 5.2, [("1. Unresolved Release Evidence", 8.2, True, NAVY)], align=PP_ALIGN.CENTER)
    # Cropped Blender thumbnail
    s.shapes.add_picture(BLENDER_PRINT, Mm(5.2), Mm(18.0), width=Mm(46.6), height=Mm(26.2))
    add_rect(s, 5.2, 18.0, 46.6, 26.2, fill_c=None, line_c=SLATE, line_pt=0.65, rounded=False)
    # Ledger gap callout below thumbnail
    add_rect(s, 5.2, 46.0, 46.6, 12.8, fill_c=OCHRE_BG, line_c=OCHRE, line_pt=0.8)
    add_diamond(s, 9.6, 52.4, 5.2, fill_c=WHITE, line_c=OCHRE, line_pt=1.0, text="?")
    add_text(s, 13.0, 46.5, 38.2, 11.8, [
        ("Open physical-asset crosswalk", 6.2, True, OCHRE),
        ("Repeated rail views · 0% rail LiDAR", 5.6, False, INK),
        ("Unit vs. frame shift: 31% → 20% anom.", 5.5, False, SLATE),
    ], valign=MSO_ANCHOR.MIDDLE, pad_mm=0.15)

    # Arrow 1 -> 2
    add_arrow_block(s, 55.6, 32.8, 5.8, 6.0, fill_c=NAVY)

    # --- STATION 2 (Center, x=63..121): Four-Stage PACE Active Calculus ---
    add_rect(s, 63.0, 11.0, 58.0, 49.5, fill_c=NAVY_BG, line_c=NAVY, line_pt=1.0)
    add_text(s, 64.5, 12.2, 55.0, 5.2, [("2. PACE Four-Stage Calculus", 8.2, True, NAVY)], align=PP_ALIGN.CENTER)

    stages = [
        ("VERIFY",   "PROV-O/SHACL + SQL/C++20\nThree-valued release gate", TEAL,   TEAL_BG),
        ("QUANTIFY", "Exact κ* breakdown &\nHasse partial order",             NAVY,   WHITE),
        ("REPAIR",   "0.00%-gap MILP & shared\nPACE-MarginRepair",            PLUM,   PLUM_BG),
        ("ACT",      "ε-VoI active audit &\nclosed-loop robot patrol",        VERMIL, VERMIL_BG),
    ]
    for i, (st_nm, st_desc, sc, sbg) in enumerate(stages):
        yy = 18.4 + i * 10.2
        add_rect(s, 65.5, yy, 53.0, 8.6, fill_c=sbg, line_c=sc, line_pt=0.85)
        add_rect(s, 65.5, yy, 16.5, 8.6, fill_c=sc, line_c=sc, line_pt=0.85)
        add_text(s, 65.8, yy + 0.5, 15.9, 7.6, [(st_nm, 6.8, True, WHITE)], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, pad_mm=0.1)
        add_text(s, 82.8, yy + 0.4, 35.0, 7.8, [(st_desc, 6.4, False, INK)], valign=MSO_ANCHOR.MIDDLE, pad_mm=0.2)
        if i < 3:
            add_line_arrow(s, 73.7, yy + 8.6, 73.7, yy + 10.2, color=NAVY, pt=0.9)

    # Arrow 2 -> 3
    add_arrow_block(s, 122.6, 32.8, 5.8, 6.0, fill_c=TEAL)

    # --- STATION 3 (Right, x=130..177): Defensible Engineering Sign-Off ---
    add_rect(s, 130.0, 11.0, 47.0, 49.5, fill_c=TEAL_BG, line_c=TEAL, line_pt=0.95)
    add_text(s, 130.6, 12.3, 45.8, 5.0, [("3. Certified Engineering Sign-Off", 7.3, True, TEAL)], align=PP_ALIGN.CENTER)

    # Outcome card A: Certified Ranking Shortlist
    add_rect(s, 132.2, 18.4, 42.6, 19.0, fill_c=WHITE, line_c=TEAL, line_pt=0.8)
    add_text(s, 133.2, 19.0, 40.6, 17.8, [
        ("Certified Model Shortlist (15 RGB)", 6.3, True, NAVY),
        ("• 164/164 ecosystem · 132× at 10k", 5.5, False, INK),
        ("• 3,988 deletion κ* queries closed", 5.5, False, INK),
        ("• 24/24 real & 50/50 synth. 0% gap", 5.5, False, TEAL),
    ], valign=MSO_ANCHOR.MIDDLE, pad_mm=0.15)

    # Outcome card B: Closed-Loop Mission Dispatch
    add_rect(s, 132.2, 39.4, 42.6, 19.2, fill_c=WHITE, line_c=NAVY, line_pt=0.8)
    add_text(s, 132.9, 39.6, 41.2, 18.8, [
        ("Active & Multi-Robot Verification", 6.2, True, NAVY),
        ("• 4.0–4.2× fewer G3/G4 audits vs Random", 4.9, False, INK),
        ("  (Minimax, 90% joint cert., ε=.01)", 4.7, False, SLATE),
        ("• 32.9–38.8% sim. mission cost saved", 5.2, False, INK),
        ("• 0 false certs in 990.4M state checks", 5.2, True, TEAL),
    ], valign=MSO_ANCHOR.MIDDLE, pad_mm=0.10)

    # Bottom closed-loop feedback rail (Station 3 -> Station 1)
    add_line_arrow(s, 153.5, 60.5, 153.5, 66.8, color=VERMIL, pt=1.1, dash=True, end_arrow=False)
    add_line_arrow(s, 153.5, 66.8, 28.5, 66.8, color=VERMIL, pt=1.1, dash=True, end_arrow=False)
    add_line_arrow(s, 28.5, 66.8, 28.5, 60.7, color=VERMIL, pt=1.1, dash=True, end_arrow=True)
    add_rect(s, 41.0, 63.6, 98.0, 5.8, fill_c=WHITE, line_c=VERMIL, line_pt=0.75)
    add_text(s, 42.0, 63.9, 96.0, 5.2, [
        ("Closed-loop verification feedback: new observation refines release ledger & prunes worlds", 5.8, True, VERMIL)
    ], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, pad_mm=0.1)

    out_pptx = os.path.join(OUT_DIR, "graphical_abstract.pptx")
    prs.save(out_pptx)
    print("Built", out_pptx)
    return out_pptx


# ==============================================================================
# 2. FIG. 1: Blender 3D Tunnel Cutaway + Editable PPTX Ledger (180 x 68 mm)
# Anchor: Fig. 1 Option A (cvpr25-0026_fig1 perspective + frustums + leaders)
# ==============================================================================
def build_fig1():
    prs, s = new_deck(180.0, 68.0)

    # Panel headers
    add_text(s, 2.0, 1.0, 108.0, 5.0, [("(a)  Physical acquisition hypothesis (3D cutaway illustration)", 8.0, True, NAVY)])
    add_text(s, 113.0, 1.0, 65.0, 5.0, [("(b)  Release ledger & open identity", 8.0, True, NAVY)])

    # (a) Blender 3D render on left (107 x 60.5 mm)
    px, py, pw, ph = 2.5, 6.2, 106.5, 60.0
    s.shapes.add_picture(BLENDER_PRINT, Mm(px), Mm(py), width=Mm(pw), height=Mm(ph))
    add_rect(s, px, py, pw, ph, fill_c=None, line_c=SLATE, line_pt=0.7, rounded=False)

    # Crisp editable PPTX callout badges over quiet regions of the Blender cutaway
    # 1. Suspended-rail 1-D track badge (top-left)
    add_rect(s, 4.2, 8.0, 44.5, 9.2, fill_c=WHITE, line_c=NAVY, line_pt=0.75)
    add_text(s, 4.8, 8.3, 43.3, 8.6, [
        ("Suspended-Rail Platform (1-D track)", 6.4, True, NAVY),
        ("t₁ → t₂ repeated viewpoints · 0/1,846 LiDAR", 5.6, False, INK),
    ], valign=MSO_ANCHOR.MIDDLE, pad_mm=0.2)
    add_line_arrow(s, 35.0, 17.2, 36.2, 21.8, color=NAVY, pt=0.9)

    # 2. Pose t1 / t2 mini-tags
    add_rect(s, 26.8, 22.8, 6.8, 4.2, fill_c=NAVY, line_c=WHITE, line_pt=0.5)
    add_text(s, 26.8, 22.9, 6.8, 4.0, [("t₁", 6.6, True, WHITE)], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, pad_mm=0.0)
    add_rect(s, 49.0, 23.0, 6.8, 4.2, fill_c=NAVY_MID, line_c=WHITE, line_pt=0.5)
    add_text(s, 49.0, 23.1, 6.8, 4.0, [("t₂", 6.6, True, WHITE)], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, pad_mm=0.0)

    # 3. Target asset badge (middle-left below conveyor/rail)
    add_rect(s, 4.2, 37.0, 34.5, 9.2, fill_c=WHITE, line_c=VERMIL, line_pt=0.8)
    add_text(s, 4.8, 37.3, 33.3, 8.6, [
        ("Single Physical Asset", 6.5, True, VERMIL),
        ("Hydrant cabinet · same background", 5.9, False, INK),
    ], valign=MSO_ANCHOR.MIDDLE, pad_mm=0.2)
    add_line_arrow(s, 38.7, 41.6, 46.2, 41.2, color=VERMIL, pt=0.95)

    # 4. Wheeled inspector badge (bottom-left/center)
    add_rect(s, 4.2, 54.6, 48.0, 9.8, fill_c=WHITE, line_c=TEAL, line_pt=0.8)
    add_text(s, 4.8, 54.9, 46.8, 9.2, [
        ("Wheeled Mobile Inspector (Floor)", 6.5, True, TEAL),
        ("360° LiDAR turret · 1,027/1,388 LiDAR units", 6.0, False, INK),
    ], valign=MSO_ANCHOR.MIDDLE, pad_mm=0.2)
    add_line_arrow(s, 52.2, 58.6, 71.0, 56.4, color=TEAL, pt=0.95)

    # 5. Overlapping frustums tag (top-right inside cutaway)
    add_rect(s, 64.5, 16.5, 42.5, 8.8, fill_c=OCHRE_BG, line_c=OCHRE, line_pt=0.75)
    add_text(s, 65.1, 16.8, 41.3, 8.2, [
        ("Overlapping Sight Frustums", 6.4, True, OCHRE),
        ("134/149 (89.9%) S2 test units on Rail", 5.7, False, INK),
    ], valign=MSO_ANCHOR.MIDDLE, pad_mm=0.2)
    add_line_arrow(s, 64.5, 22.8, 53.5, 31.5, color=OCHRE, pt=0.85, dash=True)

    # --- (b) Editable Release Ledger & Open Crosswalk (x=113..178) ---
    add_rect(s, 113.0, 6.2, 64.5, 60.0, fill_c=SLATE_BG, line_c=BORDER, line_pt=0.75)

    # Two distinct release records observed in the InspecSafe-V1 split ledger
    add_rect(s, 115.2, 8.6, 57.6, 12.6, fill_c=WHITE, line_c=NAVY, line_pt=0.85)
    add_text(s, 116.4, 9.1, 55.2, 11.6, [
        [("Train Unit ", 6.7, True, NAVY), ("#002059", 6.7, True, INK), ("  (Normal · 4 views)", 6.0, False, SLATE)],
        ("Observed train record · SuspendedRail · no LiDAR", 5.6, False, INK),
        ("Byte-distinct record · independent train release ID", 5.5, False, SLATE),
    ], valign=MSO_ANCHOR.MIDDLE, pad_mm=0.2)

    add_rect(s, 115.2, 24.2, 57.6, 12.6, fill_c=WHITE, line_c=VERMIL, line_pt=0.85)
    add_text(s, 116.4, 24.7, 55.2, 11.6, [
        [("Test Unit ", 6.7, True, VERMIL), ("#000489", 6.7, True, INK), ("  (Normal · 4 views)", 6.0, False, SLATE)],
        ("Observed test record · cos = 0.9975, dHash = 1", 5.6, False, INK),
        ("Independent test ID · unverified physical site", 5.5, False, SLATE),
    ], valign=MSO_ANCHOR.MIDDLE, pad_mm=0.2)

    # Dashed cross-panel arrows linking proposed hypothesis (a) to observed ledger records (b)
    add_line_arrow(s, 109.0, 14.9, 115.0, 14.9, color=NAVY, pt=1.0, dash=True)
    add_line_arrow(s, 109.0, 30.5, 115.0, 30.5, color=VERMIL, pt=1.0, dash=True)

    # Clean non-crossing right-margin elbow from Train (#002059) + straight drop from Test (#000489) to '?' diamond
    add_line_arrow(s, 172.8, 14.9, 175.6, 14.9, color=OCHRE, pt=0.95, dash=True, end_arrow=False)
    add_line_arrow(s, 175.6, 14.9, 175.6, 42.8, color=OCHRE, pt=0.95, dash=True, end_arrow=False)
    add_line_arrow(s, 175.6, 42.8, 147.4, 42.8, color=OCHRE, pt=0.95, dash=True, end_arrow=False)
    add_line_arrow(s, 144.0, 36.8, 144.0, 39.8, color=OCHRE, pt=0.95, dash=True, end_arrow=False)
    add_line_arrow(s, 144.0, 45.8, 144.0, 48.8, color=OCHRE, pt=0.95, dash=True, end_arrow=True)
    add_diamond(s, 144.0, 42.8, 6.2, fill_c=OCHRE_BG, line_c=OCHRE, line_pt=1.1, text="?")

    add_rect(s, 115.2, 49.0, 57.6, 15.2, fill_c=OCHRE_BG, line_c=OCHRE, line_pt=0.85, dash=True)
    add_text(s, 116.4, 49.5, 55.2, 14.2, [
        ("Open Physical-Asset Crosswalk", 6.6, True, OCHRE),
        ("Release omits verified physical-site key:", 5.8, False, INK),
        ("• Same-site? → split leakage (NOT_EVALUABLE)", 5.7, False, VERMIL),
        ("• Unequal views (4 vs. 1) shift frame prevalence", 5.7, False, NAVY),
    ], valign=MSO_ANCHOR.MIDDLE, pad_mm=0.2)

    out_pptx = os.path.join(OUT_DIR, "fig1_scenario.pptx")
    prs.save(out_pptx)
    print("Built", out_pptx)
    return out_pptx


# ==============================================================================
# 3. FIG. 2: 5-Layer PROV-O Information Model + 3-Backend Projection (180 x 72 mm)
# Anchor: Fig. 2 Option A (nsdi23-047_fig4 layer stack + aligned backend branches)
# ==============================================================================
def build_fig2():
    prs, s = new_deck(180.0, 72.0)

    add_text(s, 2.0, 1.0, 84.0, 5.0, [("(a)  5-layer industrial provenance & audit information model", 8.0, True, NAVY)])
    add_text(s, 90.0, 1.0, 88.0, 5.0, [("(b)  Multi-backend projection & three-valued parity", 8.0, True, NAVY)])

    # --- (a) Five Provenance Layers (x=2.5..85.5) ---
    add_rect(s, 2.5, 6.4, 83.0, 63.4, fill_c=SLATE_BG, line_c=BORDER, line_pt=0.75)

    layers = [
        ("L1  Physical Facility Asset",         "prov:Entity · tunnel fixture, conveyor, part, blade",  OCHRE,  OCHRE_BG, True),
        ("L2  Mission, Platform & Sensor",      "prov:Activity · SuspendedRail / Wheeled; LiDAR/IR",    SLATE,  WHITE,    False),
        ("L3  Multi-View Evidence Capture",     "prov:Entity · views, multiplicity m_u (ledger digests)", NAVY,   WHITE,    False),
        ("L4  Benchmark Release Split Ledger",  "prov:Collection · train/test units, labels, digests",  NAVY,   NAVY_BG,  False),
        ("L5  Evaluation & Sign-Off Contract",  "Contract · claim scope, U/F measure, prerequisite",    TEAL,   TEAL_BG,  False),
    ]
    edge_labels = [
        ("open asset/site crosswalk (?)", OCHRE, True),
        ("prov:wasGeneratedBy",           SLATE, False),
        ("prov:hadMember / wasDerivedFrom", NAVY, False),
        ("prov:used (snapshot bound)",    TEAL,  False),
    ]

    ly0 = 8.4
    lh = 9.0
    lgap = 3.6
    for i, (lt, ld, lc, lbg, is_open) in enumerate(layers):
        yy = ly0 + i * (lh + lgap)
        add_rect(s, 5.0, yy, 78.0, lh, fill_c=lbg, line_c=lc, line_pt=0.95, dash=is_open)
        add_rect(s, 5.0, yy, 2.2, lh, fill_c=lc, line_c=lc, line_pt=0.2, rounded=False)
        add_text(s, 8.2, yy + 0.4, 73.5, lh - 0.8, [
            (lt, 6.9, True, lc),
            (ld, 6.0, False, INK),
        ], valign=MSO_ANCHOR.MIDDLE, pad_mm=0.15)

        if i < 4:
            elab, ecol, is_d = edge_labels[i]
            y_from = yy + lh
            y_to = yy + lh + lgap
            add_line_arrow(s, 22.0, y_from, 22.0, y_to, color=ecol, pt=0.95, dash=is_d)
            if i == 0:
                add_diamond(s, 22.0, 0.5*(y_from + y_to), 3.6, fill_c=WHITE, line_c=OCHRE, line_pt=0.9, text="?")
            add_text(s, 26.0, y_from - 0.2, 54.0, lgap + 0.4, [(elab, 5.9, True if is_d else False, ecol, True)],
                     valign=MSO_ANCHOR.MIDDLE, pad_mm=0.1)

    # Connector from (a) Snapshot/Contract -> (b) Shared Snapshot Rail
    add_line_arrow(s, 85.5, 38.0, 90.0, 38.0, color=NAVY, pt=1.3)

    # --- (b) Shared Projection Bar + 3 Parallel Implementation Branches + Common Verdict Rail ---
    add_rect(s, 90.2, 6.4, 87.3, 63.4, fill_c=WHITE, line_c=BORDER, line_pt=0.75)

    # Shared Snapshot Projection Tier
    add_rect(s, 93.0, 8.4, 81.8, 8.6, fill_c=NAVY, line_c=NAVY, line_pt=0.8)
    add_text(s, 93.6, 8.8, 80.6, 7.8, [
        ("Common Release Snapshot Facts (Digest-Sealed Input)", 6.9, True, WHITE),
        ("Same units, views, splits, sensor headers & contract predicates projected to 3 backends", 5.3, False, NAVY_BG),
    ], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, pad_mm=0.1)

    # 3 Parallel Backend Branches
    branches = [
        ("W3C RDF / SHACL",   "RDFLib 7.6 + pySHACL",
         ["• 589-triple shapes", "• Core + SPARQL", "• Violation → U", "• Warning → NE"],
         "InspecSafe:\n15.67 s · 114 MiB", VERMIL, VERMIL_BG),
        ("SQLite + SQL",      "Relational Replay",
         ["• Normalized views", "• 2,204 SQL checks", "• 195 replay bundles", "• 6-field witness"],
         "InspecSafe:\n1.34 s · 29 MiB",   OCHRE,  OCHRE_BG),
        ("C++20 PACE",        "Compiled Native",
         ["• O(1) hash indices", "• Exact rational math", "• Incremental IVM", "• Up to 10⁶ units"],
         "InspecSafe:\n0.126 s · 20 MiB",  NAVY,   NAVY_BG),
    ]
    bw = 25.6
    bgap = 2.5
    bx0 = 93.0
    by = 21.6
    bh = 26.2
    for i, (bt, bsub, bbody_list, bperf, bc, bbg) in enumerate(branches):
        xx = bx0 + i * (bw + bgap)
        cx = xx + bw / 2.0
        # Top stub from shared tier
        add_line_arrow(s, cx, 17.0, cx, by, color=bc, pt=1.0)
        # Branch card
        add_rect(s, xx, by, bw, bh, fill_c=bbg, line_c=bc, line_pt=0.9)
        add_rect(s, xx, by, bw, 7.6, fill_c=bc, line_c=bc, line_pt=0.5)
        add_text(s, xx + 0.4, by + 0.3, bw - 0.8, 7.0, [
            (bt, 6.5, True, WHITE),
            (bsub, 5.4, False, WHITE),
        ], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, pad_mm=0.1)
        add_text(s, xx + 1.2, by + 8.1, bw - 2.0, 11.4,
                 [(ln, 5.5, False, INK) for ln in bbody_list],
                 align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE, pad_mm=0.1)
        add_rect(s, xx + 1.4, by + 20.0, bw - 2.8, 5.1, fill_c=WHITE, line_c=bc, line_pt=0.55)
        add_text(s, xx + 1.6, by + 20.1, bw - 3.2, 4.9, [(bperf, 5.4, True, bc)],
                 align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, pad_mm=0.05)
        # Bottom arrow into Common Verdict Rail
        add_line_arrow(s, cx, by + bh, cx, 52.0, color=bc, pt=1.0)

    # Common Three-Valued Verdict Rail
    add_rect(s, 93.0, 52.0, 81.8, 16.0, fill_c=SLATE_BG, line_c=NAVY, line_pt=0.95)
    add_text(s, 94.0, 52.4, 79.8, 3.8, [("Unified Per-Claim Three-Valued Verdict Semantics", 6.6, True, NAVY)], align=PP_ALIGN.CENTER)

    verdicts = [
        ("SUPPORTED",     "No Violation/Warning", TEAL,   TEAL_BG),
        ("UNSUPPORTED",   "SHACL Violation / Witness", VERMIL, VERMIL_BG),
        ("NOT_EVALUABLE", "Warning / Missing Link", OCHRE,  OCHRE_BG),
    ]
    vw = 25.4
    for i, (vn, vd, vc, vbg) in enumerate(verdicts):
        vx = 94.4 + i * (vw + 1.4)
        add_rect(s, vx, 56.5, vw, 6.0, fill_c=vbg, line_c=vc, line_pt=0.8)
        add_text(s, vx + 0.3, 56.6, vw - 0.6, 5.8, [
            (vn, 5.9, True, vc),
            (vd, 5.0, False, INK),
        ], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, pad_mm=0.05)

    add_text(s, 93.4, 63.3, 81.0, 4.0, [
        ("Parity: 164/164 real & 108/108 synthetic 3-backend verdicts | 355/355 Py/SQL/Delta 6-field", 5.1, True, TEAL)
    ], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, pad_mm=0.05)

    out_pptx = os.path.join(OUT_DIR, "fig2_information_model.pptx")
    prs.save(out_pptx)
    print("Built", out_pptx)
    return out_pptx


# ==============================================================================
# 4. FIG. 3: Four-Stage Verify->Quantify->Repair->Act Trace + Feedback Rail (180 x 58 mm)
# Anchor: Fig. 3 Option B (asplos25-131_fig2 + cvpr:pipeline-4stage)
# ==============================================================================
def build_fig3():
    prs, s = new_deck(180.0, 63.0)

    # Top context ribbon
    add_text(s, 2.5, 1.0, 175.0, 4.8, [
        [("Executable Sign-Off Trace: ", 7.4, True, NAVY),
         ("InspecSafe-V1 (S3 · 383 suspects) · Balanced Accuracy comparison: ", 6.8, False, INK),
         ("MV-AttnMIL-R50 (bag) vs. ResNet-18-Frozen-LP (frame)", 6.8, True, TEAL)]
    ], align=PP_ALIGN.CENTER)

    # 4 Horizontal Stage Columns (cvpr:pipeline-4stage geometry)
    sw = 40.8
    sgap = 4.0
    sx0 = 2.4
    sy = 6.6
    sh = 35.4

    stage_specs = [
        ("Stage 1 · VERIFY",   "Audit Contract & Measure", NAVY,   NAVY_BG,
         [("Input: Release ledger + site map", 5.8, False, INK),
          ("Action: Check physical split key", 5.8, False, INK),
          ("& bind unit-level BA measure U", 5.8, False, INK)],
         "Verdict: NOT_EVALUABLE",
         "Missing verified site crosswalk\n(383 S3 units disputed)", OCHRE, OCHRE_BG),

        ("Stage 2 · QUANTIFY", "Certain-Answer Minimax",   TEAL,   TEAL_BG,
         [("Input: Frozen 5-seed predictions", 5.8, False, INK),
          ("Action: Exact rational minimax", 5.8, False, INK),
          [("over 2", 5.8, False, INK), ("383", 4.6, False, INK, False, True), (" admissible worlds", 5.8, False, INK)]],
         "First reversal: κ* = 3",
         "Initial exact BA interval:\n[−2,904/60,635, 33,973/775,590]", NAVY, WHITE),

        ("Stage 3 · REPAIR",   "Shared Margin Cover",      PLUM,   PLUM_BG,
         [("Input: Unresolved margin > 0", 5.8, False, INK),
          ("Action: Solve exact margin-cover", 5.8, False, INK),
          ("for minimal clean-lock plan", 5.8, False, INK)],
         "Proposed: 113 clean locks",
         "Conditional positive BA margin\n≥ 51/653,720 if all 113 clean", PLUM, WHITE),

        ("Stage 4 · ACT",      "VoI Active Verification",  VERMIL, VERMIL_BG,
         [("Input: 113 proposed clean locks", 5.8, False, INK),
          ("Action: Select highest-VoI unit", 5.8, False, INK),
          ("for targeted field verification", 5.8, False, INK)],
         "Query unit #002314",
         "coal_conveyor-Level02-\nSuspendedRail-002314", VERMIL, WHITE),
    ]

    for i, (hdr, sub, col, bg, op_lines, rec_hdr, rec_body, rcol, rbg) in enumerate(stage_specs):
        xx = sx0 + i * (sw + sgap)
        # Outer stage band
        add_rect(s, xx, sy, sw, sh, fill_c=bg, line_c=col, line_pt=1.0)
        # Stage title header bar
        add_rect(s, xx, sy, sw, 8.4, fill_c=col, line_c=col, line_pt=0.5)
        add_text(s, xx + 0.5, sy + 0.3, sw - 1.0, 7.8, [
            (hdr, 6.9, True, WHITE),
            (sub, 5.6, False, WHITE),
        ], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, pad_mm=0.1)
        # Operation details
        add_text(s, xx + 1.2, sy + 9.2, sw - 2.4, 11.4, op_lines, valign=MSO_ANCHOR.MIDDLE, pad_mm=0.15)
        # Concrete trace receipt card inside bottom of stage
        add_rect(s, xx + 1.5, sy + 21.2, sw - 3.0, 12.8, fill_c=rbg, line_c=rcol, line_pt=0.8)
        add_text(s, xx + 2.0, sy + 21.6, sw - 4.0, 12.0, [
            (rec_hdr, 6.2, True, rcol),
            (rec_body, 5.5, False, INK),
        ], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, pad_mm=0.1)

        # Forward arrow to next stage
        if i < 3:
            add_arrow_block(s, xx + sw + 0.6, sy + 15.0, sgap - 1.2, 4.8, fill_c=NAVY)

    # External bottom feedback rail (Stage 4 ACT -> Stage 1 VERIFY & Stage 2 QUANTIFY)
    y_rail = 54.4
    x_act = sx0 + 3 * (sw + sgap) + sw / 2.0
    x_ver = sx0 + sw / 2.0
    x_qnt = sx0 + 1 * (sw + sgap) + sw / 2.0

    # Down from Stage 4 -> Left across bottom -> Up into Stage 1 & Stage 2 with crisp visible shafts
    add_line_arrow(s, x_act, sy + sh, x_act, y_rail, color=VERMIL, pt=1.2, dash=False, end_arrow=False)
    add_line_arrow(s, x_act, y_rail, x_ver, y_rail, color=VERMIL, pt=1.2, dash=False, end_arrow=False)
    add_line_arrow(s, x_ver, y_rail, x_ver, sy + sh + 0.2, color=VERMIL, pt=1.2, dash=False, end_arrow=True)
    add_line_arrow(s, x_qnt, 48.2, x_qnt, sy + sh + 0.2, color=TEAL, pt=1.1, dash=True, end_arrow=True)

    # Feedback payload box cleanly centered on bottom rail with generous breathing room
    add_rect(s, 29.0, 48.2, 128.0, 11.8, fill_c=WHITE, line_c=VERMIL, line_pt=0.95)
    add_text(s, 29.8, 48.6, 126.4, 11.0, [
        [("Simulated same-site observation → ", 6.1, True, VERMIL),
         ("UNSUPPORTED conflict witness (incremental IVM replay)", 6.1, True, INK)],
        [("Refutes 1 proposed lock · shrinks admissible worlds ", 5.3, False, INK),
         ("2", 5.3, True, NAVY), ("383", 4.3, True, NAVY, False, True),
         (" → 2", 5.3, True, NAVY), ("382", 4.3, True, NAVY, False, True),
         (" · tightens upper BA bound ", 5.3, False, INK),
         ("33,973/775,590 → 8,039/193,125", 5.3, True, TEAL),
         (" (still straddles 0)", 5.2, False, SLATE)],
    ], align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, pad_mm=0.1)

    out_pptx = os.path.join(OUT_DIR, "fig3_pace_calculus.pptx")
    prs.save(out_pptx)
    print("Built", out_pptx)
    return out_pptx


def convert_all(pptx_files):
    # Convert all PPTX -> PDF cleanly via LibreOffice soffice headless
    soffice = shutil.which("soffice") or "soffice"
    pdftoppm = shutil.which("pdftoppm") or "pdftoppm"
    cmd = [soffice, "--headless", "--convert-to", "pdf", "--outdir", OUT_DIR] + pptx_files
    subprocess.run(cmd, check=True)
    for p in pptx_files:
        stem = os.path.splitext(os.path.basename(p))[0]
        pdf_p = os.path.join(OUT_DIR, f"{stem}.pdf")
        png_prefix = os.path.join(OUT_DIR, f"{stem}_preview")
        dpi = "353" if stem == "graphical_abstract" else "240"
        subprocess.run([pdftoppm, "-png", "-r", dpi, "-singlefile", pdf_p, png_prefix], check=True)
        # For graphical_abstract, also copy the high-res >=2500x1000 PNG to graphical_abstract.png
        if stem == "graphical_abstract":
            im = Image.open(png_prefix + ".png")
            im.save(os.path.join(OUT_DIR, "graphical_abstract.png"))
            print(f"Graphical Abstract PNG: {im.size[0]}x{im.size[1]} px")
        print(f"Converted {stem}.pdf & preview PNG")


if __name__ == "__main__":
    prepare_blender_print()
    files = [build_ga(), build_fig1(), build_fig2(), build_fig3()]
    convert_all(files)
    print("ALL 4 NATIVE EDITABLE PPTX FIGURES BUILT & CONVERTED!")
