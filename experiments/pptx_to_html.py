"""Minimal PPTX -> HTML renderer for the shapes build_deck.py uses (text boxes, rectangles,
ovals, arrows, pictures, tables). Used to preview the deck and print it to PDF with Chrome.
Usage: python3 pptx_to_html.py deck.pptx out_dir
"""
import os, sys, html, base64
from pptx import Presentation
from pptx.util import Emu
from pptx.enum.shapes import MSO_SHAPE_TYPE, MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
prs = Presentation(src)
PX = 100 / 914400  # 100 px per inch
SW, SH = prs.slide_width * PX, prs.slide_height * PX
FONTS = {"Georgia": "Georgia, serif", "Calibri": "Calibri, Carlito, 'Helvetica Neue', Arial, sans-serif"}


def col(fill):
    try:
        if fill.type is not None and fill.type == 1:
            return "#" + str(fill.fore_color.rgb)
    except Exception:
        pass
    return None


def text_html(tf):
    parts = []
    for p in tf.paragraphs:
        al = {PP_ALIGN.CENTER: "center", PP_ALIGN.RIGHT: "right"}.get(p.alignment, "left")
        sa = p.space_after.pt if p.space_after is not None else 0
        runs = []
        for r in p.runs:
            f = r.font
            st = [f"font-family:{FONTS.get(f.name, f.name)}", f"font-size:{f.size.pt * 100 / 72:.2f}px"]
            if f.bold: st.append("font-weight:700")
            if f.italic: st.append("font-style:italic")
            try: st.append(f"color:#{f.color.rgb}")
            except Exception: pass
            runs.append(f'<span style="{";".join(st)}">{html.escape(r.text)}</span>')
        parts.append(f'<p style="margin:0 0 {sa * 100 / 72:.1f}px 0;text-align:{al};line-height:1.2">{"".join(runs) or "&nbsp;"}</p>')
    return "".join(parts)


pages = []
for si, slide in enumerate(prs.slides, 1):
    els = []
    for sh in slide.shapes:
        x, y, w, h = sh.left * PX, sh.top * PX, sh.width * PX, sh.height * PX
        pos = f"position:absolute;left:{x:.2f}px;top:{y:.2f}px;width:{w:.2f}px;height:{h:.2f}px;box-sizing:border-box"
        if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
            b64 = base64.b64encode(sh.image.blob).decode()
            els.append(f'<img style="{pos}" src="data:image/{sh.image.ext};base64,{b64}">')
        elif sh.has_table if hasattr(sh, "has_table") else False:
            t = sh.table; rows = []
            for r in t.rows:
                cells = []
                for c in r.cells:
                    bg = col(c.fill) or "transparent"
                    cells.append(f'<td style="background:{bg};padding:4px 8px;border:1px solid #DCE5F2">{text_html(c.text_frame)}</td>')
                rows.append("<tr>" + "".join(cells) + "</tr>")
            els.append(f'<table style="{pos};border-collapse:collapse">{"".join(rows)}</table>')
        elif sh.shape_type == MSO_SHAPE_TYPE.AUTO_SHAPE:
            st = [pos]
            fc = col(sh.fill); st.append(f"background:{fc}" if fc else "background:transparent")
            try:
                if sh.line.fill.type == 1:
                    st.append(f"border:{max(sh.line.width.pt * 100 / 72, 1):.1f}px solid #{sh.line.color.rgb}")
            except Exception:
                pass
            ast = sh.auto_shape_type
            if ast == MSO_SHAPE.OVAL: st.append("border-radius:50%")
            if ast == MSO_SHAPE.ROUNDED_RECTANGLE: st.append(f"border-radius:{min(w, h) * sh.adjustments[0]:.1f}px")
            if ast == MSO_SHAPE.RIGHT_ARROW: st.append("clip-path:polygon(0 25%,60% 25%,60% 0,100% 50%,60% 100%,60% 75%,0 75%)")
            els.append(f'<div style="{";".join(st)}"></div>')
            if sh.has_text_frame and sh.text_frame.text.strip():
                els.append(f'<div style="{pos};display:flex;flex-direction:column;justify-content:center">{text_html(sh.text_frame)}</div>')
        elif sh.has_text_frame:
            tf = sh.text_frame
            jc = {MSO_ANCHOR.MIDDLE: "center", MSO_ANCHOR.BOTTOM: "flex-end"}.get(tf.vertical_anchor, "flex-start")
            els.append(f'<div style="{pos};padding:2px;display:flex;flex-direction:column;justify-content:{jc}">{text_html(tf)}</div>')
    pages.append(f'<section class="s" id="s{si}">{"".join(els)}</section>')

doc = f"""<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: {SW}px {SH}px; margin: 0 }}
html,body {{ margin:0; background:#fff }}
.s {{ position:relative; width:{SW}px; height:{SH}px; overflow:hidden; background:#fff; page-break-after:always; break-after:page }}
</style></head><body>{"".join(pages)}</body></html>"""
open(os.path.join(out, "deck.html"), "w").write(doc)
print("slides", len(pages))
