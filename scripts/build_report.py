"""Build report/final_report.pdf from report/final_report.md.

Layout: cover page (logos, title, team, supervisor), detailed table of contents with page numbers,
list of figures and tables, then the report body. Page numbers are stamped on every page but the
cover.

Needs pandoc, Playwright with Chromium (Node.js `playwright` package), pypdf and reportlab.
Logos: put the official files at report/assets/logo_um5.png and report/assets/logo_ensias.png
(PNG or JPG). Without them the cover shows labelled empty frames.

Usage: python scripts/build_report.py
"""
import html
import io
import json
import os
import re
import subprocess
import sys
import tempfile

from pypdf import PdfReader, PdfWriter
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORT = os.path.join(ROOT, "report")
SRC = os.path.join(REPORT, "final_report.md")
OUT = os.path.join(REPORT, "final_report.pdf")
ASSETS = os.path.join(REPORT, "assets")

TITLE = "GPU Acceleration of a Diabetic Retinopathy Classification Pipeline"
SUBTITLE = "Profiling, redesign and GPU acceleration of a fundus-image classification pipeline"
TEAM = ["Lina Rahouti", "Ghita Touil", "Inès Maach", "Fatima Zahra Bensaid"]
SUPERVISOR = "Pr Noureddine Kerzazi"
DATE = "Décembre 2026"

FONTS = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
         'family=Inter:wght@400;600;700&family=Space+Grotesk:wght@500;700&display=swap">')

CSS = """
@page { size: A4; margin: 18mm 17mm 20mm 17mm; }
html, body { margin: 0; padding: 0; }
body { font-family: 'Inter', Arial, sans-serif; font-size: 10.2pt; line-height: 1.5; color: #14213D;
       font-variant-ligatures: none; }
h1, h2, h3 { font-family: 'Space Grotesk', Arial, sans-serif; break-after: avoid; }
h2 { font-size: 15pt; color: #14213D; border-bottom: 2.5px solid #1F4E79; padding-bottom: 4px;
     margin: 26px 0 10px; }
h2.newpage { break-before: page; margin-top: 0; }
h3 { font-size: 11.8pt; color: #1F4E79; margin: 18px 0 6px; }
p { margin: 6px 0; }
li { margin: 2px 0; }
table { border-collapse: collapse; font-size: 8.7pt; margin: 10px 0; width: 100%; break-inside: avoid; }
th, td { border: 1px solid #CFC9BD; padding: 3px 6px; vertical-align: top; }
th { background: #E9EEF5; text-align: left; }
tr:nth-child(even) td { background: #FAF9F6; }
img { max-width: 100%; display: block; margin: 10px auto 4px; }
p:has(> img) { break-inside: avoid; break-after: avoid; }
p.caption { font-size: 9pt; color: #4A5568; text-align: center; margin: 2px 0 12px; }
code { font-size: 8.8pt; background: #F1EEE8; padding: 0 3px; border-radius: 3px; }
strong { color: #14213D; }

/* cover */
.cover { height: 257mm; display: flex; flex-direction: column; align-items: center; text-align: center; }
.logos { width: 100%; display: flex; justify-content: space-between; align-items: center; height: 34mm; }
.logos img { max-height: 32mm; max-width: 60mm; margin: 0; object-fit: contain; }
.logo-slot { width: 55mm; height: 30mm; border: 1.5px dashed #9AA5B8; color: #6B7280; font-size: 9pt;
             display: flex; align-items: center; justify-content: center; }
.inst { margin-top: 8mm; font-size: 11.5pt; line-height: 1.5; color: #1F4E79; font-weight: 600; }
.inst .sub { font-weight: 400; color: #4A5568; font-size: 10.5pt; }
.rule { width: 60%; border-top: 2px solid #1F4E79; margin: 14mm 0 10mm; }
.kind { font-family: 'Space Grotesk', Arial, sans-serif; font-size: 13pt; letter-spacing: .14em;
        text-transform: uppercase; color: #B4531A; font-weight: 700; }
.title { font-family: 'Space Grotesk', Arial, sans-serif; font-size: 25pt; line-height: 1.2; font-weight: 700;
         color: #14213D; margin: 6mm 8mm 0; }
.subtitle { font-size: 12pt; color: #4A5568; margin: 6mm 12mm 0; font-style: italic; }
.people { margin-top: auto; width: 100%; display: flex; justify-content: space-between; text-align: left;
          font-size: 11pt; line-height: 1.6; }
.people .label { font-weight: 700; color: #1F4E79; margin-bottom: 2mm; }
.date { margin-top: 12mm; color: #4A5568; font-size: 10.5pt; }

/* front matter */
.front h2 { break-before: auto; }
.toc { font-size: 10.2pt; }
.toc .l2 { display: flex; font-weight: 700; margin: 9px 0 3px; }
.toc .l3 { display: flex; margin: 2px 0 2px 7mm; color: #2D3748; }
.toc .t { flex: none; max-width: 85%; }
.toc .dots { flex: 1; border-bottom: 1px dotted #9AA5B8; margin: 0 4px 4px; }
.toc .n { flex: none; min-width: 6mm; text-align: right; }
.lists { break-before: page; }
"""


def run_pandoc(md):
    return subprocess.run(["pandoc", "-f", "gfm", "-t", "html5"], input=md, capture_output=True,
                          text=True, check=True).stdout


def strip_tags(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def norm(s):
    return re.sub(r"[^0-9a-z]", "", s.lower())


def body_html():
    md = open(SRC, encoding="utf-8").read()
    md = md[md.index("## 1. "):]                         # title and team go on the cover
    frag = run_pandoc(md)
    # figure captions (a paragraph in italics starting with "Figure N:") get their own style
    frag = re.sub(r"<p><em>(Figure \d+[a-z]?:.*?)</em></p>", r'<p class="caption"><em>\1</em></p>', frag,
                  flags=re.S)
    frag = re.sub(r"<h2 id=", '<h2 class="newpage" id=', frag)
    heads = [(int(m.group(1)), strip_tags(m.group(3))) for m in
             re.finditer(r'<h([23])[^>]*id="([^"]+)"[^>]*>(.*?)</h\1>', frag, flags=re.S)]
    figs = [strip_tags(m.group(1)) for m in re.finditer(r'<p class="caption"><em>(Figure .*?)</em></p>', frag,
                                                       flags=re.S)]
    tabs = [strip_tags(m.group(1)) for m in re.finditer(r"<strong>(Table \d+[a-z]?:[^<]*)</strong>", frag)]
    return frag, heads, figs, tabs


def short(caption):
    """'Figure 1: Share of each stage ... (light bars...).' -> 'Figure 1: Share of each stage ...'"""
    head, _, rest = caption.partition(":")
    first = re.split(r"(?<=[a-z0-9)])\. | \(", rest.strip() + " ")[0].strip().rstrip(".,")
    return head.strip(), first


def order(label):
    """'Table 3b' -> (3, 'b'), for listing figures and tables in numeric order."""
    m = re.match(r"\w+ (\d+)([a-z]?)", label)
    return (int(m.group(1)), m.group(2)) if m else (999, "")


def cover_html():
    def logo(name, label):
        for ext in ("png", "jpg", "jpeg"):
            p = os.path.join(ASSETS, f"{name}.{ext}")
            if os.path.exists(p):
                return f'<img src="file://{p}" alt="{label}">'
        print(f"warning: {name}.png not found in report/assets/, the cover shows an empty frame", file=sys.stderr)
        return f'<div class="logo-slot">{label}</div>'
    team = "<br>".join(html.escape(n) for n in TEAM)
    return f"""<section class="cover">
<div class="logos">{logo("logo_um5", "Logo UM5")}{logo("logo_ensias", "Logo ENSIAS")}</div>
<div class="inst">Université Mohammed V de Rabat<br>
<span class="sub">École Nationale Supérieure d'Informatique et d'Analyse des Systèmes (ENSIAS)</span></div>
<div class="rule"></div>
<div class="kind">Rapport de projet</div>
<div class="title">{html.escape(TITLE)}</div>
<div class="subtitle">{html.escape(SUBTITLE)}</div>
<div class="people">
<div><div class="label">Réalisé par :</div>{team}</div>
<div style="text-align:right"><div class="label">Encadré par :</div>{html.escape(SUPERVISOR)}</div>
</div>
<div class="date">{DATE}</div>
</section>"""


def front_html(heads, figs, tabs, pages):
    def row(cls, text, key):
        n = pages.get(key, "")
        return (f'<div class="{cls}"><span class="t">{html.escape(text)}</span><span class="dots"></span>'
                f'<span class="n">{n}</span></div>')
    toc = "".join(row("l2" if lvl == 2 else "l3", t, ("h", t)) for lvl, t in heads)
    lf = "".join(row("l3", f"{a}: {b}", ("f", a)) for a, b in sorted((short(c) for c in figs), key=lambda x: order(x[0])))
    lt = "".join(row("l3", f"{a}: {b}", ("t", a)) for a, b in sorted((short(c) for c in tabs), key=lambda x: order(x[0])))
    return f"""<section class="front">
<h2>Table of contents</h2><div class="toc">{toc}</div>
<div class="lists"><h2>List of figures</h2><div class="toc">{lf}</div>
<h2>List of tables</h2><div class="toc">{lt}</div></div>
</section>"""


def page_doc(inner):
    return f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">{FONTS}<style>{CSS}</style></head><body>{inner}</body></html>'


def render(docs):
    """docs: {name: html} -> {name: pdf path}. One browser session for all of them."""
    tmp = tempfile.mkdtemp(prefix="report_")
    jobs = []
    for name, doc in docs.items():
        hp = os.path.join(REPORT, f"_build_{name}.html")      # in report/, so ../results/... paths resolve
        open(hp, "w", encoding="utf-8").write(doc)
        jobs.append({"html": hp, "pdf": os.path.join(tmp, f"{name}.pdf")})
    js = """
const {chromium} = require('playwright');
(async () => {
  const jobs = JSON.parse(process.argv[1]);
  const b = await chromium.launch();
  for (const j of jobs) {
    const p = await b.newPage();
    await p.goto('file://' + j.html, {waitUntil: 'networkidle'});
    await p.evaluate(() => document.fonts.ready);
    await p.pdf({path: j.pdf, format: 'A4', printBackground: true, preferCSSPageSize: true});
    await p.close();
  }
  await b.close();
})();"""
    try:
        subprocess.run(["node", "-e", js, json.dumps(jobs)], check=True)
    finally:
        for j in jobs:
            os.remove(j["html"])
    return {name: j["pdf"] for name, j in zip(docs, jobs)}


def find_pages(pdf, heads, figs, tabs, offset):
    texts = [norm(p.extract_text() or "") for p in PdfReader(pdf).pages]
    pages, start = {}, 0
    def locate(key, needle, start):
        n = norm(needle)
        for i in range(start, len(texts)):
            if n in texts[i]:
                pages[key] = i + 1 + offset
                return i
        print(f"warning: page not found for {needle!r}", file=sys.stderr)
        return start
    for lvl, t in heads:
        start = locate(("h", t), t, start)
    for c in figs:
        locate(("f", short(c)[0]), c[:60], 0)
    for c in tabs:
        locate(("t", short(c)[0]), c[:60], 0)
    return pages


def stamp(reader, first_numbered):
    w = PdfWriter()
    n_total = len(reader.pages)
    for i, page in enumerate(reader.pages):
        if i + 1 >= first_numbered:
            buf = io.BytesIO()
            c = canvas.Canvas(buf, pagesize=A4)
            c.setFont("Helvetica", 8.5)
            c.setFillColorRGB(0.45, 0.48, 0.55)
            c.drawCentredString(A4[0] / 2, 10 * 2.835, f"{i + 1} / {n_total}")
            c.save()
            buf.seek(0)
            page.merge_page(PdfReader(buf).pages[0])
        w.add_page(page)
    return w


def main():
    frag, heads, figs, tabs = body_html()
    first = render({"cover": page_doc(cover_html()), "front": page_doc(front_html(heads, figs, tabs, {})),
                    "body": page_doc(frag)})
    n_cover = len(PdfReader(first["cover"]).pages)
    n_front = len(PdfReader(first["front"]).pages)
    pages = find_pages(first["body"], heads, figs, tabs, offset=n_cover + n_front)
    front = render({"front": page_doc(front_html(heads, figs, tabs, pages))})["front"]
    assert len(PdfReader(front).pages) == n_front, "table of contents changed length between passes"
    merged = PdfWriter()
    for part in (first["cover"], front, first["body"]):
        for page in PdfReader(part).pages:
            merged.add_page(page)
    buf = io.BytesIO()
    merged.write(buf)
    buf.seek(0)
    out = stamp(PdfReader(buf), first_numbered=n_cover + 1)
    out.add_metadata({"/Title": TITLE, "/Author": ", ".join(TEAM)})
    with open(OUT, "wb") as f:
        out.write(f)
    print(f"wrote {os.path.relpath(OUT, ROOT)}: {len(out.pages)} pages "
          f"(cover {n_cover}, contents {n_front}, body {len(PdfReader(first['body']).pages)})")


if __name__ == "__main__":
    main()
