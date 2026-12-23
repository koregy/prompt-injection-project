"""Build the project report as a .docx in the format of the course template.

    python build_report.py <template_unzipped_dir> <figure_dir> <out.docx>

The template package supplies styles, numbering, theme, settings and page setup;
its content, comments, images and personal metadata are dropped. Every number in
CONTENT is copied from README.md and docs/progress.md of the project repository.
"""
import html
import re
import shutil
import sys
import tempfile
import uuid
import zipfile
from pathlib import Path

from content import BLOCKS, TITLE

TPL, FIGS, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
WORK = Path(tempfile.mkdtemp(prefix="report-pkg-")) / "pkg"  # outside the repository
FONT = "HY신명조"  # the course template's font, referenced by its installed (Korean) name; do not translate
TEXT_WIDTH = 9026  # twips: A4 11906 - 1440 - 1440
EMU_PER_IN = 914400

# ---------------------------------------------------------------- runs, paragraphs

def esc(text):
    return html.escape(text, quote=False)


def rpr(bold=False, size=None, sup=False):
    parts = [f'<w:rFonts w:ascii="{FONT}" w:eastAsia="{FONT}" w:hAnsi="{FONT}" w:hint="eastAsia"/>']
    if bold:
        parts.append("<w:b/><w:bCs/>")
    if size:
        parts.append(f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>')
    if sup:
        parts.append('<w:vertAlign w:val="superscript"/>')
    return "<w:rPr>" + "".join(parts) + "</w:rPr>"


def run(text, bold=False, size=None, sup=False):
    return f'<w:r>{rpr(bold, size, sup)}<w:t xml:space="preserve">{esc(text)}</w:t></w:r>'


def runs(markup, size=None, bold_all=False):
    """'**bold**' segments become bold runs."""
    out = []
    for i, seg in enumerate(markup.split("**")):
        if seg:
            out.append(run(seg, bold=bold_all or i % 2 == 1, size=size))
    return "".join(out)


def para(inner, *, jc=None, bold=False, size=None, keep_next=False, num=None, outline=None,
         spacing=None, ind=None):
    ppr = []
    if keep_next:
        ppr.append("<w:keepNext/>")
    if num is not None:
        ppr.append(f'<w:numPr><w:ilvl w:val="0"/><w:numId w:val="{num}"/></w:numPr>')
    if spacing:
        ppr.append(spacing)
    if ind:
        ppr.append(ind)
    if jc:
        ppr.append(f'<w:jc w:val="{jc}"/>')
    if outline is not None:
        ppr.append(f'<w:outlineLvl w:val="{outline}"/>')
    ppr.append(rpr(bold, size))
    return f"<w:p><w:pPr>{''.join(ppr)}</w:pPr>{inner}</w:p>"


def blank():
    return para("")

# ---------------------------------------------------------------- tables

BORDER_TOP_HEAD = '<w:top w:val="thinThickLargeGap" w:sz="24" w:space="0" w:color="auto"/>'
BORDER_BOTTOM_LAST = '<w:bottom w:val="thickThinLargeGap" w:sz="24" w:space="0" w:color="auto"/>'
BORDER_SINGLE = 'w:val="single" w:sz="6" w:space="0" w:color="auto"'


def cell(text, width, *, head, last, align, keep=True):
    borders = []
    if head:
        borders.append(BORDER_TOP_HEAD)
        borders.append(f"<w:bottom {BORDER_SINGLE}/>")
    else:
        borders.append(f"<w:top {BORDER_SINGLE}/>")
        if last:
            borders.append(BORDER_BOTTOM_LAST)
    tcpr = (f'<w:tcPr><w:tcW w:w="{width}" w:type="dxa"/><w:tcBorders>{"".join(borders)}</w:tcBorders>'
            f'<w:vAlign w:val="center"/></w:tcPr>')
    lines = str(text).split("\n")
    paras = []
    for line in lines:
        ppr = (f'<w:pPr>{"<w:keepNext/>" if keep else ""}<w:spacing w:before="20" w:after="20" w:line="240" w:lineRule="auto"/>'
               f'<w:jc w:val="{align}"/>{rpr(head, 18)}</w:pPr>')
        paras.append(f"<w:p>{ppr}{runs(line, size=18, bold_all=head)}</w:p>")
    return f"<w:tc>{tcpr}{''.join(paras)}</w:tc>"


def table(spec):
    widths = spec["widths"]
    total = sum(widths)
    aligns = spec.get("align") or (["left"] + ["center"] * (len(widths) - 1))
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    tblpr = (f'<w:tblPr><w:tblStyle w:val="af1"/><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/>'
             '<w:tblBorders><w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
             '<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
             '<w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
             '<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
             f'<w:insideH {BORDER_SINGLE}/><w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
             '</w:tblBorders><w:tblLayout w:type="fixed"/>'
             '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" '
             'w:noHBand="0" w:noVBand="1"/></w:tblPr>')
    rows = []
    all_rows = [spec["header"]] + spec["rows"]
    n = len(all_rows)
    for r, values in enumerate(all_rows):
        head, last = r == 0, r == n - 1
        # Short tables stay on one page with their caption. A long table may break between
        # its middle rows (the header row repeats); its first two and last two rows stay put.
        keep = n <= 8 or r <= 1 or r >= n - 2
        trpr = '<w:trPr><w:cantSplit/><w:trHeight w:val="300"/>' + ("<w:tblHeader/>" if head else "") + '<w:jc w:val="center"/></w:trPr>'
        cells = "".join(cell(v, w, head=head, last=last, keep=keep, align=("center" if head and a != "left" else a))
                        for v, w, a in zip(values, widths, aligns))
        rows.append(f"<w:tr>{trpr}{cells}</w:tr>")
    return f"<w:tbl>{tblpr}<w:tblGrid>{grid}</w:tblGrid>{''.join(rows)}</w:tbl>"

# ---------------------------------------------------------------- figures

def png_size(path):
    data = path.read_bytes()[:32]
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def figure(rid, pid, name, path, width_in):
    px_w, px_h = png_size(path)
    cx = int(width_in * EMU_PER_IN)
    cy = int(cx * px_h / px_w)
    drawing = (
        f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:docPr id="{pid}" name="Figure {pid}" descr="{esc(name)}"/>'
        '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:nvPicPr><pic:cNvPr id="{pid}" name="{path.name}"/><pic:cNvPicPr><a:picLocks noChangeAspect="1" noChangeArrowheads="1"/></pic:cNvPicPr></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}"/><a:srcRect/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr bwMode="auto"><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></pic:spPr>'
        '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing>')
    inner = f'<w:r>{rpr()}{drawing}</w:r>'
    return para(inner, jc="center", keep_next=True, spacing='<w:spacing w:before="120" w:after="80"/>')

# ---------------------------------------------------------------- body

def build_body(media):
    out = []
    num_ids = []          # one decimal list instance per numbered list
    next_num = 101
    prev = None
    fig_no = 0
    for block in BLOCKS:
        kind = block[0]
        if kind == "title":
            br = f"<w:r>{rpr(True, 40)}<w:br/></w:r>"
            title = br.join(run(line, bold=True, size=40) for line in block[1])
            out.append(para(title, bold=True, size=40, outline=0))
        elif kind == "authors":
            parts = []
            for i, name in enumerate(block[1]):
                if i:
                    parts.append(run(", "))
                parts.append(run(name))
                parts.append(run("1", sup=True))
            out.append(para("".join(parts), jc="center"))
        elif kind == "affil":
            out.append(para(run("1", sup=True) + run(" " + block[1]), jc="center"))
        elif kind == "team":
            out.append(para(run(block[1]), jc="center"))
        elif kind == "blank":
            out.append(blank())
        elif kind == "abstract_head":
            out.append(para(run(block[1], bold=True, size=24), jc="center", bold=True, size=24, keep_next=True))
        elif kind == "h1":
            if prev != "caption":         # a caption already ends with one blank line
                out.append(blank())
            out.append(para(run(block[1], bold=True, size=24), bold=True, size=24, keep_next=True, outline=0))
        elif kind in ("h2", "h3"):
            if prev not in ("h1", "h2", "caption"):
                out.append(blank())
            out.append(para(run(block[1], bold=True), bold=True, keep_next=True,
                            outline=1 if kind == "h2" else 2))
        elif kind == "p":
            out.append(para(runs(block[1])))
        elif kind == "ol":
            num_ids.append(next_num)
            for item in block[1]:
                out.append(para(runs(item), num=next_num))
            next_num += 1
        elif kind == "ul":
            for item in block[1]:
                out.append(para(runs(item), num=2))
        elif kind == "table":
            out.append(table(block[1]))
        elif kind == "caption":
            out.append(para(runs(block[1])))
            out.append(blank())
        elif kind == "figure":
            fig_no += 1
            rid = f"rIdFig{fig_no}"
            src = FIGS / block[1]
            media.append((rid, src, f"figure{fig_no}.png"))
            out.append(figure(rid, 100 + fig_no, block[2], src, block[3]))
        else:
            raise ValueError(kind)
        prev = kind
    return "".join(out), num_ids

# ---------------------------------------------------------------- package

def main():
    if WORK.exists():
        shutil.rmtree(WORK)
    shutil.copytree(TPL, WORK)
    word = WORK / "word"
    # Drop the template's content parts, comments, people, images and SharePoint data.
    for name in ("comments.xml", "commentsExtended.xml", "commentsIds.xml", "commentsExtensible.xml", "people.xml"):
        (word / name).unlink()
    shutil.rmtree(word / "media")
    shutil.rmtree(WORK / "customXml")
    (WORK / "docProps" / "custom.xml").unlink()

    media = []
    body, num_ids = build_body(media)

    tpl_doc = (TPL / "word" / "document.xml").read_text(encoding="utf-8")
    start = tpl_doc.find("<w:document")
    root = tpl_doc[start:tpl_doc.find(">", start) + 1]
    sect = re.search(r"<w:sectPr.*?</w:sectPr>", tpl_doc, flags=re.S).group(0)
    sect = re.sub(r' w:rsid\w*="[^"]*"', "", sect)
    doc = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n' + root + "<w:body>" + body + sect
           + "</w:body></w:document>")
    (word / "document.xml").write_text(doc, encoding="utf-8")

    # Numbered lists restart at 1: one <w:num> per list on the template's decimal "%1." list.
    numbering = (word / "numbering.xml").read_text(encoding="utf-8")
    extra = "".join(f'<w:num w:numId="{n}"><w:abstractNumId w:val="19"/><w:lvlOverride w:ilvl="0">'
                    f'<w:startOverride w:val="1"/></w:lvlOverride></w:num>' for n in num_ids)
    numbering = numbering.replace("<w:numIdMacAtCleanup", extra + "<w:numIdMacAtCleanup", 1)
    (word / "numbering.xml").write_text(numbering, encoding="utf-8")

    # Relationships: keep styles, settings, numbering, fonts, theme, notes; add the figures.
    rels = (word / "_rels" / "document.xml.rels").read_text(encoding="utf-8")
    keep = [m.group(0) for m in re.finditer(r"<Relationship [^>]*/>", rels)
            if not re.search(r'Target="(\.\./customXml|comments|people|media/)', m.group(0))]
    (word / "media").mkdir()
    for rid, src, name in media:
        shutil.copy(src, word / "media" / name)
        keep.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{name}"/>')
    (word / "_rels" / "document.xml.rels").write_text(
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(keep) + "</Relationships>", encoding="utf-8")

    root_rels = (WORK / "_rels" / ".rels").read_text(encoding="utf-8")
    root_rels = re.sub(r'<Relationship [^>]*Target="docProps/custom.xml"/>', "", root_rels)
    (WORK / "_rels" / ".rels").write_text(root_rels, encoding="utf-8")

    types = (WORK / "[Content_Types].xml").read_text(encoding="utf-8")
    types = re.sub(r'<Override PartName="/(customXml/[^"]*|word/comments[^"]*|word/people\.xml|docProps/custom\.xml)"[^>]*/>', "", types)
    (WORK / "[Content_Types].xml").write_text(types, encoding="utf-8")

    settings = (word / "settings.xml").read_text(encoding="utf-8")
    settings = re.sub(r"<w:rsids>.*?</w:rsids>", "", settings, flags=re.S)
    settings = re.sub(r'<w14:docId w14:val="[^"]*"/>', f'<w14:docId w14:val="{uuid.uuid4().hex[:8].upper()}"/>', settings)
    settings = re.sub(r'<w15:docId w15:val="[^"]*"/>', "<w15:docId w15:val=\"{" + str(uuid.uuid4()).upper() + "}\"/>", settings)
    (word / "settings.xml").write_text(settings, encoding="utf-8")

    (WORK / "docProps" / "core.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        f"<dc:title>{esc(TITLE)}</dc:title><dc:creator></dc:creator><cp:lastModifiedBy></cp:lastModifiedBy>"
        "<cp:revision>1</cp:revision>"
        '<dcterms:created xsi:type="dcterms:W3CDTF">2026-12-04T00:00:00Z</dcterms:created>'
        '<dcterms:modified xsi:type="dcterms:W3CDTF">2026-12-04T00:00:00Z</dcterms:modified>'
        "</cp:coreProperties>", encoding="utf-8")
    (WORK / "docProps" / "app.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
        "<Template>Normal</Template><TotalTime>0</TotalTime><Application>Microsoft Office Word</Application>"
        "<DocSecurity>0</DocSecurity><ScaleCrop>false</ScaleCrop><Company></Company>"
        "<LinksUpToDate>false</LinksUpToDate><SharedDoc>false</SharedDoc>"
        "<HyperlinksChanged>false</HyperlinksChanged><AppVersion>16.0000</AppVersion></Properties>",
        encoding="utf-8")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        OUT.unlink()
    files = sorted(p for p in WORK.rglob("*") if p.is_file())
    files.sort(key=lambda p: (p.name != "[Content_Types].xml", str(p)))
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, p.relative_to(WORK).as_posix())
    shutil.rmtree(WORK)
    print("wrote", OUT, "figures", len(media), "numbered lists", len(num_ids))


if __name__ == "__main__":
    main()
