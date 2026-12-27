import os
import re
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.colors import HexColor, black, white
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                Table, TableStyle, Preformatted,
                                PageBreak, Image as RLImage)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# ---------- Configuracion de estilos ----------
styles = getSampleStyleSheet()

STYLE_TITLE = ParagraphStyle(
    "TitleCustom", parent=styles["Title"],
    fontSize=22, leading=26, textColor=HexColor("#1f4e79"),
    spaceAfter=18, alignment=TA_CENTER)

STYLE_H1 = ParagraphStyle(
    "H1Custom", parent=styles["Heading1"],
    fontSize=16, leading=20, textColor=HexColor("#1f4e79"),
    spaceBefore=14, spaceAfter=8)

STYLE_H2 = ParagraphStyle(
    "H2Custom", parent=styles["Heading2"],
    fontSize=13, leading=17, textColor=HexColor("#2e6b9e"),
    spaceBefore=12, spaceAfter=6)

STYLE_H3 = ParagraphStyle(
    "H3Custom", parent=styles["Heading3"],
    fontSize=11.5, leading=15, textColor=HexColor("#3a7ca5"),
    spaceBefore=10, spaceAfter=4)

STYLE_BODY = ParagraphStyle(
    "BodyCustom", parent=styles["BodyText"],
    fontSize=10, leading=14, spaceAfter=6)

STYLE_CODE = ParagraphStyle(
    "CodeCustom", parent=styles["Code"],
    fontSize=8.5, leading=11, fontName="Courier",
    backColor=HexColor("#f4f4f4"), borderColor=HexColor("#cccccc"),
    borderWidth=0.5, borderPadding=4, spaceBefore=4, spaceAfter=8)

STYLE_QUOTE = ParagraphStyle(
    "QuoteCustom", parent=styles["BodyText"],
    fontSize=9.5, leading=13, leftIndent=14, rightIndent=14,
    textColor=HexColor("#555555"),
    backColor=HexColor("#f9f9f9"), borderPadding=6,
    borderColor=HexColor("#dddddd"), borderWidth=0.5,
    spaceBefore=4, spaceAfter=8)

STYLE_LIST = ParagraphStyle(
    "ListCustom", parent=styles["BodyText"],
    fontSize=10, leading=14, leftIndent=18, spaceAfter=3)


# ---------- Convertir Markdown a flowables ----------
def make_flowables(md_text, base_dir):
    """Recorre lineas y produce una lista de flowables de reportlab."""
    flow = []
    lines = md_text.splitlines()
    i = 0
    in_code = False
    code_lines = []
    in_table = False
    table_rows = []

    def flush_code():
        nonlocal code_lines
        if code_lines:
            code_text = "\n".join(code_lines)
            flow.append(Preformatted(code_text, STYLE_CODE))
            code_lines = []

    def flush_table():
        nonlocal table_rows
        if table_rows:
            flow.append(build_table(table_rows))
            table_rows = []

    while i < len(lines):
        line = lines[i]

        # Codigo (```)
        if line.strip().startswith("```"):
            if in_code:
                flush_code()
                in_code = False
            else:
                in_code = True
            i += 1
            continue
        if in_code:
            code_lines.append(line)
            i += 1
            continue

        # Tabla (linea con |)
        if line.strip().startswith("|") and line.strip().endswith("|"):
            if not in_table:
                in_table = True
                table_rows = []
            table_rows.append(line)
            i += 1
            continue
        else:
            if in_table:
                flush_table()
                in_table = False

        # Titulos
        if line.startswith("# "):
            flow.append(Paragraph(line[2:].strip(), STYLE_TITLE))
        elif line.startswith("## "):
            flow.append(Paragraph(line[3:].strip(), STYLE_H1))
        elif line.startswith("### "):
            flow.append(Paragraph(line[4:].strip(), STYLE_H2))
        elif line.startswith("#### "):
            flow.append(Paragraph(line[5:].strip(), STYLE_H3))

        # Regla horizontal
        elif line.strip() == "---":
            flow.append(Spacer(1, 0.3 * cm))

        # Cita (>)
        elif line.startswith("> "):
            flow.append(Paragraph(line[2:].strip(), STYLE_QUOTE))

        # Lista no ordenada
        elif line.startswith("- ") or line.startswith("* "):
            text = "• " + line[2:].strip()
            text = convert_inline(text)
            flow.append(Paragraph(text, STYLE_LIST))

        # Lista numerada
        elif re.match(r"^\d+\.\s", line):
            text = line
            text = convert_inline(text)
            flow.append(Paragraph(text, STYLE_LIST))

        # Imagen ![alt](path)
        elif line.strip().startswith("!["):
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line.strip())
            if m:
                alt, path = m.group(1), m.group(2)
                img_path = os.path.join(base_dir, path)
                if os.path.exists(img_path):
                    try:
                        img = RLImage(img_path, width=15 * cm, height=7.5 * cm)
                        flow.append(img)
                    except Exception as e:
                        flow.append(Paragraph(f"[Imagen no cargada: {e}]", STYLE_BODY))
                else:
                    flow.append(Paragraph(f"[Imagen no encontrada: {path}]", STYLE_BODY))

        # Linea vacia
        elif line.strip() == "":
            flow.append(Spacer(1, 0.15 * cm))

        # Parrafo normal
        else:
            text = convert_inline(line.strip())
            flow.append(Paragraph(text, STYLE_BODY))

        i += 1

    # Flush final
    if in_code:
        flush_code()
    if in_table:
        flush_table()

    return flow


def convert_inline(text):
    """Convierte **negrita**, *italica* y `codigo` a markup de reportlab."""
    # escapar & y < >
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    # **negrita** -> <b>...</b>
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    # *italica* -> <i>...</i>
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)
    # `codigo` -> <font face="Courier">...</font>
    text = re.sub(r"`([^`]+)`",
                  r'<font face="Courier" color="#a52a2a">\1</font>', text)
    return text


def build_table(rows):
    """Convierte filas de Markdown (| a | b |) en una Table de reportlab."""
    data = []
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        # ignorar fila separadora (--- | --- |)
        if all(set(c) <= set("-: ") for c in cells):
            continue
        data.append([Paragraph(convert_inline(c), STYLE_BODY) for c in cells])
    if not data:
        return Spacer(1, 0.1 * cm)

    n_cols = max(len(r) for r in data)
    for r in data:
        while len(r) < n_cols:
            r.append(Paragraph("", STYLE_BODY))

    # Ancho de columna: repartir el ancho de la pagina
    page_w = A4[0] - 4 * cm
    col_widths = [page_w / n_cols] * n_cols

    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HexColor("#1f4e79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#cccccc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [white, HexColor("#f4f8fc")]),
        ("FONTSIZE", (0, 1), (-1, -1), 8.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


# ---------- Pagina con encabezado y pie ----------
def add_page_decorations(canvas, doc, titulo):
    canvas.saveState()
    # Encabezado
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(HexColor("#888888"))
    canvas.drawString(2 * cm, A4[1] - 1.2 * cm,
                      "AgroMind — Proyecto 2, OLC2, USAC, diciembre 2026")
    canvas.drawRightString(A4[0] - 2 * cm, A4[1] - 1.2 * cm, titulo)
    # Pie
    canvas.drawString(2 * cm, 1.2 * cm, "Manual generado automáticamente")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm,
                           f"Página {doc.page}")
    canvas.restoreState()


def build_pdf(md_path, pdf_path, titulo):
    """Convierte un archivo .md a PDF."""
    if not os.path.exists(md_path):
        print(f"[generar_pdfs] No existe: {md_path}")
        return None

    # Leer intentando varias codificaciones
    md_text = None
    for enc in ("utf-8", "utf-16", "utf-16-le", "utf-16-be",
                "latin-1", "cp1252"):
        try:
            with open(md_path, "r", encoding=enc) as f:
                md_text = f.read()
            print(f"[generar_pdfs] {md_path} leido con codificacion {enc}")
            break
        except (UnicodeDecodeError, UnicodeError):
            continue
    if md_text is None:
        print(f"[generar_pdfs] No se pudo leer {md_path} con ninguna codificacion")
        return None

    base_dir = os.path.dirname(os.path.abspath(md_path))
    flow = make_flowables(md_text, base_dir)

    doc = SimpleDocTemplate(
        pdf_path, pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=2.2 * cm, bottomMargin=1.8 * cm,
        title=titulo, author="AgroMind",
    )

    def on_page(canvas, doc):
        add_page_decorations(canvas, doc, titulo)

    doc.build(flow, onFirstPage=on_page, onLaterPages=on_page)
    print(f"[generar_pdfs] PDF generado: {pdf_path}")
    return pdf_path


def main():
    os.makedirs("docs", exist_ok=True)

    # Los manuales en la raiz del proyecto
    build_pdf("manual_tecnico.md", "docs/manual_tecnico.pdf",
              "Manual Tecnico")
    build_pdf("manual_usuario.md", "docs/manual_usuario.pdf",
              "Manual de Usuario")
    build_pdf("README.md", "docs/README.pdf", "README")

    print("\nListo. PDFs en la carpeta docs/")
    print("  docs/manual_tecnico.pdf")
    print("  docs/manual_usuario.pdf")
    print("  docs/README.pdf")


if __name__ == "__main__":
    main()