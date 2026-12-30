import os
import re
import shutil
from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    """Two-pass canvas to dynamically compute total page count and add headers/footers."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        if self._pageNumber == 1:
            # Suppress header/footer on title cover page
            return

        self.saveState()
        self.setFont("Helvetica-Bold", 8)
        self.setFillColor(colors.HexColor("#1A2B4C"))
        
        # Running Header
        self.drawString(54, 750, "Self-Supervised & Evidence-Grounded NIDS — Technical Documentation")
        self.setStrokeColor(colors.HexColor("#CCCCCC"))
        self.setLineWidth(0.5)
        self.line(54, 742, 558, 742)
        
        # Running Footer
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#555555"))
        self.drawString(54, 36, "Research Project Monograph | Confidential SOC Intelligence")
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 36, page_text)
        self.line(54, 48, 558, 48)
        self.restoreState()

def build_pdf_from_md(md_path, pdf_path, img_dir):
    print(f"Reading Markdown source: {md_path}")
    with open(md_path, 'r', encoding='utf-8') as f:
        md_text = f.read()

    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()
    
    # Custom Typography Palette
    c_primary = colors.HexColor("#1A2B4C")    # Navy Blue
    c_secondary = colors.HexColor("#2B5C8F")  # Dark Slate Blue
    c_accent = colors.HexColor("#D95F02")     # Rust Accent
    c_text = colors.HexColor("#222222")       # Off-Black Body
    c_bg_callout = colors.HexColor("#F0F4F8") # Light Soft Blue

    style_title = ParagraphStyle(
        'DocTitle', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=22, leading=26,
        textColor=c_primary, spaceAfter=12
    )
    style_subtitle = ParagraphStyle(
        'DocSubTitle', parent=styles['Normal'],
        fontName='Helvetica-Oblique', fontSize=10, leading=14,
        textColor=colors.HexColor("#444444"), spaceAfter=15
    )
    style_h1 = ParagraphStyle(
        'DocH1', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=15, leading=19,
        textColor=c_primary, spaceBefore=18, spaceAfter=8,
        keepWithNext=True
    )
    style_h2 = ParagraphStyle(
        'DocH2', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=12, leading=16,
        textColor=c_secondary, spaceBefore=14, spaceAfter=6,
        keepWithNext=True
    )
    style_h3 = ParagraphStyle(
        'DocH3', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=10, leading=14,
        textColor=c_primary, spaceBefore=10, spaceAfter=4,
        keepWithNext=True
    )
    style_body = ParagraphStyle(
        'DocBody', parent=styles['Normal'],
        fontName='Helvetica', fontSize=9.5, leading=13.5,
        textColor=c_text, spaceAfter=8
    )
    style_bullet = ParagraphStyle(
        'DocBullet', parent=styles['Normal'],
        fontName='Helvetica', fontSize=9.5, leading=13.5,
        textColor=c_text, leftIndent=15, firstLineIndent=-10, spaceAfter=4
    )
    style_callout = ParagraphStyle(
        'DocCallout', parent=styles['Normal'],
        fontName='Helvetica-Oblique', fontSize=9, leading=13,
        textColor=colors.HexColor("#112233"), spaceAfter=8
    )
    style_tbl_cell = ParagraphStyle(
        'TblCell', parent=styles['Normal'],
        fontName='Helvetica', fontSize=8, leading=10.5,
        textColor=c_text
    )
    style_tbl_hdr = ParagraphStyle(
        'TblHdr', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=8.5, leading=11,
        textColor=colors.white
    )
    style_caption = ParagraphStyle(
        'ImgCaption', parent=styles['Normal'],
        fontName='Helvetica-BoldOblique', fontSize=8.5, leading=11,
        textColor=c_secondary, alignment=1, spaceBefore=4, spaceAfter=12
    )

    story = []

    lines = md_text.split('\n')
    i = 0
    in_table = False
    table_rows = []

    def clean_text(text):
        """Clean markdown formatting for ReportLab Paragraph compatibility."""
        text = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        # Convert markdown bold/italic
        text = re.sub(r'\*\*\*(.*?)\*\*\*', r'<b><i>\1</i></b>', text)
        text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)
        text = re.sub(r'\*(.*?)\*', r'<i>\1</i>', text)
        text = re.sub(r'`(.*?)`', r'<font face="Courier" size="8.5" color="#1A2B4C"><b>\1</b></font>', text)
        # Clean math notation symbols for PDF readability
        text = text.replace('\\mathbf', '').replace('\\mathcal', '').replace('\\text', '').replace('\\ge', '>=')
        text = text.replace('\\le', '<=').replace('\\rightarrow', '->').replace('\\Rightarrow', '=>')
        text = text.replace('\\in', 'in').replace('\\mathbb{R}', 'R').replace('\\to', '->')
        text = text.replace('\\cdot', '*').replace('\\sum', 'SUM').replace('\\|', '|').replace('\\infty', 'inf')
        text = text.replace('\\sigma', 'sigma').replace('\\tau', 'tau').replace('\\eta', 'eta')
        text = text.replace('\\mu', 'mu').replace('\\delta', 'delta').replace('\\epsilon', 'eps')
        text = text.replace('\\tilde', '~').replace('\\hat', '^').replace('\\approx', '~=')
        text = text.replace('$', '')
        return text.strip()

    def process_table_rows(rows):
        if not rows: return
        data = []
        for r_idx, row in enumerate(rows):
            cells = [c.strip() for c in row.split('|')[1:-1]]
            if not cells: continue
            # Skip delimiter row (| :--- | :--- |)
            if all(set(c).issubset(set(':- ')) for c in cells):
                continue
            formatted_cells = []
            for cell in cells:
                c_txt = clean_text(cell)
                p_style = style_tbl_hdr if (len(data) == 0) else style_tbl_cell
                formatted_cells.append(Paragraph(c_txt, p_style))
            data.append(formatted_cells)

        if not data: return

        num_cols = len(data[0])
        col_width = 504.0 / max(1, num_cols)
        
        t_style = [
            ('BACKGROUND', (0, 0), (-1, 0), c_primary),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('LEFTPADDING', (0, 0), (-1, -1), 5),
            ('RIGHTPADDING', (0, 0), (-1, -1), 5),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
        ]
        
        for r in range(1, len(data)):
            if r % 2 == 0:
                t_style.append(('BACKGROUND', (0, r), (-1, r), colors.HexColor("#F9FBFD")))
            else:
                t_style.append(('BACKGROUND', (0, r), (-1, r), colors.white))

        tbl = Table(data, colWidths=[col_width]*num_cols)
        tbl.setStyle(TableStyle(t_style))
        story.append(Spacer(1, 4))
        story.append(tbl)
        story.append(Spacer(1, 8))

    while i < len(lines):
        line = lines[i].strip()

        # Handle Markdown Tables
        if line.startswith('|') and line.endswith('|'):
            table_rows.append(line)
            i += 1
            continue
        elif table_rows:
            process_table_rows(table_rows)
            table_rows = []

        if not line:
            i += 1
            continue

        # Handle Document Title & Headings
        if line.startswith('# '):
            story.append(Paragraph(clean_text(line[2:]), style_title))
            story.append(HRFlowable(width="100%", thickness=1.5, color=c_primary, spaceBefore=2, spaceAfter=10))
        elif line.startswith('## '):
            story.append(Spacer(1, 6))
            story.append(Paragraph(clean_text(line[3:]), style_h1))
            story.append(HRFlowable(width="100%", thickness=0.8, color=c_secondary, spaceBefore=2, spaceAfter=6))
        elif line.startswith('### '):
            story.append(Paragraph(clean_text(line[4:]), style_h2))
        elif line.startswith('#### '):
            story.append(Paragraph(clean_text(line[5:]), style_h3))
            
        # Handle Blockquotes / Callouts
        elif line.startswith('> '):
            c_text_content = clean_text(line[2:])
            # Wrap callout in a shaded table box
            callout_p = Paragraph(c_text_content, style_callout)
            callout_tbl = Table([[callout_p]], colWidths=[504])
            callout_tbl.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, -1), c_bg_callout),
                ('BOX', (0, 0), (-1, -1), 0.5, c_secondary),
                ('LEFTPADDING', (0, 0), (-1, -1), 8),
                ('RIGHTPADDING', (0, 0), (-1, -1), 8),
                ('TOPPADDING', (0, 0), (-1, -1), 6),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ]))
            story.append(Spacer(1, 4))
            story.append(callout_tbl)
            story.append(Spacer(1, 6))
            
        # Handle Images
        elif line.startswith('!['):
            m = re.match(r'!\[(.*?)\]\((.*?)\)', line)
            if m:
                cap, img_path = m.group(1), m.group(2)
                # Resolve relative or absolute path
                if not os.path.isabs(img_path):
                    img_path = os.path.join(img_dir, os.path.basename(img_path))
                img_path = img_path.replace('file:///', '')
                
                if os.path.exists(img_path):
                    try:
                        img_w = 480
                        img_h = 240
                        story.append(Spacer(1, 6))
                        story.append(Image(img_path, width=img_w, height=img_h))
                        if cap:
                            story.append(Paragraph(clean_text(cap), style_caption))
                        story.append(Spacer(1, 8))
                    except Exception as err:
                        print(f"Error rendering image {img_path}: {err}")
                else:
                    print(f"Image path not found: {img_path}")

        # Handle Horizontal Rules
        elif line.startswith('---'):
            story.append(Spacer(1, 4))
            story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#DDDDDD"), spaceBefore=4, spaceAfter=8))
            
        # Handle Lists
        elif line.startswith('- ') or line.startswith('* '):
            b_txt = "&bull; " + clean_text(line[2:])
            story.append(Paragraph(b_txt, style_bullet))
        elif re.match(r'^\d+\.\s', line):
            m_list = re.match(r'^(\d+\.\s)(.*)', line)
            b_txt = f"<b>{m_list.group(1)}</b>" + clean_text(m_list.group(2))
            story.append(Paragraph(b_txt, style_bullet))
            
        # Handle Standard Paragraph Text
        else:
            story.append(Paragraph(clean_text(line), style_body))

        i += 1

    if table_rows:
        process_table_rows(table_rows)

    print(f"Building PDF document with ReportLab canvas...")
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Successfully generated PDF at: {pdf_path}")

if __name__ == '__main__':
    res_dir = r"C:\Users\malig\.gemini\antigravity\scratch\network-intrusion-detection\results"
    art_dir = r"C:\Users\malig\.gemini\antigravity\brain\690f5db6-50dc-4aa3-9b92-d1d2a26d4de0"
    
    md_file = os.path.join(res_dir, "research_technical_documentation.md")
    pdf_res_file = os.path.join(res_dir, "research_technical_documentation.pdf")
    pdf_art_file = os.path.join(art_dir, "research_technical_documentation.pdf")
    
    build_pdf_from_md(md_file, pdf_res_file, res_dir)
    shutil.copy2(pdf_res_file, pdf_art_file)
    print("PDF copy saved to artifact directory as well.")
