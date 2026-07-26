"""Generate docs/handbook.pdf from docs/handbook.md using fpdf2."""
from pathlib import Path

import markdown
from fpdf import FPDF

MD_PATH = Path(__file__).parent / "handbook.md"
PDF_PATH = Path(__file__).parent / "handbook.pdf"

# Map special Unicode chars to ASCII-safe equivalents
REPLACEMENTS = {
    "—": " - ",   # em dash
    "–": " - ",   # en dash
    "→": "->",    # right arrow
    "←": "<-",    # left arrow
    "↓": "|",     # down arrow
    "├": "|",     # box drawing ├
    "└": " ",     # box drawing └
    "│": "|",     # box drawing │
    "▶": ">",     # play button
    "▼": "v",     # down triangle
    "█": "|",     # full block
    "▌": "|",     # blinking cursor ▌
    "’": "'",     # right single quote
    "‘": "'",     # left single quote
    "“": '"',     # left double quote
    "”": '"',     # right double quote
    "…": "...",   # ellipsis
}


def _clean(text: str) -> str:
    for char, replacement in REPLACEMENTS.items():
        text = text.replace(char, replacement)
    # Drop any remaining non-latin-1 characters
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _prepare_html(md_text: str) -> str:
    html = markdown.markdown(md_text, extensions=["fenced_code", "tables"])
    html = html.replace("<br />", "<br>")
    return _clean(html)


class HandbookPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, "RMS Chatbot - Module Handbook", align="R")
        self.ln(4)
        self.set_draw_color(200, 200, 200)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)
        self.set_text_color(0, 0, 0)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    html = _prepare_html(md_text)

    pdf = HandbookPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(left=20, top=25, right=20)
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # Title block
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(30, 30, 30)
    pdf.ln(10)
    pdf.cell(0, 12, "RMS Chatbot", align="C")
    pdf.ln(10)
    pdf.set_font("Helvetica", "", 16)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 10, "Module Handbook", align="C")
    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 10)
    pdf.set_text_color(130, 130, 130)
    pdf.cell(0, 8, "Line-by-line code explanations for every module", align="C")
    pdf.ln(12)
    pdf.set_draw_color(180, 180, 180)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(10)
    pdf.set_text_color(0, 0, 0)

    pdf.set_font("Helvetica", "", 11)
    pdf.write_html(html)

    pdf.output(str(PDF_PATH))
    print(f"PDF saved -> {PDF_PATH}")
    print(f"Pages: {pdf.page}")


if __name__ == "__main__":
    main()
