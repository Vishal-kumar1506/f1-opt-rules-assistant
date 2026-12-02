from pathlib import Path
import re

from bs4 import BeautifulSoup
from pypdf import PdfReader


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving line boundaries."""
    cleaned_lines = []

    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()

        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def parse_html(path: Path) -> str:
    """Extract readable text from an HTML file."""
    html = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html, "lxml")

    for tag in soup(
        ["script", "style", "noscript", "svg", "nav", "header", "footer", "form"]
    ):
        tag.decompose()

    return clean_text(soup.get_text(separator="\n"))


def parse_xml(path: Path) -> str:
    """Extract readable text from an XML file."""
    xml = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(xml, "xml")

    for tag in soup(["script", "style"]):
        tag.decompose()

    return clean_text(soup.get_text(separator="\n"))


def parse_pdf(path: Path) -> str:
    """Extract text from every page of a PDF file."""
    reader = PdfReader(str(path))
    page_text = []

    for page in reader.pages:
        page_text.append(page.extract_text() or "")

    return clean_text("\n".join(page_text))


def parse_file(path: Path) -> str:
    """Select the correct parser based on the file extension."""
    suffix = path.suffix.lower()

    if suffix == ".html":
        return parse_html(path)

    if suffix == ".xml":
        return parse_xml(path)

    if suffix == ".pdf":
        return parse_pdf(path)

    raise ValueError(f"Unsupported file type: {path}")
