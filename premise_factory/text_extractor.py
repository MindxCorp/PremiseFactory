# premise_factory/text_extractor.py
"""
Layer 1: Context-Preserving Text, File, and URL Extraction.

Preserves structural context (headings, sections, paragraph boundaries, lists,
and quotes) across:
- Raw text / Markdown
- PDF (.pdf) via PyMuPDF (fitz) -> pdfplumber -> pypdf/PyPDF2 -> pure-Python PDF stream fallback
- Word documents (.docx) via python-docx -> built-in ZIP/XML WordprocessingML parser
- HTML / Web pages (.html, .htm, URLs) via BeautifulSoup4 + lxml (boilerplate-stripped)
- RTF (.rtf), JSON (.json), CSV (.csv), plain text (.txt, .md, .rst)
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
import zlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlparse

import httpx
from bs4 import BeautifulSoup


@dataclass
class TextBlock:
    index: int
    section: str
    kind: str  # "heading" | "paragraph" | "list_item" | "quote" | "table_row"
    text: str
    page: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentExtraction:
    source_type: str  # "text" | "file" | "url"
    source_name: str
    title: str
    extractor_used: str
    blocks: List[TextBlock] = field(default_factory=list)
    full_text: str = ""
    char_count: int = 0
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_type": self.source_type,
            "source_name": self.source_name,
            "title": self.title,
            "extractor_used": self.extractor_used,
            "blocks": [b.to_dict() for b in self.blocks],
            "full_text": self.full_text,
            "char_count": self.char_count,
            "warnings": self.warnings,
        }


def _clean_whitespace(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse internal runs of spaces/tabs while keeping newlines
    text = re.sub(r"[ \t]+", " ", text)
    # Remove trailing spaces on lines
    text = re.sub(r" *\n *", "\n", text)
    # Collapse 3+ blank lines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _finalize_extraction(
    source_type: str,
    source_name: str,
    title: str,
    extractor_used: str,
    blocks: List[TextBlock],
    warnings: Optional[List[str]] = None,
) -> DocumentExtraction:
    # Filter empty blocks & re-index sequentially
    clean_blocks: List[TextBlock] = []
    for b in blocks:
        t = _clean_whitespace(b.text)
        if not t:
            continue
        clean_blocks.append(
            TextBlock(
                index=len(clean_blocks) + 1,
                section=b.section or title or "Document",
                kind=b.kind,
                text=t,
                page=b.page,
            )
        )

    parts = []
    for b in clean_blocks:
        if b.kind == "heading":
            parts.append(f"\n## {b.text}")
        else:
            parts.append(b.text)
    full_text = _clean_whitespace("\n\n".join(parts))

    return DocumentExtraction(
        source_type=source_type,
        source_name=source_name,
        title=title or source_name or "Untitled Document",
        extractor_used=extractor_used,
        blocks=clean_blocks,
        full_text=full_text,
        char_count=len(full_text),
        warnings=warnings or [],
    )


def extract_from_text(text: str, source_name: str = "Direct Input") -> DocumentExtraction:
    """Extracts context-preserving blocks from raw text or Markdown."""
    cleaned = _clean_whitespace(text)
    if not cleaned:
        return _finalize_extraction("text", source_name, source_name, "plain_text", [])

    blocks: List[TextBlock] = []
    current_section = "Main"
    title = source_name

    # Split into blank-line separated chunks first
    raw_chunks = re.split(r"\n\s*\n", cleaned)
    for chunk in raw_chunks:
        chunk = chunk.strip()
        if not chunk:
            continue

        # Markdown heading
        heading_match = re.match(r"^(#{1,6})\s+(.+)$", chunk)
        if heading_match and "\n" not in chunk:
            h_text = heading_match.group(2).strip()
            if title == source_name and len(heading_match.group(1)) == 1:
                title = h_text
            current_section = h_text
            blocks.append(TextBlock(0, current_section, "heading", h_text))
            continue

        # Multi-line chunk: check if lines are headings, bullet/numbered list items, or prose
        lines = [ln.strip() for ln in chunk.split("\n") if ln.strip()]
        if all(re.match(r"^(?:[-*•]|\d+[.)])\s+", ln) for ln in lines) and len(lines) > 1:
            for ln in lines:
                item_text = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", ln).strip()
                blocks.append(TextBlock(0, current_section, "list_item", item_text))
        elif lines and re.match(r"^#{1,6}\s+", lines[0]):
            h_text = re.sub(r"^#{1,6}\s+", "", lines[0]).strip()
            current_section = h_text
            blocks.append(TextBlock(0, current_section, "heading", h_text))
            rest = "\n".join(lines[1:]).strip()
            if rest:
                blocks.append(TextBlock(0, current_section, "paragraph", rest))
        elif lines and all(ln.startswith(">") for ln in lines):
            q_text = " ".join(ln.lstrip(">").strip() for ln in lines)
            blocks.append(TextBlock(0, current_section, "quote", q_text))
        else:
            # Preserve single newlines inside short argument blocks so syllogisms stay clean
            blocks.append(TextBlock(0, current_section, "paragraph", "\n".join(lines)))

    return _finalize_extraction("text", source_name, title, "plain_text_structured", blocks)


def _extract_html_blocks(html: str, source_type: str, source_name: str) -> DocumentExtraction:
    """Context-preserving HTML extraction using BeautifulSoup4 + lxml."""
    parser = "lxml"
    try:
        soup = BeautifulSoup(html, parser)
    except Exception:
        parser = "html.parser"
        soup = BeautifulSoup(html, parser)

    title = ""
    if soup.title and soup.title.string:
        title = _clean_whitespace(soup.title.string)

    # Remove non-content boilerplate (including academic bibliography/MathML annotations/LaTeXML errors)
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "nav", "footer", "aside", "form", "button", "annotation", "annotation-xml"]):
        tag.decompose()
    for selector in (
        ".ltx_bibliography",
        ".ltx_biblist",
        ".ltx_page_footer",
        ".ltx_page_navbar",
        ".ltx_page_header",
        ".ltx_TOC",
        ".ltx_dates",
        ".ltx_authors",
        ".ltx_role_author",
        ".ltx_role_affiliationtext",
        ".ltx_acknowledgements",
        ".ltx_ERROR",
        ".mw-editsection",
        ".reflist",
        ".references",
        ".navbox",
        ".vertical-navbox",
        ".sistersitebox",
        ".mw-jump-link",
        ".noprint",
        ".toc",
        "#toc",
        "sup.reference",
        "[hidden]",
        "[style*='display:none']",
        "[style*='display: none']",
    ):
        for elem in soup.select(selector):
            elem.decompose()

    # Prefer semantic main/article container when substantial
    root = soup.find("article") or soup.find("main") or soup.body or soup

    blocks: List[TextBlock] = []
    current_section = title or "Main"
    seen_texts = set()

    # Strip leaked LaTeXML float/macro declarations like "prompt[Prompt][List of Prompts] ..."
    latexml_macro_re = re.compile(r"^(?:[a-zA-Z_]+\[[^\]]{1,40}\](?:\[[^\]]{1,40}\])*\s*)+")

    for elem in root.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "blockquote", "pre", "tr"]):
        # Skip nested elements whose parent block already captured them cleanly
        if elem.name == "p" and elem.find_parent(["li", "blockquote"]):
            continue
        text = _clean_whitespace(elem.get_text(" ", strip=True))
        text = latexml_macro_re.sub("", text).strip()
        if not text or len(text) < 2:
            continue
        if text in seen_texts and len(text) > 25:
            continue
        seen_texts.add(text)

        in_abstract = elem.find_parent(class_="ltx_abstract") is not None
        block_section = "Abstract" if in_abstract else current_section

        if elem.name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            if elem.name == "h1" and not title:
                title = text
            current_section = "Abstract" if in_abstract else text
            blocks.append(TextBlock(0, current_section, "heading", text))
        elif elem.name == "li":
            blocks.append(TextBlock(0, block_section, "list_item", text))
        elif elem.name == "blockquote":
            blocks.append(TextBlock(0, block_section, "quote", text))
        elif elem.name == "tr":
            cells = [_clean_whitespace(c.get_text(" ", strip=True)) for c in elem.find_all(["th", "td"])]
            row_txt = " | ".join(c for c in cells if c)
            if row_txt:
                blocks.append(TextBlock(0, block_section, "table_row", row_txt))
        else:
            blocks.append(TextBlock(0, block_section, "paragraph", text))

    # Fallback if page had mostly <div> text with no semantic tags
    if not blocks:
        raw_text = _clean_whitespace(root.get_text("\n", strip=True))
        return extract_from_text(raw_text, source_name=source_name)

    return _finalize_extraction(
        source_type=source_type,
        source_name=source_name,
        title=title or source_name,
        extractor_used=f"beautifulsoup4({parser})",
        blocks=blocks,
    )


def _extract_docx_bytes(content: bytes, filename: str) -> DocumentExtraction:
    """Extracts structured blocks from .docx via python-docx or built-in ZIP/XML fallback."""
    warnings: List[str] = []
    blocks: List[TextBlock] = []
    current_section = "Document"
    title = Path(filename).stem

    # 1. Try python-docx if installed
    try:
        import docx  # type: ignore

        doc = docx.Document(io.BytesIO(content))
        for para in doc.paragraphs:
            txt = _clean_whitespace(para.text)
            if not txt:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading" in style_name or "title" in style_name:
                if "title" in style_name or (title == Path(filename).stem and "1" in style_name):
                    title = txt
                current_section = txt
                blocks.append(TextBlock(0, current_section, "heading", txt))
            elif "list" in style_name:
                blocks.append(TextBlock(0, current_section, "list_item", txt))
            else:
                blocks.append(TextBlock(0, current_section, "paragraph", txt))

        for table in doc.tables:
            for row in table.rows:
                cells = [_clean_whitespace(c.text) for c in row.cells]
                row_txt = " | ".join(c for c in cells if c)
                if row_txt:
                    blocks.append(TextBlock(0, current_section, "table_row", row_txt))

        return _finalize_extraction("file", filename, title, "python-docx", blocks, warnings)
    except ImportError:
        pass
    except Exception as e:
        warnings.append(f"python-docx fallback triggered: {e}")

    # 2. Pure-Python WordprocessingML ZIP/XML parser (zero extra dependencies)
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}

        for para in root.findall(".//w:p", ns):
            pstyle = para.find("./w:pPr/w:pStyle", ns)
            style_val = (pstyle.attrib.get(f"{{{ns['w']}}}val", "") if pstyle is not None else "").lower()
            texts = [t.text for t in para.findall(".//w:t", ns) if t.text]
            txt = _clean_whitespace("".join(texts))
            if not txt:
                continue
            if "heading" in style_val or "title" in style_val:
                if title == Path(filename).stem:
                    title = txt
                current_section = txt
                blocks.append(TextBlock(0, current_section, "heading", txt))
            elif "list" in style_val:
                blocks.append(TextBlock(0, current_section, "list_item", txt))
            else:
                blocks.append(TextBlock(0, current_section, "paragraph", txt))

        return _finalize_extraction("file", filename, title, "docx_xml_builtin", blocks, warnings)
    except Exception as e:
        warnings.append(f"Failed to parse DOCX file: {e}")
        return _finalize_extraction("file", filename, title, "docx_failed", [], warnings)


def _fallback_pdf_extract(content: bytes) -> List[str]:
    """
    Lightweight pure-Python PDF text extraction fallback for uncompressed or
    FlateDecode content streams containing standard Tj / TJ operators.
    """
    pages_text: List[str] = []

    def _unescape_pdf_str(s: str) -> str:
        s = s.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
        s = s.replace(r"\n", "\n").replace(r"\r", "\n").replace(r"\t", " ")
        return s

    def _extract_tj_from_stream(stream_text: str) -> str:
        fragments: List[str] = []
        # Match (text) Tj or [(text) -20 (more)] TJ
        for m in re.finditer(r"\((?:\\.|[^\\)])*\)\s*Tj|\[(.*?)\]\s*TJ", stream_text, re.DOTALL):
            whole = m.group(0)
            if whole.endswith("Tj"):
                inner = re.search(r"\(((?:\\.|[^\\)])*)\)", whole, re.DOTALL)
                if inner:
                    fragments.append(_unescape_pdf_str(inner.group(1)))
            else:
                arr = m.group(1) or ""
                parts = re.findall(r"\(((?:\\.|[^\\)])*)\)", arr, re.DOTALL)
                if parts:
                    fragments.append("".join(_unescape_pdf_str(p) for p in parts))
        return " ".join(f for f in fragments if f.strip())

    # Inspect all PDF streams
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", content, re.DOTALL):
        raw = m.group(1)
        decoded = ""
        try:
            decoded = zlib.decompress(raw).decode("latin-1", errors="ignore")
        except Exception:
            decoded = raw.decode("latin-1", errors="ignore")

        if "Tj" in decoded or "TJ" in decoded:
            extracted = _extract_tj_from_stream(decoded)
            if extracted.strip():
                pages_text.append(extracted.strip())

    return pages_text


def _extract_pdf_bytes(content: bytes, filename: str) -> DocumentExtraction:
    """
    Context-preserving PDF extraction with prioritized library cascade:
    1. PyMuPDF (fitz) — preserves layout blocks, headings, reading order
    2. pdfplumber — preserves layout and page boundaries
    3. pypdf / PyPDF2 — standard pure-Python PDF extraction
    4. Built-in FlateDecode stream fallback
    """
    warnings: List[str] = []
    blocks: List[TextBlock] = []
    title = Path(filename).stem

    # 1. Try PyMuPDF (fitz)
    try:
        import fitz  # type: ignore

        doc = fitz.open(stream=content, filetype="pdf")
        meta_title = (doc.metadata or {}).get("title")
        if meta_title:
            title = _clean_whitespace(meta_title)
        current_section = title
        for page_idx, page in enumerate(doc, start=1):
            # Layout-aware block extraction sorted in natural reading order
            page_blocks = page.get_text("blocks", sort=True)
            for pb in page_blocks:
                txt = _clean_whitespace(pb[4]) if len(pb) > 4 else ""
                if not txt:
                    continue
                is_heading = len(txt) < 100 and "\n" not in txt and not txt.endswith((".", "?", "!"))
                if is_heading and txt[0].isupper():
                    current_section = txt
                    blocks.append(TextBlock(0, current_section, "heading", txt, page=page_idx))
                else:
                    blocks.append(TextBlock(0, current_section, "paragraph", txt, page=page_idx))
        doc.close()
        return _finalize_extraction("file", filename, title, "pymupdf(fitz)", blocks, warnings)
    except ImportError:
        pass
    except Exception as e:
        warnings.append(f"PyMuPDF extraction failed: {e}")

    # 2. Try pdfplumber
    try:
        import pdfplumber  # type: ignore

        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for page_idx, page in enumerate(pdf.pages, start=1):
                txt = _clean_whitespace(page.extract_text(layout=False) or "")
                for para in re.split(r"\n\s*\n", txt):
                    if para.strip():
                        blocks.append(TextBlock(0, f"Page {page_idx}", "paragraph", para.strip(), page=page_idx))
        return _finalize_extraction("file", filename, title, "pdfplumber", blocks, warnings)
    except ImportError:
        pass
    except Exception as e:
        warnings.append(f"pdfplumber extraction failed: {e}")

    # 3. Try pypdf or PyPDF2
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            pdf_mod = __import__(mod_name)
            reader = pdf_mod.PdfReader(io.BytesIO(content))
            if getattr(reader, "metadata", None) and getattr(reader.metadata, "title", None):
                title = _clean_whitespace(str(reader.metadata.title))
            for page_idx, page in enumerate(reader.pages, start=1):
                txt = _clean_whitespace(page.extract_text() or "")
                for para in re.split(r"\n\s*\n", txt):
                    if para.strip():
                        blocks.append(TextBlock(0, f"Page {page_idx}", "paragraph", para.strip(), page=page_idx))
            return _finalize_extraction("file", filename, title, mod_name, blocks, warnings)
        except ImportError:
            continue
        except Exception as e:
            warnings.append(f"{mod_name} extraction failed: {e}")

    # 4. Built-in stream fallback
    fallback_pages = _fallback_pdf_extract(content)
    if fallback_pages:
        warnings.append(
            "Used built-in PDF stream extractor (install `pymupdf` or `pypdf` for complex/multi-column PDFs)."
        )
        for idx, page_txt in enumerate(fallback_pages, start=1):
            blocks.append(TextBlock(0, f"Page {idx}", "paragraph", page_txt, page=idx))
        return _finalize_extraction("file", filename, title, "pdf_builtin_stream", blocks, warnings)

    warnings.append(
        "Could not extract readable text from this PDF (it may use CID fonts, encryption, or scanned images). "
        "Install `pypdf` or `pymupdf` (`pip install pypdf pymupdf`) for full PDF layout support."
    )
    return _finalize_extraction("file", filename, title, "pdf_unavailable", [], warnings)


def _extract_rtf_text(raw: str) -> str:
    """Strips RTF control groups/words while preserving paragraph breaks."""
    # Remove header groups like fonttbl, colortbl, stylesheet
    cleaned = re.sub(r"\{\\(?:fonttbl|colortbl|stylesheet|info|\*)[^}]*\}", "", raw)
    cleaned = cleaned.replace(r"\par", "\n\n").replace(r"\line", "\n").replace(r"\tab", " ")
    # Decode hex escapes \'xx
    cleaned = re.sub(r"\\'([0-9a-fA-F]{2})", lambda m: bytes.fromhex(m.group(1)).decode("latin-1", errors="ignore"), cleaned)
    # Remove remaining control words and braces
    cleaned = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", cleaned)
    cleaned = cleaned.replace("{", "").replace("}", "")
    return _clean_whitespace(cleaned)


def extract_from_file(filename: str, content: bytes) -> DocumentExtraction:
    """Dispatches file extraction by extension/content while preserving document context."""
    ext = Path(filename).suffix.lower()

    if ext == ".pdf" or content[:5] == b"%PDF-":
        return _extract_pdf_bytes(content, filename)

    if ext == ".docx":
        return _extract_docx_bytes(content, filename)

    if ext in (".html", ".htm", ".xhtml"):
        html_text = content.decode("utf-8", errors="replace")
        return _extract_html_blocks(html_text, "file", filename)

    if ext == ".rtf":
        raw = content.decode("latin-1", errors="replace")
        txt = _extract_rtf_text(raw)
        ext_res = extract_from_text(txt, source_name=filename)
        ext_res.source_type = "file"
        ext_res.extractor_used = "rtf_parser"
        return ext_res

    if ext == ".json":
        try:
            obj = json.loads(content.decode("utf-8", errors="replace"))
            blocks: List[TextBlock] = []

            def _walk(node: Any, path: str = "Root"):
                if isinstance(node, dict):
                    for k, v in node.items():
                        _walk(v, f"{path}.{k}" if path != "Root" else str(k))
                elif isinstance(node, list):
                    for i, item in enumerate(node):
                        _walk(item, f"{path}[{i}]")
                elif isinstance(node, str) and node.strip():
                    blocks.append(TextBlock(0, path, "paragraph", node.strip()))

            _walk(obj)
            return _finalize_extraction("file", filename, Path(filename).stem, "json_structured", blocks)
        except Exception:
            pass

    if ext == ".csv":
        text_str = content.decode("utf-8", errors="replace")
        reader = csv.reader(io.StringIO(text_str))
        rows = list(reader)
        blocks = []
        headers = rows[0] if rows else []
        for idx, row in enumerate(rows[1:] if len(rows) > 1 else rows, start=1):
            if headers and len(headers) == len(row) and len(rows) > 1:
                row_txt = "; ".join(f"{h}: {v}" for h, v in zip(headers, row) if v.strip())
            else:
                row_txt = " | ".join(v.strip() for v in row if v.strip())
            if row_txt:
                blocks.append(TextBlock(0, f"Row {idx}", "table_row", row_txt))
        return _finalize_extraction("file", filename, Path(filename).stem, "csv_structured", blocks)

    # Default: plain text / markdown / rst / code
    decoded = content.decode("utf-8", errors="replace")
    res = extract_from_text(decoded, source_name=filename)
    res.source_type = "file"
    res.extractor_used = f"text_file({ext or 'plain'})"
    return res


def _try_extract_wikipedia_url(
    url: str,
    parsed: Any,
    headers: Dict[str, str],
    timeout: float,
) -> Optional[DocumentExtraction]:
    """
    Uses the official MediaWiki Action API for `*.wikipedia.org/wiki/<Title>` URLs
    per Wikimedia's API & User-Agent guidelines, avoiding HTML scraping 403s and
    returning clean article markup.
    """
    host = (parsed.netloc or "").lower()
    if not host.endswith(".wikipedia.org") or not (parsed.path or "").startswith("/wiki/"):
        return None
    page_title = unquote(parsed.path[len("/wiki/") :]).strip()
    if not page_title:
        return None

    api_url = f"https://{host}/w/api.php"
    params = {
        "action": "parse",
        "page": page_title,
        "prop": "text|displaytitle",
        "format": "json",
        "formatversion": "2",
        "redirects": "1",
    }
    api_headers = {
        "User-Agent": headers["User-Agent"],
        "Accept": "application/json",
        "Accept-Language": "en-US,en;q=0.9",
    }
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=api_headers) as client:
        resp = client.get(api_url, params=params)
        resp.raise_for_status()
        data = resp.json()

    parse_obj = data.get("parse")
    if not isinstance(parse_obj, dict) or not parse_obj.get("text"):
        err_info = (data.get("error") or {}).get("info") or "Wikipedia page not found"
        raise ValueError(f"Wikipedia API error: {err_info}")

    raw_title = str(parse_obj.get("displaytitle") or parse_obj.get("title") or page_title)
    clean_title = _clean_whitespace(BeautifulSoup(raw_title, "html.parser").get_text(" ", strip=True))
    article_html = f"<html><head><title>{clean_title}</title></head><body><article>{parse_obj['text']}</article></body></html>"
    res = _extract_html_blocks(article_html, "url", url)
    res.title = clean_title or res.title
    res.extractor_used = f"wikimedia_api+{res.extractor_used}"
    return res


def extract_from_url(url: str, timeout: float = 15.0) -> DocumentExtraction:
    """Fetches a remote URL and extracts context-preserving blocks (HTML, PDF, JSON, or text)."""
    url = (url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("URL must start with http:// or https:// and include a valid host.")

    # Compliant descriptive User-Agent (includes contact URL per Wikimedia & RFC 9110 guidelines)
    headers = {
        "User-Agent": "PremiseFactory/0.2.0 (https://github.com/PremiseFactory/PremiseFactory; symbolic-logic-workbench) httpx/python",
        "Accept": "text/html,application/xhtml+xml,application/pdf,text/plain,application/json;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    # Prefer the official MediaWiki API for Wikipedia articles
    if (parsed.netloc or "").lower().endswith(".wikipedia.org") and (parsed.path or "").startswith("/wiki/"):
        wiki_res = _try_extract_wikipedia_url(url, parsed, headers, timeout)
        if wiki_res is not None:
            return wiki_res

    # For arXiv /abs/<id> URLs, automatically upgrade to full-paper /html/<id> when available
    fetch_url = url
    arxiv_upgraded_note = ""
    if "arxiv.org" in (parsed.netloc or "").lower() and (parsed.path or "").startswith("/abs/"):
        arxiv_id = parsed.path[len("/abs/") :].strip("/")
        if arxiv_id:
            html_candidate = f"https://arxiv.org/html/{arxiv_id}"
            try:
                with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
                    probe = client.get(html_candidate)
                    if probe.status_code == 200 and b"<article" in probe.content[:65536].lower():
                        html_str = probe.content[: 8 * 1024 * 1024].decode("utf-8", errors="replace")
                        res = _extract_html_blocks(html_str, "url", html_candidate)
                        res.extractor_used = f"arxiv_html+{res.extractor_used}"
                        return res
            except Exception:
                pass
            arxiv_upgraded_note = (
                "Full arXiv HTML version was not available for this paper; extracted abstract metadata page."
            )

    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
            resp = client.get(fetch_url)
            resp.raise_for_status()
            content_type = (resp.headers.get("content-type") or "").lower()
            raw_bytes = resp.content[: 8 * 1024 * 1024]  # Cap at 8 MB
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 403:
            raise ValueError(
                f"Remote site returned HTTP 403 Forbidden for '{url}' (this host restricts automated HTTP fetches). "
                "Paste the article text into Text Input or save the page as HTML/PDF and upload it via File Upload."
            ) from exc
        raise

    if "application/pdf" in content_type or parsed.path.lower().endswith(".pdf") or raw_bytes[:5] == b"%PDF-":
        res = _extract_pdf_bytes(raw_bytes, url)
        res.source_type = "url"
        return res

    if "html" in content_type or b"<html" in raw_bytes[:512].lower():
        html_str = raw_bytes.decode("utf-8", errors="replace")
        res = _extract_html_blocks(html_str, "url", url)
        if arxiv_upgraded_note:
            res.warnings.append(arxiv_upgraded_note)
        return res

    if "application/json" in content_type or parsed.path.lower().endswith(".json"):
        res = extract_from_file("remote.json", raw_bytes)
        res.source_type = "url"
        res.source_name = url
        return res

    res = extract_from_text(raw_bytes.decode("utf-8", errors="replace"), source_name=url)
    res.source_type = "url"
    res.extractor_used = "url_plain_text"
    return res
