"""Shared document parsing and section detection utilities for Research_IQ."""

from __future__ import annotations

import os
import re
from typing import Any

import pymupdf as fitz
from docx import Document


SECTION_ALIASES: dict[str, list[str]] = {
    "Abstract": ["abstract"],
    "Introduction": ["introduction", "background"],
    "Methodology": [
        "methodology",
        "method",
        "methods",
        "materials and methods",
        "proposed methodology",
        "proposed method",
        "research methodology",
        "experimental setup",
    ],
    "Results": [
        "results",
        "experimental results",
        "results and discussion",
        "findings",
        "evaluation",
    ],
    "Conclusion": [
        "conclusion",
        "conclusions",
        "conclusion and future work",
        "conclusions and future work",
        "summary and conclusion",
    ],
}


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def extract_raw_text(filepath: str) -> tuple[str, list[str]]:
    """Extract full text and per-page text list from PDF, DOCX, or TXT."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".pdf":
        doc = fitz.open(filepath)
        if doc.is_encrypted:
            doc.close()
            raise ValueError("Password-protected PDF is not supported.")
        pages = [page.get_text("text") for page in doc]
        doc.close()
        return "\n".join(pages), pages
    if ext == ".docx":
        doc = Document(filepath)
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        table_text: list[str] = []
        for table in doc.tables:
            for row in table.rows:
                table_text.append(" ".join(cell.text.strip() for cell in row.cells))
        combined = "\n".join(paragraphs + table_text)
        return combined, [combined]
    if ext == ".txt":
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        return text, [text]
    raise ValueError("Unsupported format. Please upload PDF, DOCX, or TXT.")


def extract_title(raw_text: str, filename: str) -> str:
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    for line in lines[:25]:
        cleaned = re.sub(r"\s+", " ", line)
        if (
            12 < len(cleaned) < 250
            and not cleaned.lower().startswith(
                ("abstract", "keywords", "doi", "http", "arxiv", "issn", "volume")
            )
        ):
            return cleaned
    return os.path.splitext(os.path.basename(filename))[0]


def normalize_heading(line: str) -> str:
    line = line.strip().lower()
    line = re.sub(r"^\d+(?:\.\d+)*\s*[\).:-]?\s*", "", line)
    line = line.strip(" :.-")
    return line


def extract_sections(document_text: str) -> dict[str, str]:
    """Detect standard academic paper sections from cleaned document text."""
    lines = document_text.splitlines()
    heading_positions: list[tuple[int, str]] = []

    for index, line in enumerate(lines):
        normalized = normalize_heading(line)
        for section, aliases in SECTION_ALIASES.items():
            if normalized in aliases:
                heading_positions.append((index, section))
                break

    heading_positions.sort(key=lambda x: x[0])
    sections: dict[str, str] = {name: "" for name in SECTION_ALIASES}

    for i, (start_line, section_name) in enumerate(heading_positions):
        if sections[section_name]:
            continue
        end_line = (
            heading_positions[i + 1][0]
            if i + 1 < len(heading_positions)
            else len(lines)
        )
        content = "\n".join(lines[start_line + 1 : end_line]).strip()
        sections[section_name] = content

    # Inline regex fallback if headings were merged into paragraphs
    flat = clean_whitespace(document_text)
    for section_name, aliases in SECTION_ALIASES.items():
        if sections[section_name]:
            continue
        for heading in aliases:
            pattern = (
                r"\b"
                + re.escape(heading)
                + r"\b\s*[:\-]?\s*(.*?)(?=\b(?:"
                + r"abstract|introduction|background|literature review|"
                + r"related work|methodology|methods|proposed method|"
                + r"materials and methods|results|discussion|"
                + r"conclusion|conclusions|references|bibliography"
                + r")\b|$)"
            )
            match = re.search(pattern, flat, re.IGNORECASE)
            if match and len(match.group(1).strip()) > 60:
                sections[section_name] = match.group(1).strip()[:6000]
                break

    return sections


def extract_passages_with_locations(
    filepath: str, min_words: int = 25
) -> list[dict[str, Any]]:
    """Extract paragraph/block passages with page & bbox metadata (excluding references)."""
    ext = os.path.splitext(filepath)[1].lower()
    passages: list[dict[str, Any]] = []
    references_started = False

    if ext == ".pdf":
        with fitz.open(filepath) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                blocks = page.get_text("blocks")
                for block in blocks:
                    if len(block) < 7 or block[6] != 0:
                        continue
                    text = clean_whitespace(block[4])
                    if not text:
                        continue
                    if re.match(
                        r"^(?:\d+\.?\s*)?(references|bibliography|works cited)\s*:?\s*$",
                        text,
                        re.IGNORECASE,
                    ):
                        references_started = True
                        continue
                    if references_started:
                        continue
                    if len(text.split()) < min_words:
                        continue
                    passages.append(
                        {
                            "text": text,
                            "location": f"Page {page_number}",
                            "page": page_number,
                            "bbox": [float(x) for x in block[:4]],
                            "paragraph_index": None,
                        }
                    )
    elif ext == ".docx":
        doc = Document(filepath)
        for index, paragraph in enumerate(doc.paragraphs):
            text = clean_whitespace(paragraph.text)
            if not text:
                continue
            if re.match(
                r"^(?:\d+\.?\s*)?(references|bibliography|works cited)\s*:?\s*$",
                text,
                re.IGNORECASE,
            ):
                references_started = True
                continue
            if references_started:
                continue
            if len(text.split()) < min_words:
                continue
            passages.append(
                {
                    "text": text,
                    "location": f"Paragraph {index + 1}",
                    "page": None,
                    "bbox": None,
                    "paragraph_index": index,
                }
            )
    else:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
        for index, para in enumerate(re.split(r"\n\s*\n", raw)):
            text = clean_whitespace(para)
            if re.match(
                r"^(?:\d+\.?\s*)?(references|bibliography|works cited)\s*:?\s*$",
                text,
                re.IGNORECASE,
            ):
                references_started = True
                continue
            if references_started:
                continue
            if len(text.split()) < min_words:
                continue
            passages.append(
                {
                    "text": text,
                    "location": f"Paragraph {index + 1}",
                    "page": None,
                    "bbox": None,
                    "paragraph_index": index,
                }
            )

    return passages
