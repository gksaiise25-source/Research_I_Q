"""Tab 1: Citation & Reference Verification Engine (compatible with citation_analysis.pkl schema)."""

from __future__ import annotations

import re
import time
from typing import Any
from urllib.parse import quote

import requests

from .document_parser import clean_whitespace, extract_raw_text


REF_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\s*[\).:-]?\s*)?(references|bibliography|works cited|literature cited)\s*:?\s*$",
    re.IGNORECASE,
)

STOP_HEADING_RE = re.compile(
    r"^\s*(?:appendix|appendices|acknowledgements?|acknowledgments?|supplementary|author contributions)\b",
    re.IGNORECASE,
)


def _extract_references_block(raw_text: str) -> tuple[str, str]:
    """Split document into (body_text, references_text)."""
    lines = raw_text.splitlines()
    ref_start = None
    for idx, line in enumerate(lines):
        if REF_HEADING_RE.match(line.strip()):
            ref_start = idx
    if ref_start is None:
        return raw_text, ""

    body = "\n".join(lines[:ref_start])
    ref_lines: list[str] = []
    for line in lines[ref_start + 1 :]:
        if STOP_HEADING_RE.match(line.strip()) and len(ref_lines) > 3:
            break
        ref_lines.append(line)
    return body, "\n".join(ref_lines)


def _split_references(ref_text: str) -> list[str]:
    """Split a bibliography block into individual reference strings."""
    if not ref_text.strip():
        return []

    # Try numbered [1] ... or 1. ... splitting first
    numbered_bracket = re.split(r"(?=(?:^|\n)\s*\[\d{1,3}\]\s+)", ref_text)
    numbered_bracket = [clean_whitespace(x) for x in numbered_bracket if len(clean_whitespace(x)) > 20]
    if len(numbered_bracket) >= 3:
        return numbered_bracket

    numbered_dot = re.split(r"(?=(?:^|\n)\s*\d{1,3}\.\s+[A-Z])", ref_text)
    numbered_dot = [clean_whitespace(x) for x in numbered_dot if len(clean_whitespace(x)) > 20]
    if len(numbered_dot) >= 3:
        return numbered_dot

    # Author (YYYY) splitting
    author_year_split = re.split(
        r"(?=(?:^|\n)\s*[A-Z][A-Za-z'\-]+(?:\s+[A-Z]{1,3}|,\s*[A-Z])[^.\n]{0,120}\((?:19|20)\d{2}[a-z]?\))",
        ref_text,
    )
    author_year_split = [
        clean_whitespace(x) for x in author_year_split if len(clean_whitespace(x)) > 25
    ]
    if len(author_year_split) >= 2:
        return author_year_split

    # Fallback: line/paragraph grouping where lines ending with year/DOI/URL or starting with capital split
    paragraphs = [clean_whitespace(p) for p in re.split(r"\n\s*\n", ref_text) if len(clean_whitespace(p)) > 25]
    if len(paragraphs) >= 2:
        return paragraphs

    lines = [clean_whitespace(l) for l in ref_text.splitlines() if len(clean_whitespace(l)) > 25]
    return lines


def _parse_reference_metadata(ref: str) -> dict[str, Any]:
    year_match = re.search(r"\b((?:19|20)\d{2})\b", ref)
    year = int(year_match.group(1)) if year_match else None

    doi_match = re.search(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b", ref)
    doi = doi_match.group(1).rstrip(".,;)") if doi_match else None

    arxiv_match = re.search(r"\barXiv[:\s]*(\d{4}\.\d{4,5})\b", ref, re.IGNORECASE)
    arxiv_id = arxiv_match.group(1) if arxiv_match else None

    # Guess title (often after (YYYY). or after authors)
    title_guess = ref
    if year_match:
        after_year = ref[year_match.end() :].lstrip(").,: ")
        parts = re.split(r"\.\s+(?=[A-Z])", after_year, maxsplit=1)
        if parts and len(parts[0]) > 12:
            title_guess = parts[0].strip()
    title_guess = re.sub(r"^\[\d+\]\s*", "", title_guess)[:220]

    return {
        "raw": ref,
        "year": year,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "title_guess": title_guess,
    }


def _extract_in_text_citations(body_text: str) -> dict[str, Any]:
    numeric_groups = re.findall(r"\[(\s*\d+(?:\s*[,–-]\s*\d+)*\s*)\]", body_text)
    numeric_indices: set[int] = set()
    for grp in numeric_groups:
        for part in re.split(r"\s*,\s*", grp.strip()):
            if "-" in part or "–" in part:
                bounds = re.split(r"\s*[-–]\s*", part)
                if len(bounds) == 2 and bounds[0].isdigit() and bounds[1].isdigit():
                    lo, hi = int(bounds[0]), int(bounds[1])
                    if 0 < lo <= hi <= 500 and (hi - lo) < 50:
                        numeric_indices.update(range(lo, hi + 1))
            elif part.isdigit():
                numeric_indices.add(int(part))

    author_year = re.findall(
        r"\([A-Z][A-Za-z'\-]+(?:\s+(?:et\s+al\.|and\s+[A-Z][A-Za-z'\-]+))?,?\s*(?:19|20)\d{2}[a-z]?\)",
        body_text,
    )
    return {
        "numeric_citations_count": len(numeric_groups),
        "unique_numeric_indices": sorted(numeric_indices),
        "author_year_citations_count": len(author_year),
        "total_in_text": len(numeric_groups) + len(author_year),
    }


def _lookup_crossref(meta: dict[str, Any]) -> dict[str, Any] | None:
    try:
        if meta["doi"]:
            url = f"https://api.crossref.org/works/{quote(meta['doi'])}"
            r = requests.get(
                url,
                headers={"User-Agent": "ResearchIQ/1.0 (mailto:researchiq@example.com)"},
                timeout=8,
            )
            if r.status_code == 200:
                msg = r.json().get("message", {})
                titles = msg.get("title") or []
                pub_year = None
                for key in ("published-print", "published-online", "issued", "created"):
                    dp = (msg.get(key) or {}).get("date-parts")
                    if dp and dp[0]:
                        pub_year = int(dp[0][0])
                        break
                return {
                    "source": "Crossref (DOI)",
                    "title": titles[0] if titles else "",
                    "year": pub_year,
                    "doi": msg.get("DOI"),
                    "url": msg.get("URL"),
                }

        query = meta["title_guess"] or meta["raw"][:180]
        r = requests.get(
            "https://api.crossref.org/works",
            params={"query.bibliographic": query, "rows": 1},
            headers={"User-Agent": "ResearchIQ/1.0 (mailto:researchiq@example.com)"},
            timeout=8,
        )
        if r.status_code == 200:
            items = (r.json().get("message") or {}).get("items") or []
            if items:
                item = items[0]
                score = item.get("score", 0)
                if score >= 25:
                    titles = item.get("title") or []
                    pub_year = None
                    for key in ("published-print", "published-online", "issued"):
                        dp = (item.get(key) or {}).get("date-parts")
                        if dp and dp[0]:
                            pub_year = int(dp[0][0])
                            break
                    return {
                        "source": "Crossref",
                        "title": titles[0] if titles else "",
                        "year": pub_year,
                        "doi": item.get("DOI"),
                        "url": item.get("URL"),
                    }
    except Exception:
        pass
    return None


def _lookup_openalex(meta: dict[str, Any]) -> dict[str, Any] | None:
    try:
        query = meta["title_guess"] or meta["raw"][:180]
        r = requests.get(
            "https://api.openalex.org/works",
            params={"search": query[:150], "per-page": 1},
            headers={"User-Agent": "ResearchIQ/1.0"},
            timeout=8,
        )
        if r.status_code == 200:
            results = r.json().get("results") or []
            if results:
                w = results[0]
                title = w.get("title") or ""
                # Check basic token overlap so unrelated hits are rejected
                q_tokens = set(re.findall(r"[a-z]{4,}", query.lower()))
                t_tokens = set(re.findall(r"[a-z]{4,}", title.lower()))
                overlap = len(q_tokens & t_tokens) / max(1, min(len(q_tokens), len(t_tokens)))
                if overlap >= 0.45:
                    return {
                        "source": "OpenAlex",
                        "title": title,
                        "year": w.get("publication_year"),
                        "doi": (w.get("doi") or "").replace("https://doi.org/", "") or None,
                        "url": w.get("id"),
                    }
    except Exception:
        pass
    return None


def _lookup_semantic_scholar(
    meta: dict[str, Any], api_key: str | None
) -> dict[str, Any] | None:
    try:
        headers = {"User-Agent": "ResearchIQ/1.0"}
        if api_key:
            headers["x-api-key"] = api_key
        query = meta["title_guess"] or meta["raw"][:180]
        r = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={"query": query[:180], "limit": 1, "fields": "title,year,url,externalIds"},
            headers=headers,
            timeout=8,
        )
        if r.status_code == 200:
            data = r.json().get("data") or []
            if data:
                p = data[0]
                title = p.get("title") or ""
                q_tokens = set(re.findall(r"[a-z]{4,}", query.lower()))
                t_tokens = set(re.findall(r"[a-z]{4,}", title.lower()))
                overlap = len(q_tokens & t_tokens) / max(1, min(len(q_tokens), len(t_tokens)))
                if overlap >= 0.45:
                    ext_ids = p.get("externalIds") or {}
                    return {
                        "source": "Semantic Scholar",
                        "title": title,
                        "year": p.get("year"),
                        "doi": ext_ids.get("DOI"),
                        "url": p.get("url"),
                    }
    except Exception:
        pass
    return None


def run_citation_analysis(
    filepath: str,
    filename: str,
    semantic_scholar_key: str | None = None,
    verify_online: bool = True,
) -> dict[str, Any]:
    """Verify bibliography references and in-text citations."""
    raw_text, _ = extract_raw_text(filepath)
    body_text, ref_text = _extract_references_block(raw_text)
    references = _split_references(ref_text)
    in_text = _extract_in_text_citations(body_text)

    findings: list[dict[str, str]] = []
    verified_refs: list[dict[str, Any]] = []
    max_verify = min(len(references), 25)

    verified_count = 0
    mismatch_count = 0
    not_found_count = 0
    network_available = False

    if verify_online and references:
        try:
            probe = requests.get("https://api.crossref.org/works?rows=0", timeout=4)
            network_available = probe.status_code < 500
        except Exception:
            try:
                probe2 = requests.get("https://api.openalex.org/works?per-page=1", timeout=4)
                network_available = probe2.status_code < 500
            except Exception:
                network_available = False

    for idx, ref in enumerate(references[:max_verify]):
        meta = _parse_reference_metadata(ref)
        match = None
        if verify_online and network_available:
            if semantic_scholar_key:
                match = _lookup_semantic_scholar(meta, semantic_scholar_key)
            if not match:
                match = _lookup_crossref(meta)
            if not match:
                match = _lookup_openalex(meta)
            time.sleep(0.08)

        status = "Unverified (Offline)"
        matched_title = None
        matched_year = None
        matched_source = None
        matched_url = None

        if not verify_online:
            status = "Format Checked"
        elif not network_available:
            status = "Unverified (Offline)"
        elif match:
            matched_title = match.get("title")
            matched_year = match.get("year")
            matched_source = match.get("source")
            matched_url = match.get("url")
            if meta["year"] and matched_year and abs(int(meta["year"]) - int(matched_year)) > 1:
                status = "Metadata Mismatch"
                mismatch_count += 1
                findings.append(
                    {
                        "Category": "Reference Metadata Mismatch",
                        "Severity": "High",
                        "Reference": ref[:350],
                        "Issues": f"Publication year mismatch (cited {meta['year']} vs indexed {matched_year}).",
                        "Recommended Action": "Verify the title, author, year and DOI against the original publication.",
                    }
                )
            else:
                status = "Verified"
                verified_count += 1
        else:
            status = "Not Found"
            not_found_count += 1
            findings.append(
                {
                    "Category": "Reference Verification",
                    "Severity": "Medium",
                    "Reference": ref[:350],
                    "Issues": "Reference was not found in Semantic Scholar / Crossref / OpenAlex.",
                    "Recommended Action": "Manually verify the reference using the publisher's website or another scholarly database.",
                }
            )

        if not meta["year"]:
            findings.append(
                {
                    "Category": "Reference Completeness",
                    "Severity": "Medium",
                    "Reference": ref[:350],
                    "Issues": "Missing or unrecognized publication year.",
                    "Recommended Action": "Add a clear 4-digit publication year to this reference.",
                }
            )
        if not meta["doi"] and not meta["arxiv_id"] and "http" not in ref.lower():
            findings.append(
                {
                    "Category": "Reference Completeness",
                    "Severity": "Low",
                    "Reference": ref[:350],
                    "Issues": "No DOI, arXiv ID, or persistent URL included.",
                    "Recommended Action": "Include a DOI or stable URL when available for traceability.",
                }
            )

        verified_refs.append(
            {
                "index": idx + 1,
                "reference": ref,
                "cited_year": meta["year"],
                "doi": meta["doi"],
                "status": status,
                "matched_source": matched_source,
                "matched_title": matched_title,
                "matched_year": matched_year,
                "matched_url": matched_url,
            }
        )

    # Check numeric citation bounds if numeric citations were used
    if in_text["unique_numeric_indices"] and references:
        out_of_range = [i for i in in_text["unique_numeric_indices"] if i > len(references)]
        if out_of_range:
            findings.append(
                {
                    "Category": "In-Text Citation Alignment",
                    "Severity": "High",
                    "Reference": f"In-text citations {out_of_range}",
                    "Issues": f"Numeric citation(s) {out_of_range} exceed parsed bibliography count ({len(references)}).",
                    "Recommended Action": "Ensure every in-text numeric citation maps to an entry in the References section.",
                }
            )

    if not references:
        findings.append(
            {
                "Category": "Bibliography Detection",
                "Severity": "High",
                "Reference": "No References section detected",
                "Issues": "Could not locate a References or Bibliography section.",
                "Recommended Action": "Add a clearly labelled References section with properly formatted citations.",
            }
        )

    high_count = sum(1 for f in findings if f["Severity"] == "High")
    medium_count = sum(1 for f in findings if f["Severity"] == "Medium")
    low_count = sum(1 for f in findings if f["Severity"] == "Low")

    checked = max(1, max_verify)
    if references:
        raw_score = 100.0 - (high_count * 12.0 + medium_count * 5.0 + low_count * 1.5)
        if verify_online and verified_count > 0:
            raw_score = (verified_count / checked) * 70.0 + max(0.0, 30.0 - high_count * 8.0 - medium_count * 3.0)
        citation_health_score = round(max(0.0, min(100.0, raw_score)), 2)
    else:
        citation_health_score = 0.0

    strengths: list[str] = []
    weaknesses: list[str] = []

    if references:
        strengths.append(f"Parsed {len(references)} bibliography reference(s) and {in_text['total_in_text']} in-text citation(s).")
    if verified_count > 0:
        strengths.append(f"{verified_count} reference(s) verified against scholarly indexes (Crossref / OpenAlex / Semantic Scholar).")
    if mismatch_count == 0 and references:
        strengths.append("No publication year or metadata mismatches detected among verified references.")
    if high_count == 0 and references:
        strengths.append("No high-severity citation alignment or bibliography errors found.")
    if not strengths:
        strengths.append("Citation audit completed and flagged issues are categorized for review.")

    if not references:
        weaknesses.append("No References or Bibliography section was detected.")
    if mismatch_count > 0:
        weaknesses.append(f"{mismatch_count} reference(s) show publication year/metadata mismatches.")
    if not_found_count > 0:
        weaknesses.append(f"{not_found_count} reference(s) could not be matched in queried databases and need manual verification.")
    if low_count > 0:
        weaknesses.append(f"{low_count} reference(s) lack a DOI, arXiv ID, or persistent URL.")
    if not network_available and verify_online and references:
        weaknesses.append("Online reference verification could not reach Crossref/OpenAlex during this run.")
    if not weaknesses:
        weaknesses.append("No significant citation weaknesses detected.")

    return {
        "filename": filename,
        "total_references": len(references),
        "references_checked": max_verify,
        "verified_count": verified_count,
        "mismatch_count": mismatch_count,
        "not_found_count": not_found_count,
        "in_text_citations": in_text,
        "high_severity_issues": high_count,
        "medium_severity_issues": medium_count,
        "low_severity_issues": low_count,
        "citation_health_score": citation_health_score,
        "findings": findings,
        "references": verified_refs,
        "network_verified": verify_online and network_available,
        "strengths": strengths,
        "weaknesses": weaknesses,
    }
