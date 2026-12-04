"""Tab 4: Plagiarism Risk Detection Engine (derived from plagiarism_risk_detection_backend.pkl)."""

from __future__ import annotations

import os
import re
import time
from typing import Any
from urllib.parse import quote

import numpy as np
import pymupdf
import requests
from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from .document_parser import clean_whitespace, extract_passages_with_locations
from .novelty_engine import _get_sentence_transformer, _reconstruct_openalex_abstract


MAX_PASSAGES = 18
RESULTS_PER_PASSAGE = 5
MIN_WORDS = 25

HIGH_THRESHOLD = 75
MEDIUM_THRESHOLD = 55

LEXICAL_FLAG_THRESHOLD = 0.30
NGRAM_FLAG_THRESHOLD = 0.05
SEMANTIC_FLAG_THRESHOLD = 0.82


def _make_search_query(text: str) -> str:
    words = re.findall(r"\b[A-Za-z0-9]+\b", text)
    return " ".join(words[:30])


def _calculate_ngram_overlap(text1: str, text2: str, n: int = 5) -> float:
    tokens1 = re.findall(r"\b[a-z0-9]+\b", text1.lower())
    tokens2 = re.findall(r"\b[a-z0-9]+\b", text2.lower())
    if len(tokens1) < n or len(tokens2) < n:
        return 0.0
    grams1 = {tuple(tokens1[i : i + n]) for i in range(len(tokens1) - n + 1)}
    grams2 = {tuple(tokens2[i : i + n]) for i in range(len(tokens2) - n + 1)}
    if not grams1:
        return 0.0
    return len(grams1 & grams2) / len(grams1)


def _search_s2_snippets(query: str, api_key: str | None) -> list[dict[str, Any]]:
    headers = {"Accept": "application/json", "User-Agent": "ResearchIQ/1.0"}
    if api_key:
        headers["x-api-key"] = api_key
    try:
        r = requests.get(
            "https://api.semanticscholar.org/graph/v1/snippet/search",
            params={
                "query": query,
                "limit": RESULTS_PER_PASSAGE,
                "fields": "snippet.text,snippet.section,snippet.snippetKind",
            },
            headers=headers,
            timeout=12,
        )
        if r.status_code == 200:
            return r.json().get("data", [])
    except Exception:
        pass
    return []


def _search_openalex_snippets(query: str) -> list[dict[str, Any]]:
    """Fallback passage-level reference search via OpenAlex abstracts."""
    short_q = " ".join(query.split()[:12])
    try:
        r = requests.get(
            "https://api.openalex.org/works",
            params={
                "search": short_q,
                "per-page": RESULTS_PER_PASSAGE,
                "filter": "has_abstract:true",
            },
            headers={"User-Agent": "ResearchIQ/1.0"},
            timeout=12,
        )
        if r.status_code != 200:
            return []
        out: list[dict[str, Any]] = []
        for w in r.json().get("results") or []:
            abstract = _reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
            if not abstract or len(abstract.split()) < 10:
                continue
            authors = [
                (a.get("author") or {}).get("display_name", "")
                for a in (w.get("authorships") or [])[:5]
            ]
            out.append(
                {
                    "snippet": {
                        "text": abstract,
                        "section": "Abstract",
                        "snippetKind": "abstract",
                    },
                    "paper": {
                        "title": w.get("title") or "Unknown research paper",
                        "corpusId": w.get("id"),
                        "authors": authors,
                        "url": w.get("doi") or w.get("id"),
                    },
                    "score": None,
                }
            )
        return out
    except Exception:
        return []


def run_plagiarism_analysis(
    filepath: str,
    filename: str,
    output_dir: str,
    semantic_scholar_key: str | None = None,
) -> dict[str, Any]:
    """Screen manuscript passages against published literature and annotate flagged passages."""
    ext = os.path.splitext(filepath)[1].lower()
    passages = extract_passages_with_locations(filepath, min_words=MIN_WORDS)
    if not passages:
        raise ValueError("No sufficiently long paragraphs found for plagiarism screening.")

    if len(passages) > MAX_PASSAGES:
        indices = np.linspace(0, len(passages) - 1, MAX_PASSAGES, dtype=int)
        search_passages = [passages[i] for i in indices]
    else:
        search_passages = passages

    all_matches: list[dict[str, Any]] = []
    sources_used: set[str] = set()

    passage_id_to_idx = {id(p): idx for idx, p in enumerate(passages)}

    for passage in search_passages:
        query = _make_search_query(passage["text"])
        if len(query.split()) < 8:
            continue
        snippets = []
        if semantic_scholar_key:
            snippets = _search_s2_snippets(query, semantic_scholar_key)
            if snippets:
                sources_used.add("Semantic Scholar Snippets")
        if not snippets:
            snippets = _search_openalex_snippets(query)
            if snippets:
                sources_used.add("OpenAlex Literature")
        if not snippets and not semantic_scholar_key:
            snippets = _search_s2_snippets(query, None)
            if snippets:
                sources_used.add("Semantic Scholar Snippets")

        p_idx = passage_id_to_idx[id(passage)]
        for result in snippets:
            snippet = result.get("snippet") or {}
            paper = result.get("paper") or {}
            source_text = clean_whitespace(snippet.get("text") or "")
            if len(source_text.split()) < 10:
                continue
            paper_title = paper.get("title") or "Unknown research paper"
            corpus_id = paper.get("corpusId")
            authors = paper.get("authors") or []
            if authors and isinstance(authors[0], list):
                author_names = ", ".join(str(a) for a in authors[0][:5])
            else:
                author_names = ", ".join(str(a) for a in authors[:5])
            source_url = paper.get("url") or (
                "https://www.semanticscholar.org/search?q=" + quote(paper_title)
            )
            all_matches.append(
                {
                    "passage_index": p_idx,
                    "passage": passage,
                    "source_text": source_text,
                    "paper_title": paper_title,
                    "authors": author_names,
                    "corpus_id": corpus_id,
                    "source_url": source_url,
                    "section": snippet.get("section") or "Body/Abstract",
                    "snippet_kind": snippet.get("snippetKind") or "text",
                    "api_relevance": result.get("score"),
                }
            )
        time.sleep(0.1)

    if not all_matches:
        return {
            "filename": filename,
            "total_passages": len(passages),
            "passages_searched": len(search_passages),
            "retrieved_snippets": 0,
            "matched_passages": 0,
            "flagged_passages": 0,
            "high_risk_count": 0,
            "medium_risk_count": 0,
            "low_risk_count": 0,
            "highest_similarity_indicator": 0.0,
            "overall_originality_score": 100.0,
            "sources_used": [],
            "results": [],
            "annotated_artifact": None,
            "limitations": [
                "No matching source snippets were retrieved (network unavailable or no matches found)."
            ],
            "strengths": [
                f"Extracted {len(passages)} manuscript passage(s) cleanly for similarity screening."
            ],
            "weaknesses": [
                "No external snippets were retrieved during this run (check network or API key)."
            ],
        }

    source_texts = [p["text"] for p in passages]
    reference_texts = [m["source_text"] for m in all_matches]

    st = _get_sentence_transformer()
    if st is not None:
        src_emb = st.encode(source_texts, normalize_embeddings=True)
        ref_emb = st.encode(reference_texts, normalize_embeddings=True)
        model_used = "SentenceTransformer (all-MiniLM-L6-v2)"
    else:
        sem_vec = TfidfVectorizer(
            ngram_range=(1, 2), stop_words="english", max_features=30000, sublinear_tf=True
        )
        sem_mat = sem_vec.fit_transform(source_texts + reference_texts)
        max_comp = min(sem_mat.shape) - 1
        if max_comp >= 2 and sem_mat.shape[0] > 3:
            n_comp = min(64, max_comp)
            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            dense = normalize(svd.fit_transform(sem_mat))
            src_emb = dense[: len(source_texts)]
            ref_emb = dense[len(source_texts) :]
        else:
            src_emb = normalize(sem_mat[: len(source_texts)].toarray())
            ref_emb = normalize(sem_mat[len(source_texts) :].toarray())
        model_used = "TF-IDF + LSA Semantic Projection"

    lex_vec = TfidfVectorizer(
        ngram_range=(1, 2), stop_words="english", max_features=50000, sublinear_tf=True
    )
    tfidf_matrix = lex_vec.fit_transform(source_texts + reference_texts)
    source_tfidf = tfidf_matrix[: len(source_texts)]
    reference_tfidf = tfidf_matrix[len(source_texts) :]

    best_matches: dict[int, dict[str, Any]] = {}
    for match_index, match in enumerate(all_matches):
        src_idx = match["passage_index"]
        semantic_score = float(np.clip(np.dot(src_emb[src_idx], ref_emb[match_index]), 0.0, 1.0))
        lexical_score = float(
            cosine_similarity(source_tfidf[src_idx], reference_tfidf[match_index])[0][0]
        )
        ngram_score = _calculate_ngram_overlap(
            match["passage"]["text"], match["source_text"]
        )

        combined_score = (
            0.45 * semantic_score + 0.35 * lexical_score + 0.20 * ngram_score
        ) * 100

        flagged = (
            ngram_score >= NGRAM_FLAG_THRESHOLD
            or lexical_score >= LEXICAL_FLAG_THRESHOLD
            or (semantic_score >= SEMANTIC_FLAG_THRESHOLD and lexical_score >= 0.12)
        )

        if combined_score >= HIGH_THRESHOLD:
            risk_level = "HIGH"
        elif combined_score >= MEDIUM_THRESHOLD:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        match.update(
            {
                "semantic_score": semantic_score * 100,
                "lexical_score": lexical_score * 100,
                "ngram_score": ngram_score * 100,
                "combined_score": combined_score,
                "risk_level": risk_level,
                "flagged": flagged,
            }
        )

        if src_idx not in best_matches or combined_score > best_matches[src_idx]["combined_score"]:
            best_matches[src_idx] = match

    results: list[dict[str, Any]] = []
    for match in best_matches.values():
        passage = match["passage"]
        results.append(
            {
                "Location": passage["location"],
                "Page Number": passage["page"],
                "Uploaded Passage": passage["text"],
                "Matched Research Paper": match["paper_title"],
                "Authors": match["authors"],
                "Source Section": match["section"],
                "Source Snippet": match["source_text"],
                "Semantic Similarity (%)": round(match["semantic_score"], 2),
                "Lexical Similarity (%)": round(match["lexical_score"], 2),
                "Exact Phrase Overlap (%)": round(match["ngram_score"], 2),
                "Combined Similarity Indicator (%)": round(match["combined_score"], 2),
                "Risk Level": match["risk_level"],
                "Flagged for Review": bool(match["flagged"]),
                "Source URL": match["source_url"],
                "Corpus ID": str(match["corpus_id"]) if match["corpus_id"] else "",
            }
        )

    results.sort(key=lambda x: x["Combined Similarity Indicator (%)"], reverse=True)

    flagged_list = [r for r in results if r["Flagged for Review"]]
    high_count = sum(1 for r in flagged_list if r["Risk Level"] == "HIGH")
    medium_count = sum(1 for r in flagged_list if r["Risk Level"] == "MEDIUM")
    low_count = sum(1 for r in flagged_list if r["Risk Level"] == "LOW")
    highest_indicator = (
        max(r["Combined Similarity Indicator (%)"] for r in results) if results else 0.0
    )

    # Create annotated artifact if flagged passages exist
    os.makedirs(output_dir, exist_ok=True)
    annotated_artifact = None
    if ext == ".pdf":
        out_pdf = os.path.join(output_dir, "annotated_plagiarism_report.pdf")
        with pymupdf.open(filepath) as pdf:
            for match in best_matches.values():
                if not match["flagged"]:
                    continue
                passage = match["passage"]
                page_no = passage.get("page")
                bbox = passage.get("bbox")
                if not page_no or not bbox:
                    continue
                page = pdf[page_no - 1]
                annot = page.add_highlight_annot(pymupdf.Rect(bbox))
                annot.set_colors(stroke=(1.0, 0.55, 0.0))
                annot.set_info(
                    {
                        "title": "Potential similarity detected",
                        "content": (
                            f"Possible matching source: {match['paper_title']}\n"
                            f"Risk level: {match['risk_level']}\n"
                            f"Similarity indicator: {round(match['combined_score'], 2)}%\n"
                            f"Source: {match['source_url']}"
                        ),
                    }
                )
                annot.update()
            pdf.save(out_pdf, garbage=4, deflate=True)
        annotated_artifact = "annotated_plagiarism_report.pdf"
    elif ext == ".docx":
        out_docx = os.path.join(output_dir, "annotated_plagiarism_report.docx")
        document = Document(filepath)
        orig_paras = list(document.paragraphs)
        for match in best_matches.values():
            if not match["flagged"]:
                continue
            p_idx = match["passage"].get("paragraph_index")
            if p_idx is None or p_idx >= len(orig_paras):
                continue
            para = orig_paras[p_idx]
            for run in para.runs:
                run.font.highlight_color = WD_COLOR_INDEX.YELLOW
            note = document.add_paragraph()
            note.add_run(
                f"POTENTIAL SIMILARITY MATCH: {match['paper_title']} "
                f"({round(match['combined_score'], 2)}%) - {match['source_url']}"
            )
        document.save(out_docx)
        annotated_artifact = "annotated_plagiarism_report.docx"

    avg_combined = (
        float(np.mean([r["Combined Similarity Indicator (%)"] for r in results]))
        if results
        else 0.0
    )
    originality_score = round(max(0.0, min(100.0, 100.0 - avg_combined)), 2)

    strengths: list[str] = []
    weaknesses: list[str] = []

    if originality_score >= 85:
        strengths.append(f"High originality score ({originality_score}%) across {len(search_passages)} screened passages.")
    if high_count == 0:
        strengths.append("Zero HIGH-risk plagiarism passages detected.")
    if len(flagged_list) == 0:
        strengths.append("All screened passages stayed below exact phrase and lexical flagging thresholds.")
    if not strengths:
        strengths.append(f"Screened {len(search_passages)} passages against {len(all_matches)} retrieved literature snippets.")

    if high_count > 0:
        weaknesses.append(f"{high_count} HIGH-risk passage(s) require immediate paraphrasing or explicit quotation/citation.")
    if medium_count > 0:
        weaknesses.append(f"{medium_count} MEDIUM-risk passage(s) show notable semantic or lexical overlap with published snippets.")
    if highest_indicator >= 55:
        weaknesses.append(f"Peak combined similarity reached {round(highest_indicator, 2)}% against '{results[0]['Matched Research Paper'][:70]}'.")
    if not weaknesses:
        weaknesses.append("No significant plagiarism risk weaknesses detected.")

    return {
        "filename": filename,
        "similarity_model": model_used,
        "sources_used": sorted(sources_used),
        "total_passages": len(passages),
        "passages_searched": len(search_passages),
        "retrieved_snippets": len(all_matches),
        "matched_passages": len(best_matches),
        "flagged_passages": len(flagged_list),
        "high_risk_count": high_count,
        "medium_risk_count": medium_count,
        "low_risk_count": low_count,
        "highest_similarity_indicator": round(highest_indicator, 2),
        "overall_originality_score": originality_score,
        "results": results,
        "annotated_artifact": annotated_artifact,
        "limitations": [
            "Only retrieved Semantic Scholar / OpenAlex snippets are compared.",
            "Not every published research paper is indexed or searchable.",
            "Similarity does not establish plagiarism.",
            "Properly cited quotations and common technical phrases may also produce similarity matches.",
        ],
        "strengths": strengths,
        "weaknesses": weaknesses,
    }
