"""Tab 3: Novelty Analysis Engine (derived from novelty_analysis_backend_v2.pkl)."""

from __future__ import annotations

import importlib
import re
import time
from collections import Counter
from typing import Any

import numpy as np
import requests
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from .document_parser import (
    clean_whitespace,
    extract_raw_text,
    extract_sections,
    extract_title,
)


MAX_RESULTS_PER_QUERY = 15
MAX_PAPERS = 40

_ST_MODEL = None


def _get_sentence_transformer():
    global _ST_MODEL
    if _ST_MODEL is not None:
        return _ST_MODEL
    try:
        st_mod = importlib.import_module("sentence_transformers")
        _ST_MODEL = st_mod.SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return _ST_MODEL
    except Exception:
        return None


def _compute_semantic_similarity_matrix(
    section_texts: list[str], paper_abstracts: list[str]
) -> tuple[np.ndarray, str]:
    """Use SentenceTransformer if available, else TF-IDF + LSA + char-ngram semantic ensemble."""
    st = _get_sentence_transformer()
    if st is not None:
        sec_emb = st.encode(section_texts, convert_to_numpy=True, normalize_embeddings=True)
        pap_emb = st.encode(paper_abstracts, convert_to_numpy=True, normalize_embeddings=True)
        return cosine_similarity(sec_emb, pap_emb), "SentenceTransformer (all-MiniLM-L6-v2)"

    all_docs = section_texts + paper_abstracts
    word_vec = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), sublinear_tf=True, max_features=20000
    )
    tfidf_w = word_vec.fit_transform(all_docs)
    n_sec = len(section_texts)
    word_sim = cosine_similarity(tfidf_w[:n_sec], tfidf_w[n_sec:])

    # LSA semantic concept projection
    max_comp = min(tfidf_w.shape) - 1
    if max_comp >= 2 and tfidf_w.shape[0] > 3:
        n_components = min(64, max_comp)
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        lsa = normalize(svd.fit_transform(tfidf_w))
        lsa_sim = np.clip(cosine_similarity(lsa[:n_sec], lsa[n_sec:]), 0.0, 1.0)
        combined = 0.55 * lsa_sim + 0.45 * word_sim
    else:
        combined = word_sim

    return np.clip(combined, 0.0, 1.0), "TF-IDF + LSA Semantic Projection"


def _extract_keywords(text: str, top_n: int = 12) -> list[str]:
    clean = re.sub(r"[^a-zA-Z\s]", " ", text).lower()
    clean = re.sub(r"\s+", " ", clean).strip()
    if not clean:
        return []
    vectorizer = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 3), max_features=1000
    )
    matrix = vectorizer.fit_transform([clean])
    scores = matrix.toarray()[0]
    terms = vectorizer.get_feature_names_out()
    ranked = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)
    return [word for word, score in ranked[:top_n] if score > 0]


def _generate_queries(title: str, abstract: str, keywords: list[str]) -> list[str]:
    queries: list[str] = []
    if title:
        queries.append(title[:180])
    if keywords:
        queries.append(" ".join(keywords[:6]))
        queries.append(" ".join(keywords[:10]))
    if abstract:
        abstract_words = re.findall(r"\b[a-zA-Z]{4,}\b", abstract.lower())
        common = [w for w, _ in Counter(abstract_words).most_common(8)]
        if common:
            queries.append(" ".join(common))
    return list(dict.fromkeys([q for q in queries if q.strip()]))


def _reconstruct_openalex_abstract(inv_index: dict[str, list[int]] | None) -> str:
    if not inv_index or not isinstance(inv_index, dict):
        return ""
    pos_word: dict[int, str] = {}
    for word, positions in inv_index.items():
        for p in positions:
            pos_word[p] = word
    if not pos_word:
        return ""
    return " ".join(pos_word[i] for i in sorted(pos_word))


def _search_semantic_scholar(query: str, api_key: str | None) -> list[dict[str, Any]]:
    headers = {"User-Agent": "ResearchNoveltyAnalyzer/1.0"}
    if api_key:
        headers["x-api-key"] = api_key
    params = {
        "query": query,
        "limit": MAX_RESULTS_PER_QUERY,
        "fields": "title,abstract,year,url,authors,citationCount,venue,publicationDate",
    }
    try:
        r = requests.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            headers=headers,
            params=params,
            timeout=15,
        )
        if r.status_code == 429:
            time.sleep(1.5)
            r = requests.get(
                "https://api.semanticscholar.org/graph/v1/paper/search",
                headers=headers,
                params=params,
                timeout=15,
            )
        if r.status_code == 200:
            return r.json().get("data", [])
    except Exception:
        pass
    return []


def _search_openalex(query: str) -> list[dict[str, Any]]:
    try:
        r = requests.get(
            "https://api.openalex.org/works",
            params={
                "search": query[:160],
                "per-page": MAX_RESULTS_PER_QUERY,
                "filter": "has_abstract:true",
            },
            headers={"User-Agent": "ResearchIQ/1.0"},
            timeout=15,
        )
        if r.status_code != 200:
            return []
        out: list[dict[str, Any]] = []
        for w in r.json().get("results") or []:
            abstract = _reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
            if not abstract:
                continue
            authors = [
                {"name": (a.get("author") or {}).get("display_name", "")}
                for a in (w.get("authorships") or [])[:5]
            ]
            venue = ((w.get("primary_location") or {}).get("source") or {}).get("display_name")
            out.append(
                {
                    "paperId": w.get("id"),
                    "title": w.get("title") or "Unknown",
                    "abstract": abstract,
                    "year": w.get("publication_year"),
                    "url": w.get("doi") or w.get("id"),
                    "authors": authors,
                    "citationCount": w.get("cited_by_count"),
                    "venue": venue or "OpenAlex Indexed",
                }
            )
        return out
    except Exception:
        return []


def _classify_novelty(score: float) -> str:
    if score >= 75:
        return "Higher estimated novelty"
    if score >= 50:
        return "Moderate estimated novelty"
    if score >= 30:
        return "Potential overlap with existing research"
    return "High similarity with retrieved research"


def _generate_recommendations(
    novelty_score: float,
    section_scores: dict[str, float],
    top_results: list[dict[str, Any]],
) -> list[str]:
    recommendations: list[str] = []
    if novelty_score >= 75:
        recommendations.append(
            "The submitted paper shows relatively low semantic overlap with retrieved papers. Verify the claimed contribution through a deeper literature review."
        )
    elif novelty_score >= 50:
        recommendations.append(
            "Some research overlap exists. Clearly explain the differences in your research objectives and contributions."
        )
    else:
        recommendations.append(
            "Substantial semantic overlap was detected. Investigate whether your proposed contribution differs meaningfully from existing work."
        )

    if section_scores.get("Methodology", 0) > 70:
        recommendations.append(
            "Review the methodology section carefully. Compare your algorithms, techniques and experimental design with related publications."
        )
    if section_scores.get("Abstract", 0) > 70:
        recommendations.append(
            "Clarify the unique problem statement and contribution in the abstract."
        )
    if top_results:
        recommendations.append(
            "Read the top matching research papers and create a comparison table showing differences in objectives, methodology, datasets and results."
        )
    recommendations.append(
        "Conduct a separate patent and prior-art search before making any patentability claims."
    )
    return recommendations


def run_novelty_analysis(
    filepath: str,
    filename: str,
    semantic_scholar_key: str | None = None,
) -> dict[str, Any]:
    """Compare uploaded paper sections against published papers in Semantic Scholar / OpenAlex."""
    raw_text, _ = extract_raw_text(filepath)
    research_text = clean_whitespace(raw_text)
    if len(research_text) < 200:
        raise ValueError("Insufficient text extracted from document.")

    title = extract_title(raw_text, filename)
    sec_map = extract_sections(raw_text)

    abstract = sec_map.get("Abstract") or research_text[:2500]
    introduction = sec_map.get("Introduction") or ""
    methodology = sec_map.get("Methodology") or introduction or abstract
    conclusion = sec_map.get("Conclusion") or abstract

    keywords = _extract_keywords(abstract + " " + introduction)
    search_queries = _generate_queries(title, abstract, keywords)

    all_papers: dict[str, dict[str, Any]] = {}
    sources_used: set[str] = set()

    for query in search_queries:
        if semantic_scholar_key:
            s2_results = _search_semantic_scholar(query, semantic_scholar_key)
            for paper in s2_results:
                pid = paper.get("paperId")
                if pid and paper.get("abstract"):
                    all_papers[pid] = paper
                    sources_used.add("Semantic Scholar")
        if len(all_papers) < MAX_PAPERS:
            oa_results = _search_openalex(query)
            for paper in oa_results:
                pid = paper.get("paperId")
                if pid and paper.get("abstract") and pid not in all_papers:
                    all_papers[pid] = paper
                    sources_used.add("OpenAlex")
        if not semantic_scholar_key and len(all_papers) < 15:
            s2_results = _search_semantic_scholar(query, None)
            for paper in s2_results:
                pid = paper.get("paperId")
                if pid and paper.get("abstract") and pid not in all_papers:
                    all_papers[pid] = paper
                    sources_used.add("Semantic Scholar")
        if len(all_papers) >= MAX_PAPERS:
            break
        time.sleep(0.15)

    papers = list(all_papers.values())[:MAX_PAPERS]

    sections = {
        k: v
        for k, v in {
            "Abstract": abstract,
            "Introduction": introduction,
            "Methodology": methodology,
            "Conclusion": conclusion,
        }.items()
        if v and len(v.strip()) > 50
    }

    if not papers:
        return {
            "research_title": title,
            "filename": filename,
            "papers_retrieved": 0,
            "sources_used": list(sources_used),
            "similarity_model": "Unavailable (no papers retrieved)",
            "highest_similarity": 0.0,
            "average_top_5_similarity": 0.0,
            "combined_similarity_estimate": 0.0,
            "estimated_novelty_indicator": 0.0,
            "classification": "Unable to retrieve published papers (check internet/API access)",
            "section_wise_similarity": {k: 0.0 for k in sections},
            "keywords": keywords,
            "search_queries": search_queries,
            "similar_papers": [],
            "recommendations": [
                "No published abstracts were retrieved from OpenAlex or Semantic Scholar. Check network connectivity or supply a Semantic Scholar API key in Settings."
            ],
            "limitations": [
                "No papers retrieved during this run.",
            ],
            "strengths": [
                "Extracted paper sections and TF-IDF keywords cleanly for literature comparison."
            ],
            "weaknesses": [
                "Could not retrieve published papers online to benchmark novelty."
            ],
        }

    section_names = list(sections.keys())
    section_texts = list(sections.values())
    paper_abstracts = [p["abstract"] for p in papers]

    sim_matrix, model_used = _compute_semantic_similarity_matrix(
        section_texts, paper_abstracts
    )

    section_scores: dict[str, float] = {}
    for i, sec_name in enumerate(section_names):
        section_scores[sec_name] = round(float(np.max(sim_matrix[i])) * 100, 2)

    if "Abstract" in section_names:
        abs_idx = section_names.index("Abstract")
        paper_similarities = sim_matrix[abs_idx] * 100
    else:
        paper_similarities = np.max(sim_matrix, axis=0) * 100

    highest_similarity = float(np.max(paper_similarities))
    top_five = np.sort(paper_similarities)[-min(5, len(paper_similarities)) :]
    average_top_similarity = float(np.mean(top_five))
    combined_similarity = 0.70 * highest_similarity + 0.30 * average_top_similarity
    novelty_score = max(0.0, min(100.0, 100.0 - combined_similarity))
    novelty_status = _classify_novelty(novelty_score)

    ranked_indices = np.argsort(paper_similarities)[::-1]
    top_results: list[dict[str, Any]] = []
    for index in ranked_indices[:10]:
        paper = papers[index]
        authors = paper.get("authors") or []
        author_names = [a.get("name", "") for a in authors[:5] if a.get("name")]
        top_results.append(
            {
                "Title": paper.get("title", "Unknown"),
                "Year": paper.get("year"),
                "Similarity_Percentage": round(float(paper_similarities[index]), 2),
                "Authors": ", ".join(author_names),
                "Venue": paper.get("venue") or "N/A",
                "Citation_Count": paper.get("citationCount"),
                "URL": paper.get("url"),
                "Abstract": paper.get("abstract", ""),
            }
        )

    recommendations = _generate_recommendations(
        novelty_score, section_scores, top_results
    )

    strengths: list[str] = []
    weaknesses: list[str] = []

    if novelty_score >= 70:
        strengths.append(f"High estimated novelty indicator ({round(novelty_score, 2)}%) against {len(papers)} retrieved papers.")
    elif novelty_score >= 50:
        strengths.append(f"Moderate novelty indicator ({round(novelty_score, 2)}%) showing distinct differentiation from most retrieved work.")
    if section_scores.get("Methodology", 100) < 60:
        strengths.append("Methodology section shows low semantic overlap with existing abstracts.")
    if len(keywords) >= 6:
        strengths.append(f"Clear thematic focus captured by {len(keywords)} extracted key phrases.")
    if not strengths:
        strengths.append(f"Benchmarked across {len(papers)} published abstracts from {', '.join(sorted(sources_used)) or 'literature indexes'}.")

    if highest_similarity >= 70:
        weaknesses.append(f"High peak similarity ({round(highest_similarity, 2)}%) with '{top_results[0]['Title'][:70]}'.")
    if section_scores.get("Abstract", 0) >= 70:
        weaknesses.append("Abstract shows high semantic overlap with existing work; sharpen your unique contribution statement.")
    if section_scores.get("Methodology", 0) >= 70:
        weaknesses.append("Methodology overlaps closely with retrieved papers; clarify algorithmic or experimental differences.")
    if novelty_score < 50:
        weaknesses.append(f"Low estimated novelty ({round(novelty_score, 2)}%) indicates potential overlap with prior literature.")
    if not weaknesses:
        weaknesses.append("No major novelty overlap risks detected among retrieved abstracts.")

    return {
        "research_title": title,
        "filename": filename,
        "papers_retrieved": len(papers),
        "sources_used": sorted(sources_used),
        "similarity_model": model_used,
        "highest_similarity": round(highest_similarity, 2),
        "average_top_5_similarity": round(average_top_similarity, 2),
        "combined_similarity_estimate": round(combined_similarity, 2),
        "estimated_novelty_indicator": round(novelty_score, 2),
        "classification": novelty_status,
        "section_wise_similarity": section_scores,
        "keywords": keywords,
        "search_queries": search_queries,
        "similar_papers": top_results,
        "recommendations": recommendations,
        "limitations": [
            "Published paper search results are not the entire published research corpus.",
            "Comparison is against retrieved paper abstracts, not necessarily full-text papers.",
            "Semantic similarity is not proof of plagiarism.",
            "The novelty indicator is a heuristic, not a scientifically validated novelty or patentability score.",
        ],
        "strengths": strengths,
        "weaknesses": weaknesses,
    }
