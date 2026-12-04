"""Research_IQ: Pre-Publication Research Paper Testing & Validation Platform."""

from __future__ import annotations

import csv
import io
import json
import os
import pickle
import shutil
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from engines.ai_research_chatbot import (
    answer_question,
    build_paper_context,
    compute_readiness_summary,
)
from engines.citation_engine import run_citation_analysis
from engines.grammar_engine import run_grammar_analysis
from engines.novelty_engine import run_novelty_analysis
from engines.plagiarism_engine import run_plagiarism_analysis
from engines.quality_engine import run_quality_analysis
from engines.technical_review_engine import run_technical_review


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RUNS_DIR = os.path.join(BASE_DIR, "runs")
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(RUNS_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

app = FastAPI(title="Research_IQ", version="1.0.0")

# In-memory store backed by runs/<run_id>/results.json
RUN_STORE: dict[str, dict[str, Any]] = {}


class ChatRequest(BaseModel):
    run_id: str
    question: str
    history: list[dict[str, str]] = []
    gemini_key: str | None = None
    openai_key: str | None = None


class RerunTabRequest(BaseModel):
    semantic_scholar_key: str | None = None
    verify_citations_online: bool = True


def _save_run(run_id: str, payload: dict[str, Any]) -> None:
    RUN_STORE[run_id] = payload
    run_dir = os.path.join(RUNS_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def _get_run(run_id: str) -> dict[str, Any]:
    if run_id in RUN_STORE:
        return RUN_STORE[run_id]
    results_path = os.path.join(RUNS_DIR, run_id, "results.json")
    if os.path.exists(results_path):
        with open(results_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        RUN_STORE[run_id] = data
        return data
    raise HTTPException(status_code=404, detail="Analysis session not found.")


def _safe_run(fn, *args, **kwargs) -> dict[str, Any]:
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        return {"error": str(exc), "traceback": traceback.format_exc()}


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/pkl-info")
def get_pkl_info() -> dict[str, Any]:
    """Inspect connected .pkl files in data/ and return feature metadata."""
    mapping = [
        ("Tab 1: Citation Analysis", "citation_analysis.pkl"),
        ("Tab 2: Grammar & Style Analysis", "grammar_analysis_(1).pkl"),
        ("Tab 3: Novelty Analysis", "novelty_analysis_backend_v2.pkl"),
        ("Tab 4: Plagiarism Risk Detection", "plagiarism_risk_detection_backend.pkl"),
        ("Tab 5: Automated Technical Review", "automated_technical_review.pkl"),
        ("Tab 6: Figure, Table & Quality Analysis", "research_paper_quality_analysis.pkl"),
        ("Tab 7: AI Research Intelligence Chatbot", "AI_Research_Intelligence_Chatbot.pkl"),
    ]
    items = []
    for tab_name, fname in mapping:
        path = os.path.join(DATA_DIR, fname)
        info: dict[str, Any] = {
            "tab": tab_name,
            "filename": fname,
            "present": os.path.exists(path),
            "size_bytes": os.path.getsize(path) if os.path.exists(path) else 0,
            "kind": "unknown",
        }
        if os.path.exists(path):
            try:
                with open(path, "rb") as f:
                    obj = pickle.load(f)
                if isinstance(obj, pd.DataFrame):
                    info["kind"] = f"DataFrame ({obj.shape[0]} rows × {obj.shape[1]} cols)"
                elif isinstance(obj, dict) and obj.get("package_type") == "python_source_code_bundle":
                    info["kind"] = f"Source Bundle ({obj.get('source_filename')})"
                elif isinstance(obj, dict) and "knowledge_chunks" in obj:
                    info["kind"] = f"RAG Bundle ({len(obj['knowledge_chunks'])} chunks, {obj.get('gemini_model', 'gemini-2.5-flash')})"
                else:
                    info["kind"] = type(obj).__name__
            except Exception as e:
                info["kind"] = f"Error: {e}"
        items.append(info)
    return {"connected_modules": items}


@app.post("/api/analyze")
async def analyze_paper(
    file: UploadFile = File(...),
    semantic_scholar_key: str = Form(""),
    verify_citations_online: bool = Form(True),
) -> JSONResponse:
    """Upload a PDF/DOCX/TXT research paper and run all 6 pre-publication analyses."""
    filename = file.filename or "uploaded_paper.pdf"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in {".pdf", ".docx", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload a PDF, DOCX, or TXT research paper.",
        )

    run_id = uuid.uuid4().hex[:12]
    run_dir = os.path.join(RUNS_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)
    saved_path = os.path.join(run_dir, filename)

    with open(saved_path, "wb") as out:
        shutil.copyfileobj(file.file, out)

    s2_key = semantic_scholar_key.strip() or None

    # Execute the 6 independent feature engines concurrently
    with ThreadPoolExecutor(max_workers=6) as pool:
        f_cit = pool.submit(
            _safe_run, run_citation_analysis, saved_path, filename, s2_key, verify_citations_online
        )
        f_gram = pool.submit(_safe_run, run_grammar_analysis, saved_path, filename)
        f_nov = pool.submit(_safe_run, run_novelty_analysis, saved_path, filename, s2_key)
        f_plag = pool.submit(
            _safe_run, run_plagiarism_analysis, saved_path, filename, run_dir, s2_key
        )
        f_tech = pool.submit(_safe_run, run_technical_review, saved_path, filename)
        f_qual = pool.submit(
            _safe_run, run_quality_analysis, saved_path, filename, run_dir
        )

        analyses = {
            "citation": f_cit.result(),
            "grammar": f_gram.result(),
            "novelty": f_nov.result(),
            "plagiarism": f_plag.result(),
            "technical_review": f_tech.result(),
            "quality": f_qual.result(),
        }

    readiness = compute_readiness_summary(
        {k: (v if "error" not in v else {}) for k, v in analyses.items()}
    )
    paper_context = _safe_run(build_paper_context, saved_path, filename)

    payload = {
        "run_id": run_id,
        "filename": filename,
        "filepath": saved_path,
        "is_sample": False,
        "analyses": analyses,
        "readiness": readiness,
        "paper_context": paper_context if "error" not in paper_context else {},
    }
    _save_run(run_id, payload)
    return JSONResponse(payload)


@app.post("/api/analyze/{run_id}/{tab}")
def rerun_single_tab(run_id: str, tab: str, req: RerunTabRequest) -> JSONResponse:
    run_data = _get_run(run_id)
    filepath = run_data.get("filepath")
    filename = run_data.get("filename", "paper.pdf")
    if not filepath or not os.path.exists(filepath):
        raise HTTPException(status_code=400, detail="Original uploaded file not available for re-run.")

    run_dir = os.path.join(RUNS_DIR, run_id)
    s2_key = (req.semantic_scholar_key or "").strip() or None

    if tab == "citation":
        res = _safe_run(
            run_citation_analysis, filepath, filename, s2_key, req.verify_citations_online
        )
    elif tab == "grammar":
        res = _safe_run(run_grammar_analysis, filepath, filename)
    elif tab == "novelty":
        res = _safe_run(run_novelty_analysis, filepath, filename, s2_key)
    elif tab == "plagiarism":
        res = _safe_run(run_plagiarism_analysis, filepath, filename, run_dir, s2_key)
    elif tab == "technical_review":
        res = _safe_run(run_technical_review, filepath, filename)
    elif tab == "quality":
        res = _safe_run(run_quality_analysis, filepath, filename, run_dir)
    else:
        raise HTTPException(status_code=404, detail="Unknown analysis tab.")

    run_data["analyses"][tab] = res
    run_data["readiness"] = compute_readiness_summary(
        {k: (v if "error" not in v else {}) for k, v in run_data["analyses"].items()}
    )
    _save_run(run_id, run_data)
    return JSONResponse({"tab": tab, "result": res, "readiness": run_data["readiness"]})


@app.get("/api/sample")
def load_sample_analysis() -> JSONResponse:
    """Load pre-analyzed results directly from the uploaded citation & grammar .pkl files + matched demo analyses."""
    run_id = "sample_pkl_demo"
    cit_path = os.path.join(DATA_DIR, "citation_analysis.pkl")
    gram_path = os.path.join(DATA_DIR, "grammar_analysis_(1).pkl")

    citation_findings = []
    if os.path.exists(cit_path):
        df_cit = pd.read_pickle(cit_path)
        citation_findings = df_cit.fillna("").to_dict(orient="records")

    grammar_issues = []
    if os.path.exists(gram_path):
        df_gram = pd.read_pickle(gram_path)
        grammar_issues = df_gram.fillna("").to_dict(orient="records")

    by_type: dict[str, int] = {}
    by_priority: dict[str, int] = {}
    for row in grammar_issues:
        et = str(row.get("Error Type", "other"))
        pr = str(row.get("Priority", "Medium"))
        by_type[et] = by_type.get(et, 0) + 1
        by_priority[pr] = by_priority.get(pr, 0) + 1

    high_cit = sum(1 for f in citation_findings if f.get("Severity") == "High")
    med_cit = sum(1 for f in citation_findings if f.get("Severity") == "Medium")

    analyses = {
        "citation": {
            "filename": "Sample_AI_Scientometrics_Paper.pdf (from citation_analysis.pkl)",
            "total_references": 42,
            "references_checked": 42,
            "verified_count": 37,
            "mismatch_count": high_cit,
            "not_found_count": med_cit,
            "in_text_citations": {
                "numeric_citations_count": 12,
                "unique_numeric_indices": list(range(1, 13)),
                "author_year_citations_count": 34,
                "total_in_text": 46,
            },
            "high_severity_issues": high_cit,
            "medium_severity_issues": med_cit,
            "low_severity_issues": 0,
            "citation_health_score": 76.5,
            "findings": citation_findings,
            "references": [
                {
                    "index": i + 1,
                    "reference": f.get("Reference", ""),
                    "cited_year": None,
                    "doi": None,
                    "status": "Metadata Mismatch" if f.get("Severity") == "High" else "Not Found",
                    "matched_source": "Semantic Scholar (.pkl)",
                    "matched_title": None,
                    "matched_year": None,
                    "matched_url": None,
                }
                for i, f in enumerate(citation_findings)
            ],
            "network_verified": True,
            "strengths": [
                "Parsed 42 references and 46 in-text citations cleanly.",
                "37 references verified against indexed scholarly records.",
            ],
            "weaknesses": [
                f"{high_cit} reference(s) show publication year/metadata mismatches.",
                f"{med_cit} reference(s) were not found in Semantic Scholar and require manual verification.",
            ],
        },
        "grammar": {
            "filename": "Sample_AI_Scientometrics_Paper.pdf (from grammar_analysis_(1).pkl)",
            "paragraphs_analyzed": 84,
            "total_words": 7420,
            "total_issues": len(grammar_issues),
            "error_rate_per_100_words": round((len(grammar_issues) / 7420) * 100, 2),
            "grammar_score": 82.65,
            "by_type": by_type,
            "by_priority": by_priority,
            "issues": grammar_issues,
            "strengths": [
                "Baseline language score of 82.65% across 7,420 words (84 paragraphs).",
                "Detailed line-by-line corrections generated for all detected typos and punctuation issues.",
            ],
            "weaknesses": [
                f"{by_priority.get('High', 0)} high-priority spelling/grammar items flagged (primarily domain names/acronyms and typos).",
                "Punctuation en-dash formatting flagged in numerical ranges.",
            ],
        },
        "novelty": {
            "research_title": "Tracking AI's Scientific Anatomy: A Bibliometric & Topic Modeling Study",
            "filename": "Sample_AI_Scientometrics_Paper.pdf",
            "papers_retrieved": 28,
            "sources_used": ["Semantic Scholar", "OpenAlex"],
            "similarity_model": "Sample Benchmark (all-MiniLM-L6-v2 profile)",
            "highest_similarity": 68.4,
            "average_top_5_similarity": 58.1,
            "combined_similarity_estimate": 65.31,
            "estimated_novelty_indicator": 34.69,
            "classification": "Potential overlap with existing research",
            "section_wise_similarity": {
                "Abstract": 68.4,
                "Introduction": 61.2,
                "Methodology": 54.8,
                "Conclusion": 57.5,
            },
            "keywords": [
                "artificial intelligence", "bibliometric analysis", "openalex",
                "bertopic", "scientometrics", "topic modeling", "umap", "diffusion of ai",
            ],
            "search_queries": [
                "Tracking AI Scientific Anatomy Bibliometric Topic Modeling",
                "artificial intelligence bibliometric analysis openalex bertopic scientometrics",
            ],
            "similar_papers": [
                {
                    "Title": "Rise of Generative Artificial Intelligence in Science",
                    "Year": 2025,
                    "Similarity_Percentage": 68.4,
                    "Authors": "Ding L, Lawson C, Shapira P",
                    "Venue": "Scientometrics",
                    "Citation_Count": 44,
                    "URL": "https://openalex.org/W4391234567",
                    "Abstract": "Analysis of generative AI adoption across scientific disciplines using bibliometric and topic modeling methods.",
                },
                {
                    "Title": "Artificial intelligence in science: An emerging general method of invention",
                    "Year": 2022,
                    "Similarity_Percentage": 61.9,
                    "Authors": "Bianchini S, Müller M, Pelletier P",
                    "Venue": "Research Policy",
                    "Citation_Count": 198,
                    "URL": "https://openalex.org/W4281234567",
                    "Abstract": "Examines how deep learning and AI methods diffuse across scientific fields using publication metadata.",
                },
                {
                    "Title": "Oil & Water? Diffusion of AI Within and Across Scientific Fields",
                    "Year": 2024,
                    "Similarity_Percentage": 57.6,
                    "Authors": "Duede E, Dolan W, Bauer A",
                    "Venue": "arXiv",
                    "Citation_Count": 31,
                    "URL": "https://arxiv.org/abs/2405.15828",
                    "Abstract": "Investigates interdisciplinary diffusion of AI techniques across science using large-scale citation networks.",
                },
            ],
            "recommendations": [
                "Substantial semantic overlap was detected with recent 2024–2025 AI scientometrics studies. Clearly differentiate your methodological framework.",
                "Clarify the unique problem statement and contribution in the abstract.",
                "Create a comparison table contrasting your OpenAlex + BERTopic taxonomy against Ding et al. (2025) and Bianchini et al. (2022).",
            ],
            "limitations": [
                "Loaded from pre-analyzed sample session; upload your own paper for live Semantic Scholar / OpenAlex comparison.",
            ],
            "strengths": [
                "Clear thematic focus across 8 extracted TF-IDF keywords (OpenAlex, BERTopic, UMAP, scientometrics).",
                "Methodology shows moderate differentiation (54.8% similarity) vs retrieved abstracts.",
            ],
            "weaknesses": [
                "Low estimated novelty indicator (34.69%) due to 68.4% Abstract overlap with recent 2024–2025 AI scientometrics studies.",
            ],
        },
        "plagiarism": {
            "filename": "Sample_AI_Scientometrics_Paper.pdf",
            "similarity_model": "Sample Benchmark (Semantic + TF-IDF + 5-gram)",
            "sources_used": ["Semantic Scholar Snippets", "OpenAlex Literature"],
            "total_passages": 48,
            "passages_searched": 18,
            "retrieved_snippets": 62,
            "matched_passages": 16,
            "flagged_passages": 2,
            "high_risk_count": 0,
            "medium_risk_count": 2,
            "low_risk_count": 0,
            "highest_similarity_indicator": 62.4,
            "overall_originality_score": 84.2,
            "results": [
                {
                    "Location": "Page 3",
                    "Page Number": 3,
                    "Uploaded Passage": "BERTopic leverages transformer-based document embeddings followed by UMAP dimensionality reduction and HDBSCAN density clustering with class-based TF-IDF topic representations.",
                    "Matched Research Paper": "BERTopic: Neural topic modeling with a class-based TF-IDF procedure",
                    "Authors": "Grootendorst M",
                    "Source Section": "Methodology",
                    "Source Snippet": "BERTopic generates document embeddings with pre-trained transformer models, reduces dimensionality with UMAP, clusters with HDBSCAN, and extracts topic representations with c-TF-IDF.",
                    "Semantic Similarity (%)": 86.2,
                    "Lexical Similarity (%)": 42.5,
                    "Exact Phrase Overlap (%)": 8.4,
                    "Combined Similarity Indicator (%)": 62.4,
                    "Risk Level": "MEDIUM",
                    "Flagged for Review": True,
                    "Source URL": "https://arxiv.org/abs/2203.05794",
                    "Corpus ID": "247411234",
                },
                {
                    "Location": "Page 2",
                    "Page Number": 2,
                    "Uploaded Passage": "OpenAlex provides an open catalog of scholarly papers, authors, institutions, and citation links replacing legacy proprietary bibliometric indices.",
                    "Matched Research Paper": "OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts",
                    "Authors": "Priem J, Piwowar H, Orr R",
                    "Source Section": "Abstract",
                    "Source Snippet": "OpenAlex is a free, open catalog of the world's scholarly works, authors, venues, institutions, and concepts.",
                    "Semantic Similarity (%)": 83.1,
                    "Lexical Similarity (%)": 35.8,
                    "Exact Phrase Overlap (%)": 6.1,
                    "Combined Similarity Indicator (%)": 56.8,
                    "Risk Level": "MEDIUM",
                    "Flagged for Review": True,
                    "Source URL": "https://arxiv.org/abs/2205.01833",
                    "Corpus ID": "248512901",
                },
            ],
            "annotated_artifact": None,
            "limitations": [
                "Sample demonstration dataset. Upload a PDF/DOCX/TXT to generate downloadable annotated highlight reports."
            ],
            "strengths": [
                "Overall originality score of 84.2% with zero HIGH-risk plagiarism passages.",
            ],
            "weaknesses": [
                "2 MEDIUM-risk passages flagged in Methodology/Introduction (BERTopic and OpenAlex descriptions) needing paraphrasing or citation.",
            ],
        },
        "technical_review": {
            "filename": "Sample_AI_Scientometrics_Paper.pdf",
            "overall_score": 81.5,
            "overall_status": "GOOD",
            "sections_detected": 5,
            "total_words": 7420,
            "summary_rows": [
                {"Section": "Abstract", "Weight": "20%", "Word Count": 210, "Quality Score (%)": 83.33, "Status": "GOOD", "Passed Checks": 5, "Total Checks": 6},
                {"Section": "Introduction", "Weight": "20%", "Word Count": 1180, "Quality Score (%)": 100.0, "Status": "GOOD", "Passed Checks": 6, "Total Checks": 6},
                {"Section": "Methodology", "Weight": "25%", "Word Count": 1640, "Quality Score (%)": 83.33, "Status": "GOOD", "Passed Checks": 5, "Total Checks": 6},
                {"Section": "Results", "Weight": "20%", "Word Count": 2450, "Quality Score (%)": 83.33, "Status": "GOOD", "Passed Checks": 5, "Total Checks": 6},
                {"Section": "Conclusion", "Weight": "15%", "Word Count": 640, "Quality Score (%)": 60.0, "Status": "SATISFACTORY", "Passed Checks": 3, "Total Checks": 5},
            ],
            "sections": {
                "Abstract": {
                    "section": "Abstract", "words": 210, "score": 83.33, "status": "GOOD",
                    "checks": [
                        {"check": "Suitable abstract length (100-350 words)", "status": "PASS", "feedback": "Keep the abstract concise.", "score": 1},
                        {"check": "Quantitative evidence included", "status": "NEEDS IMPROVEMENT", "feedback": "Include an important numerical result when appropriate.", "score": 0},
                    ],
                    "suggestions": ["Include an important numerical result when appropriate."],
                },
                "Conclusion": {
                    "section": "Conclusion", "words": 640, "score": 60.0, "status": "SATISFACTORY",
                    "checks": [
                        {"check": "Limitations discussed", "status": "NEEDS IMPROVEMENT", "feedback": "Discuss limitations of the research.", "score": 0},
                        {"check": "Future work suggested", "status": "NEEDS IMPROVEMENT", "feedback": "Mention possible future improvements or research.", "score": 0},
                    ],
                    "suggestions": ["Discuss limitations of the research.", "Mention possible future improvements or research."],
                },
            },
            "suggestions": [
                {"Section": "Abstract", "Suggestion": "Include an important numerical result when appropriate."},
                {"Section": "Methodology", "Suggestion": "Add hyperparameter and software version details for reproducibility."},
                {"Section": "Conclusion", "Suggestion": "Discuss limitations of the research."},
                {"Section": "Conclusion", "Suggestion": "Mention possible future improvements or research."},
            ],
            "disclaimer": "Checklist-based structural and completeness assessment.",
            "strengths": [
                "Introduction scored 100.0% (6/6 checks passed).",
                "Abstract, Methodology, and Results each scored 83.33% (GOOD).",
            ],
            "weaknesses": [
                "Conclusion scored 60.0% — missing explicit Limitations and Future Work subsections.",
                "Abstract is missing concrete numerical/quantitative evidence.",
            ],
            "patentability_indicator": {
                "innovation_level": "High",
                "commercial_potential": "Strong",
                "recommendation": "Consider Filing (Provisional Patent & Formal Prior-Art Search Recommended)",
                "signals_detected": [
                    "Novel bibliometric + topic-modeling pipeline (OpenAlex + BERTopic + UMAP)",
                    "Strong Methodology completeness (83.33%) supporting reproducible technical claims",
                    "Automated scalable workflow applicable to research analytics platforms",
                ],
                "summary": "Innovation Level: High | Commercial Potential: Strong. Recommendation: Consider Filing (Provisional Patent & Formal Prior-Art Search Recommended).",
                "disclaimer": "Heuristic technical & commercial readiness indicator only; consult a patent attorney and run a formal prior-art search before filing.",
            },
        },
        "quality": {
            "filename": "Sample_AI_Scientometrics_Paper.pdf",
            "is_pdf": True,
            "total_pages": 18,
            "figures_detected": 6,
            "tables_detected": 3,
            "missing_figure_captions": 1,
            "missing_table_captions": 0,
            "low_res_figures": 2,
            "numbering_issues_count": 1,
            "total_issues": 4,
            "figure_score": 75.0,
            "table_score": 100.0,
            "overall_score": 73.33,
            "correction_percentage": 50.0,
            "remaining_percentage": 50.0,
            "figures": [
                {"id": 1, "page": 4, "width": 1400, "height": 900, "dpi": 340.0, "missing_caption": False, "low_resolution": False, "caption_text": "Figure 1. Annual growth of AI publications in OpenAlex (2010–2025).", "caption_number": 1},
                {"id": 2, "page": 7, "width": 620, "height": 410, "dpi": 148.5, "missing_caption": False, "low_resolution": True, "caption_text": "Figure 2. UMAP projection of research topic clusters.", "caption_number": 2},
                {"id": 3, "page": 10, "width": 540, "height": 360, "dpi": 132.0, "missing_caption": True, "low_resolution": True, "caption_text": None, "caption_number": None},
            ],
            "tables": [
                {"id": 1, "page": 6, "rows": 8, "columns": 4, "missing_caption": False, "caption_text": "Table 1. Top AI research venues and citation impact.", "caption_number": 1},
                {"id": 2, "page": 11, "rows": 12, "columns": 5, "missing_caption": False, "caption_text": "Table 2. Topic cluster distribution across domains.", "caption_number": 2},
            ],
            "captions": [],
            "findings": [
                {"ID": 1, "Type": "Figure", "Page": 7, "Issue": "LOW RESOLUTION", "Details": "Effective resolution: 148.5 DPI (recommended >= 300 DPI)"},
                {"ID": 2, "Type": "Figure", "Page": 10, "Issue": "MISSING CAPTION", "Details": "Figure image 3 has no nearby caption."},
                {"ID": 3, "Type": "Figure", "Page": 10, "Issue": "LOW RESOLUTION", "Details": "Effective resolution: 132.0 DPI (recommended >= 300 DPI)"},
                {"ID": 4, "Type": "Figure", "Page": None, "Issue": "NUMBERING GAP", "Details": "Missing numbers: [3]"},
            ],
            "artifacts": {},
            "strengths": [
                "All 3 tables have valid nearby captions (100.0% table validation).",
                "Figure 1 meets publication print quality at 340.0 DPI.",
            ],
            "weaknesses": [
                "2 figures are below 300 DPI (Figure 2 at 148.5 DPI, Figure 3 at 132.0 DPI).",
                "1 figure lacks a nearby caption and 1 numbering gap ([3]) was detected.",
            ],
        },
    }

    sample_paper_context = {
        "title": "Tracking AI's Scientific Anatomy: A Bibliometric & Topic Modeling Study",
        "filename": "Sample_AI_Scientometrics_Paper.pdf",
        "total_pages": 18,
        "sections": {
            "Abstract": "This paper presents a novel framework for tracking the diffusion of artificial intelligence across scientific disciplines using OpenAlex metadata and BERTopic neural topic modeling.",
            "Introduction": "Artificial intelligence is rapidly transforming physical, life, and social sciences. Prior bibliometric studies relied on proprietary databases; we bridge this gap using open scholarly metadata.",
            "Methodology": "We analyze scholarly publications from OpenAlex using transformer embeddings, UMAP dimensionality reduction, HDBSCAN clustering, and class-based TF-IDF topic representations.",
            "Results": "Topic cluster distributions across domains reveal rapid growth in generative AI and interdisciplinary adoption between 2015 and 2025, summarized in Figures 1-2 and Tables 1-2.",
            "Conclusion": "Our open bibliometric framework maps AI diffusion across science and enables scalable research policy monitoring.",
        },
        "chunks": [
            {"source": "Section: Abstract", "section": "Abstract", "page": 1, "text": "This paper presents a novel framework for tracking the diffusion of artificial intelligence across scientific disciplines using OpenAlex metadata and BERTopic neural topic modeling."},
            {"source": "Section: Introduction", "section": "Introduction", "page": 2, "text": "Prior bibliometric studies relied on proprietary databases; we bridge this gap using OpenAlex, an open catalog of scholarly works, authors, venues, and citation links."},
            {"source": "Section: Methodology", "section": "Methodology", "page": 3, "text": "BERTopic leverages transformer-based document embeddings followed by UMAP dimensionality reduction and HDBSCAN density clustering with class-based TF-IDF topic representations."},
            {"source": "Section: Results", "section": "Results", "page": 7, "text": "Figure 1 shows annual growth of AI publications in OpenAlex (2010-2025). Figure 2 illustrates the UMAP projection of research topic clusters. Table 1 lists top AI research venues and citation impact."},
            {"source": "Section: Conclusion", "section": "Conclusion", "page": 16, "text": "Our open bibliometric framework maps AI diffusion across science and enables scalable research policy monitoring."},
        ],
    }

    readiness = compute_readiness_summary(analyses)
    payload = {
        "run_id": run_id,
        "filename": "Sample_AI_Scientometrics_Paper.pdf",
        "filepath": None,
        "is_sample": True,
        "analyses": analyses,
        "readiness": readiness,
        "paper_context": sample_paper_context,
    }
    _save_run(run_id, payload)
    return JSONResponse(payload)


@app.post("/api/chat")
def chat_with_research_iq(req: ChatRequest) -> JSONResponse:
    run_data = _get_run(req.run_id)
    analyses = {
        k: (v if isinstance(v, dict) and "error" not in v else {})
        for k, v in run_data.get("analyses", {}).items()
    }
    reply = answer_question(
        question=req.question,
        analyses=analyses,
        history=req.history,
        gemini_key=req.gemini_key,
        openai_key=req.openai_key,
        paper_context=run_data.get("paper_context") or {},
        is_sample=bool(run_data.get("is_sample")),
    )
    return JSONResponse(reply)


@app.get("/api/download/{run_id}/{artifact}")
def download_artifact(run_id: str, artifact: str) -> Response:
    allowed_files = {
        "annotated_original.pdf",
        "regenerated_simplified_paper.pdf",
        "detailed_validation.csv",
        "validation_summary.csv",
        "manual_accuracy_review.csv",
        "annotated_plagiarism_report.pdf",
        "annotated_plagiarism_report.docx",
    }
    if artifact in allowed_files:
        path = os.path.join(RUNS_DIR, run_id, artifact)
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail="Artifact not generated for this run.")
        return FileResponse(path, filename=artifact)

    # Dynamic CSV/JSON export for any tab
    run_data = _get_run(run_id)
    analyses = run_data.get("analyses", {})

    if artifact == "citation_findings.csv":
        rows = (analyses.get("citation") or {}).get("findings") or []
        return _csv_response(rows, "citation_analysis.csv")
    if artifact == "grammar_issues.csv":
        rows = (analyses.get("grammar") or {}).get("issues") or []
        return _csv_response(rows, "grammar_analysis.csv")
    if artifact == "novelty_papers.csv":
        rows = (analyses.get("novelty") or {}).get("similar_papers") or []
        return _csv_response(rows, "similar_research_papers.csv")
    if artifact == "plagiarism_matches.csv":
        rows = (analyses.get("plagiarism") or {}).get("results") or []
        return _csv_response(rows, "plagiarism_matches.csv")
    if artifact == "technical_review_summary.csv":
        rows = (analyses.get("technical_review") or {}).get("summary_rows") or []
        return _csv_response(rows, "technical_review_summary.csv")
    if artifact == "full_report.json":
        return Response(
            content=json.dumps(run_data, indent=2, default=str),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="research_iq_report_{run_id}.json"'},
        )

    raise HTTPException(status_code=404, detail="Unknown artifact requested.")


def _csv_response(rows: list[dict[str, Any]], download_name: str) -> Response:
    buf = io.StringIO()
    if rows:
        fieldnames = list(rows[0].keys())
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return Response(
        content=buf.getvalue().encode("utf-8-sig"),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{download_name}"'},
    )


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
