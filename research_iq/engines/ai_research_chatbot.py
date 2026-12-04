"""Tab 7: AI Research Intelligence Chatbot powered by engines/AI_Research_Intelligence_Chatbot.pkl."""

from __future__ import annotations

import json
import os
import pickle
import re
from typing import Any

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .document_parser import (
    clean_text,
    clean_whitespace,
    extract_raw_text,
    extract_sections,
    extract_title,
)


_PKL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "AI_Research_Intelligence_Chatbot.pkl")
_PKL_BUNDLE: dict[str, Any] | None = None


def _load_chatbot_pkl() -> dict[str, Any]:
    global _PKL_BUNDLE
    if _PKL_BUNDLE is None:
        with open(_PKL_PATH, "rb") as f:
            _PKL_BUNDLE = pickle.load(f)
    return _PKL_BUNDLE


def build_paper_context(filepath: str, filename: str) -> dict[str, Any]:
    """Extract searchable chunks, sections, and metadata from an uploaded paper."""
    raw_text, pages = extract_raw_text(filepath)
    cleaned = clean_text(raw_text)
    title = extract_title(raw_text, filename)
    sections = extract_sections(cleaned)

    chunks: list[dict[str, Any]] = []

    for sec_name, sec_text in sections.items():
        if not sec_text or not sec_text.strip():
            continue
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", clean_whitespace(sec_text))
            if len(s.strip()) > 20
        ]
        for i in range(0, len(sentences), 3):
            window = " ".join(sentences[i : i + 3])
            if window:
                chunks.append(
                    {
                        "source": f"Uploaded Research Paper | Section: {sec_name}",
                        "section": sec_name,
                        "page": None,
                        "text": window,
                    }
                )

    for page_no, page_text in enumerate(pages, start=1):
        paras = [
            clean_whitespace(p)
            for p in re.split(r"\n\s*\n|\n(?=[A-Z0-9])", page_text)
            if len(clean_whitespace(p)) > 30
        ]
        if not paras and clean_whitespace(page_text):
            paras = [clean_whitespace(page_text)]
        for p in paras:
            if len(p) > 650:
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]
                buf = ""
                for s in sents:
                    if len(buf) + len(s) > 550 and buf:
                        chunks.append(
                            {"source": f"Uploaded Research Paper | Page {page_no}", "section": None, "page": page_no, "text": buf.strip()}
                        )
                        buf = s
                    else:
                        buf = (buf + " " + s).strip()
                if buf:
                    chunks.append(
                        {"source": f"Uploaded Research Paper | Page {page_no}", "section": None, "page": page_no, "text": buf.strip()}
                    )
            else:
                chunks.append(
                    {"source": f"Uploaded Research Paper | Page {page_no}", "section": None, "page": page_no, "text": p}
                )

    return {
        "title": title,
        "filename": filename,
        "total_pages": len(pages),
        "sections": sections,
        "chunks": chunks[:250],
    }


def compute_readiness_summary(analyses: dict[str, Any]) -> dict[str, Any]:
    """Compute an overall pre-publication readiness snapshot across all 6 tabs."""
    citation = analyses.get("citation") or {}
    grammar = analyses.get("grammar") or {}
    novelty = analyses.get("novelty") or {}
    plagiarism = analyses.get("plagiarism") or {}
    tech = analyses.get("technical_review") or {}
    quality = analyses.get("quality") or {}

    scores: dict[str, float] = {}
    if citation:
        scores["Citation Verification"] = float(citation.get("citation_health_score", 0))
    if grammar:
        scores["Grammar & Style"] = float(grammar.get("grammar_score", 0))
    if novelty:
        scores["Novelty Indicator"] = float(novelty.get("estimated_novelty_indicator", 0))
    if plagiarism:
        scores["Originality (Anti-Plagiarism)"] = float(
            plagiarism.get("overall_originality_score", 0)
        )
    if tech:
        scores["Technical Review"] = float(tech.get("overall_score", 0))
    if quality:
        scores["Figure & Table Quality"] = float(quality.get("overall_score", 0))

    avg_score = round(sum(scores.values()) / len(scores), 2) if scores else 0.0

    blockers: list[str] = []
    if citation.get("high_severity_issues", 0) > 0:
        blockers.append(
            f"{citation['high_severity_issues']} high-severity citation metadata/alignment issue(s)"
        )
    if plagiarism.get("high_risk_count", 0) > 0:
        blockers.append(
            f"{plagiarism['high_risk_count']} high-risk plagiarism passage(s) flagged"
        )
    if novelty and novelty.get("estimated_novelty_indicator", 100) < 40:
        blockers.append(
            f"Low estimated novelty ({novelty.get('estimated_novelty_indicator')}%)"
        )
    if tech and tech.get("overall_score", 100) < 60:
        blockers.append(
            f"Technical review score is {tech.get('overall_score')}% ({tech.get('overall_status')})"
        )
    if quality and (
        quality.get("low_res_figures", 0) > 0
        or quality.get("missing_figure_captions", 0) > 0
        or quality.get("missing_table_captions", 0) > 0
    ):
        blockers.append(
            f"Figure/Table issues: {quality.get('low_res_figures', 0)} low-DPI, "
            f"{quality.get('missing_figure_captions', 0)} missing figure captions, "
            f"{quality.get('missing_table_captions', 0)} missing table captions"
        )
    if grammar and grammar.get("total_issues", 0) > 25:
        blockers.append(f"{grammar['total_issues']} grammar/spelling/style issues detected")

    if avg_score >= 80 and not blockers:
        verdict = "Strong — Ready for Pre-Submission Final Proof"
    elif avg_score >= 65:
        verdict = "Moderate — Address Flagged Issues Before Submission"
    else:
        verdict = "Needs Revision — Major Pre-Publication Improvements Required"

    return {
        "overall_readiness_score": avg_score,
        "verdict": verdict,
        "tab_scores": scores,
        "blockers": blockers,
    }


def _analyses_to_rag_chunks(analyses: dict[str, Any]) -> list[dict[str, str]]:
    """Flatten live 6-tab analyses into searchable RAG chunks with source labels."""
    chunks: list[dict[str, str]] = []
    label_map = [
        ("citation", "Citation Analysis | citation_analysis.pkl"),
        ("grammar", "Grammar Analysis | grammar_analysis_(1).pkl"),
        ("novelty", "Novelty Analysis | novelty_analysis_backend_v2.pkl"),
        ("plagiarism", "Plagiarism Risk Detection | plagiarism_risk_detection_backend.pkl"),
        ("technical_review", "Technical Review | automated_technical_review.pkl"),
        ("quality", "Research Paper Quality Analysis | research_paper_quality_analysis.pkl"),
    ]
    for key, label in label_map:
        d = analyses.get(key) or {}
        if not d:
            continue
        summary_obj = {
            k: v
            for k, v in d.items()
            if k not in ("issues", "results", "findings", "references", "similar_papers", "sections", "figures", "tables", "captions", "summary")
        }
        chunks.append({"source": label, "text": json.dumps(summary_obj, default=str)})

        for item_key in ("findings", "suggestions", "similar_papers", "results", "issues"):
            items = d.get(item_key)
            if isinstance(items, list) and items:
                for row in items[:15]:
                    chunks.append({"source": label, "text": json.dumps(row, default=str)})
    return chunks


def _retrieve_rag_context(
    question: str,
    analyses: dict[str, Any],
    paper_context: dict[str, Any],
    is_sample: bool,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Retrieve top-k chunks using the pkl vectorizer (for sample) or live TF-IDF index (for uploads)."""
    bundle = _load_chatbot_pkl()

    if is_sample and bundle.get("vectorizer") is not None and bundle.get("knowledge_matrix") is not None:
        vec = bundle["vectorizer"]
        mat = bundle["knowledge_matrix"]
        k_chunks = bundle.get("knowledge_chunks") or []
        k_sources = bundle.get("chunk_sources") or []
        q_vec = vec.transform([question])
        sims = cosine_similarity(q_vec, mat)[0]
        ranked = np.argsort(sims)[::-1][:top_k]
        results = []
        for idx in ranked:
            if sims[idx] > 0.01:
                results.append(
                    {
                        "source": k_sources[idx] if idx < len(k_sources) else "Knowledge Base",
                        "text": k_chunks[idx] if idx < len(k_chunks) else "",
                        "relevance": round(float(sims[idx]), 4),
                    }
                )
        return results

    # Dynamic live paper + 6-tab RAG index
    paper_chunks = [
        {"source": c.get("source", "Uploaded Research Paper"), "text": c["text"]}
        for c in (paper_context.get("chunks") or [])
        if c.get("text")
    ]
    tab_chunks = _analyses_to_rag_chunks(analyses)
    combined = paper_chunks + tab_chunks
    if not combined:
        return []

    texts = [c["text"] for c in combined]
    try:
        vec = TfidfVectorizer(
            max_features=40000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True
        )
        mat = vec.fit_transform(texts + [question])
        sims = cosine_similarity(mat[-1], mat[:-1])[0]
    except Exception:
        sims = np.zeros(len(texts))

    ranked = np.argsort(sims)[::-1]
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx in ranked:
        if sims[idx] <= 0.02 and len(selected) >= 3:
            break
        pref = combined[idx]["text"][:100].lower()
        if pref in seen:
            continue
        seen.add(pref)
        selected.append(
            {
                "source": combined[idx]["source"],
                "text": combined[idx]["text"],
                "relevance": round(float(sims[idx]), 4),
            }
        )
        if len(selected) >= top_k:
            break
    return selected


def _call_gemini_or_openai(
    question: str,
    retrieved: list[dict[str, Any]],
    analyses: dict[str, Any],
    history: list[dict[str, str]],
    gemini_key: str | None = None,
    openai_key: str | None = None,
) -> str | None:
    bundle = _load_chatbot_pkl()
    system_instruction = bundle.get("system_instruction", "")
    gemini_model = bundle.get("gemini_model", "gemini-2.5-flash")

    readiness = compute_readiness_summary(analyses)
    context_block = (
        f"READINESS SUMMARY:\n{json.dumps(readiness, indent=2)}\n\n"
        "RETRIEVED EVIDENCE CHUNKS:\n"
        + "\n".join(
            f"[{i+1}] ({c['source']} | score={c['relevance']}): {c['text'][:1200]}"
            for i, c in enumerate(retrieved)
        )
    )

    g_key = (gemini_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if g_key:
        try:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{gemini_model}:generateContent?key={g_key}"
            )
            contents = []
            for msg in history[-6:]:
                role = "user" if msg.get("role") == "user" else "model"
                contents.append({"role": role, "parts": [{"text": msg.get("content", "")}]})
            contents.append(
                {
                    "role": "user",
                    "parts": [{"text": f"{context_block}\n\nUSER QUESTION: {question}"}],
                }
            )
            payload = {
                "system_instruction": {"parts": [{"text": system_instruction}]},
                "contents": contents,
                "generationConfig": {"temperature": 0.25},
            }
            r = requests.post(url, json=payload, timeout=25)
            if r.status_code == 200:
                cands = r.json().get("candidates") or []
                if cands:
                    parts = (cands[0].get("content") or {}).get("parts") or []
                    if parts and parts[0].get("text"):
                        return parts[0]["text"]
            else:
                err_msg = r.text[:250]
                return f"**Gemini API Error ({r.status_code}):** `{err_msg}`\n\nPlease verify your Gemini API key in Tab 7 or API Settings."
        except Exception as exc:
            return f"**Gemini Connection Error:** `{exc}`"

    o_key = (openai_key or os.environ.get("OPENAI_API_KEY") or "").strip()
    if o_key:
        try:
            msgs = [{"role": "system", "content": f"{system_instruction}\n\n{context_block}"}]
            for msg in history[-6:]:
                msgs.append({"role": msg.get("role", "user"), "content": msg.get("content", "")})
            msgs.append({"role": "user", "content": question})
            r = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {o_key}", "Content-Type": "application/json"},
                json={"model": "gpt-4o-mini", "messages": msgs, "temperature": 0.2},
                timeout=25,
            )
            if r.status_code == 200:
                choices = r.json().get("choices") or []
                if choices:
                    return choices[0]["message"]["content"]
        except Exception:
            pass

    return None


def _rank_sentences_for_question(
    question: str, retrieved: list[dict[str, Any]], max_sentences: int = 5
) -> list[tuple[str, str]]:
    """Extract and rank individual sentences from retrieved RAG chunks for the exact question."""
    candidates: list[tuple[str, str]] = []
    for item in retrieved:
        src = item.get("source", "Document")
        txt = item.get("text", "")
        if txt.strip().startswith("{"):
            continue
        for sent in re.split(r"(?<=[.!?])\s+", txt):
            s = sent.strip()
            if len(s) > 25:
                candidates.append((src, s))

    if not candidates:
        return []

    sent_texts = [s for _, s in candidates]
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        mat = vec.fit_transform(sent_texts + [question])
        sims = cosine_similarity(mat[-1], mat[:-1])[0]
    except Exception:
        sims = np.zeros(len(sent_texts))

    q_words = set(re.findall(r"\b[a-z0-9]{3,}\b", question.lower())) - {
        "what", "which", "where", "when", "who", "why", "how", "the", "and",
        "for", "this", "that", "with", "from", "paper", "study", "does", "are",
    }

    scored: list[tuple[float, str, str]] = []
    for idx, (src, s) in enumerate(candidates):
        s_words = set(re.findall(r"\b[a-z0-9]{3,}\b", s.lower()))
        overlap = len(q_words & s_words) / max(1, len(q_words)) if q_words else 0.0
        score = float(sims[idx]) * 0.65 + overlap * 0.35
        scored.append((score, src, s))

    scored.sort(key=lambda x: x[0], reverse=True)
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for score, src, s in scored:
        key = s[:80].lower()
        if key in seen:
            continue
        seen.add(key)
        out.append((src, s))
        if len(out) >= max_sentences:
            break
    return out


def _synthesize_local_rag_answer(
    question: str,
    retrieved: list[dict[str, Any]],
    analyses: dict[str, Any],
    paper_context: dict[str, Any],
    readiness: dict[str, Any],
) -> str:
    """Deterministic evidence-grounded answer using sentence-level RAG + 6-tab metrics."""
    q_low = question.lower()
    title = (
        paper_context.get("title")
        or (analyses.get("novelty") or {}).get("research_title")
        or paper_context.get("filename")
        or "Uploaded Research Paper"
    )
    parts: list[str] = []

    # 1. Readiness / overall
    if any(w in q_low for w in ["ready", "publish", "publication", "overall", "verdict", "blocker", "readiness"]):
        lines = [
            "### Pre-Publication Readiness Summary",
            f"- **Overall Readiness Score:** **{readiness['overall_readiness_score']}%** — *{readiness['verdict']}*",
            "- **6-Tab Scores:** " + ", ".join(f"{k}: **{v}%**" for k, v in readiness["tab_scores"].items()),
        ]
        if readiness["blockers"]:
            lines.append("- **Blockers:** " + "; ".join(readiness["blockers"]))
        parts.append("\n".join(lines))

    # 2. Strengths & Weaknesses
    if any(w in q_low for w in ["strength", "weakness", "pros", "cons"]):
        sw = ["### Strengths & Weaknesses Across All 6 Engines"]
        for key, label in [
            ("citation", "1. Citation Analysis"),
            ("grammar", "2. Grammar & Style"),
            ("novelty", "3. Novelty Analysis"),
            ("plagiarism", "4. Plagiarism Risk"),
            ("technical_review", "5. Automated Technical Review"),
            ("quality", "6. Figure & Table Quality"),
        ]:
            d = analyses.get(key) or {}
            if d:
                sw.append(f"**{label}**")
                if d.get("strengths"):
                    sw.append("- **Strengths:** " + "; ".join(d["strengths"]))
                if d.get("weaknesses"):
                    sw.append("- **Weaknesses:** " + "; ".join(d["weaknesses"]))
        parts.append("\n".join(sw))

    # 3. Patentability
    if any(w in q_low for w in ["patent", "patentability", "commercial", "filing", "innovation"]):
        pat = (analyses.get("technical_review") or {}).get("patentability_indicator")
        if pat:
            parts.append(
                "### Patentability Indicator\n"
                f"- **Innovation Level:** **{pat.get('innovation_level')}**\n"
                f"- **Commercial Potential:** **{pat.get('commercial_potential')}**\n"
                f"- **Recommendation:** **{pat.get('recommendation')}**\n"
                + "\n".join(f"- {s}" for s in (pat.get("signals_detected") or []))
                + f"\n- *{pat.get('disclaimer')}*"
            )

    # 4. Tab-specific metrics if asked
    if any(w in q_low for w in ["citation", "reference", "doi"]):
        c = analyses.get("citation") or {}
        if c:
            parts.append(
                f"### [Citation Analysis]\n- Score: **{c.get('citation_health_score')}%** | References: {c.get('total_references')} | Verified: {c.get('verified_count')} | Mismatches: {c.get('mismatch_count')} | Not Found: {c.get('not_found_count')}"
            )
    if any(w in q_low for w in ["grammar", "typo", "spelling", "punctuation"]):
        g = analyses.get("grammar") or {}
        if g:
            parts.append(
                f"### [Grammar & Style]\n- Score: **{g.get('grammar_score')}%** | Total issues: {g.get('total_issues')} | Types: `{g.get('by_type')}`"
            )
    if any(w in q_low for w in ["novelty", "novel", "similar paper"]):
        n = analyses.get("novelty") or {}
        if n:
            parts.append(
                f"### [Novelty Analysis]\n- Novelty Indicator: **{n.get('estimated_novelty_indicator')}%** ({n.get('classification')}) | Highest Similarity: {n.get('highest_similarity')}%"
            )
    if any(w in q_low for w in ["plagiarism", "flagged", "originality"]):
        p = analyses.get("plagiarism") or {}
        if p:
            parts.append(
                f"### [Plagiarism Risk]\n- Originality Score: **{p.get('overall_originality_score')}%** | Flagged: {p.get('flagged_passages')} | High: {p.get('high_risk_count')}, Medium: {p.get('medium_risk_count')}"
            )
    if any(w in q_low for w in ["technical review", "checklist"]):
        t = analyses.get("technical_review") or {}
        if t:
            parts.append(
                f"### [Automated Technical Review]\n- Overall Score: **{t.get('overall_score')}%** ({t.get('overall_status')})"
            )
    if any(w in q_low for w in ["figure", "table", "dpi", "caption", "quality"]):
        q = analyses.get("quality") or {}
        if q:
            parts.append(
                f"### [Figure & Table Quality]\n- Overall Quality: **{q.get('overall_score')}%** | Figures: {q.get('figures_detected')} (Low DPI: {q.get('low_res_figures')}, Missing Captions: {q.get('missing_figure_captions')}) | Tables: {q.get('tables_detected')}"
            )

    # 5. Sentence-level RAG evidence matched to the exact question
    ranked_sents = _rank_sentences_for_question(question, retrieved, max_sentences=5)
    if ranked_sents:
        ev = [f"### Answer from *{title}*"]
        for src, sent in ranked_sents:
            ev.append(f"- **[{src}]** {sent}")
        parts.append("\n".join(ev))
    elif retrieved and not parts:
        ev = ["### Retrieved Evidence"]
        for r in retrieved[:4]:
            ev.append(f"- **[{r['source']}]** {r['text'][:400]}")
        parts.append("\n".join(ev))

    if not parts:
        parts.append(
            f"I searched **{title}** and all 6 analysis tabs, but found insufficient evidence for \"{question}\"."
        )

    return "\n\n".join(parts)


def answer_question(
    question: str,
    analyses: dict[str, Any],
    history: list[dict[str, str]] | None = None,
    gemini_key: str | None = None,
    openai_key: str | None = None,
    paper_context: dict[str, Any] | None = None,
    is_sample: bool = False,
) -> dict[str, Any]:
    """Answer ANY question using AI_Research_Intelligence_Chatbot.pkl RAG + Gemini 2.5 Flash."""
    history = history or []
    paper_context = paper_context or {}

    if not any(
        analyses.get(k)
        for k in ("citation", "grammar", "novelty", "plagiarism", "technical_review", "quality")
    ):
        return {
            "answer": (
                "No paper has been analyzed yet. Upload a research paper (PDF, DOCX, or TXT) or click "
                "**Load Sample (.pkl)** in the top bar first."
            ),
            "mode": "system",
            "readiness": None,
        }

    retrieved = _retrieve_rag_context(
        question, analyses, paper_context, is_sample=is_sample, top_k=8
    )
    readiness = compute_readiness_summary(analyses)

    llm_reply = _call_gemini_or_openai(
        question, retrieved, analyses, history, gemini_key=gemini_key, openai_key=openai_key
    )
    if llm_reply:
        return {
            "answer": llm_reply,
            "mode": "gemini-2.5-flash-rag",
            "readiness": readiness,
            "retrieved_sources": [r["source"] for r in retrieved[:5]],
        }

    local_reply = _synthesize_local_rag_answer(
        question, retrieved, analyses, paper_context, readiness
    )
    return {
        "answer": local_reply,
        "mode": "pkl-rag-engine",
        "readiness": readiness,
        "retrieved_sources": [r["source"] for r in retrieved[:5]],
    }
