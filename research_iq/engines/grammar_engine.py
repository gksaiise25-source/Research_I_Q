"""Tab 2: Grammar, Spelling & Academic Style Analysis Engine (compatible with grammar_analysis_(1).pkl schema)."""

from __future__ import annotations

import os
import re
from typing import Any

import pymupdf as fitz
from docx import Document
from spellchecker import SpellChecker

from .document_parser import clean_whitespace


# Common academic & technical whitelist to reduce false positives on valid scientific terms
ACADEMIC_WHITELIST = {
    "orcid", "arxiv", "openalex", "crossref", "scopus", "pubmed", "medline",
    "ieee", "acm", "springer", "elsevier", "wiley", "mdpi", "plos", "figshare",
    "tensorflow", "pytorch", "scikit", "sklearn", "numpy", "pandas", "scipy",
    "pymupdf", "fastapi", "uvicorn", "bert", "roberta", "gpt", "llm", "llms",
    "nlp", "rag", "umap", "tsne", "bertopic", "lda", "tfidf", "tf-idf",
    "rmse", "mae", "auc", "roc", "f1", "anova", "p-value", "chi-square",
    "dataset", "datasets", "metadata", "bibliometric", "bibliometrics",
    "scientometric", "scientometrics", "hyperparameter", "hyperparameters",
    "tokenization", "embeddings", "transformer", "transformers", "autoencoder",
    "pretrained", "pre-trained", "finetuning", "fine-tuning", "generalizability",
    "reproducibility", "interpretability", "explainability", "pseudocode",
    "workflow", "workflows", "benchmark", "benchmarks", "baselines",
    "multimodal", "unsupervised", "supervised", "semi-supervised",
    "et", "al", "doi", "url", "http", "https", "pdf", "docx", "csv", "json",
}

CONFUSED_PAIRS: list[tuple[re.Pattern[str], str, str, str]] = [
    (
        re.compile(r"\b(alot)\b", re.IGNORECASE),
        "a lot",
        "confused_words",
        "'Alot' is not a standard word; use 'a lot' or a formal quantifier such as 'substantially'.",
    ),
    (
        re.compile(r"\b(could of|would of|should of)\b", re.IGNORECASE),
        "could have / would have / should have",
        "grammar",
        "Use 'have' instead of 'of' after modal verbs in academic writing.",
    ),
    (
        re.compile(r"\b(it's)\b(?=\s+(?:own|performance|accuracy|results|ability|impact|structure))", re.IGNORECASE),
        "its",
        "confused_words",
        "Use the possessive 'its' (without apostrophe) rather than 'it's' (it is).",
    ),
    (
        re.compile(r"\b(there)\b(?=\s+(?:proposed|method|approach|study|results|findings|model))", re.IGNORECASE),
        "their",
        "confused_words",
        "Consider whether possessive 'their' is intended instead of 'there'.",
    ),
]

STYLE_AND_GRAMMAR_RULES: list[tuple[re.Pattern[str], str, str, str, str]] = [
    (
        re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE),
        "High",
        "grammar",
        "Repeated consecutive word detected.",
        "Remove the duplicate word.",
    ),
    (
        re.compile(r"\b(\d+)\s*-\s*(\d+)\b"),
        "Medium",
        "punctuation",
        "If you want to indicate numerical ranges or time ranges, consider using an en dash (–).",
        "Replace hyphen with en dash (–)",
    ),
    (
        re.compile(r" {2,}"),
        "Medium",
        "punctuation",
        "Multiple consecutive spaces found inside sentence.",
        "Collapse to a single space",
    ),
    (
        re.compile(r"\s+([,.;:!?])"),
        "Medium",
        "punctuation",
        "Extra whitespace before punctuation mark.",
        "Remove space before punctuation",
    ),
    (
        re.compile(r"\b(in order to)\b", re.IGNORECASE),
        "Low",
        "style",
        "Wordy transitional phrase; 'to' is more concise in academic prose.",
        "to",
    ),
    (
        re.compile(r"\b(due to the fact that)\b", re.IGNORECASE),
        "Low",
        "style",
        "Wordy phrasing; consider 'because' for clearer academic prose.",
        "because",
    ),
    (
        re.compile(r"\b(a large number of|a majority of)\b", re.IGNORECASE),
        "Low",
        "style",
        "Informal/wordy quantifier; consider 'many' or 'most'.",
        "many / most",
    ),
    (
        re.compile(r"\b(very\s+(?:good|bad|big|small|important|high|low))\b", re.IGNORECASE),
        "Low",
        "style",
        "Vague intensifier 'very' in academic writing; prefer precise quantitative or domain terminology.",
        "Use precise academic adjective",
    ),
    (
        re.compile(r"\b(don't|can't|won't|isn't|aren't|wasn't|weren't|hasn't|haven't|didn't)\b", re.IGNORECASE),
        "Medium",
        "style",
        "Contractions are generally avoided in formal scholarly manuscripts.",
        "Expand contraction",
    ),
]


def _extract_paragraphs_by_page(filepath: str) -> list[dict[str, Any]]:
    ext = os.path.splitext(filepath)[1].lower()
    items: list[dict[str, Any]] = []
    para_no = 0
    if ext == ".pdf":
        with fitz.open(filepath) as doc:
            for page_no, page in enumerate(doc, start=1):
                for block in page.get_text("blocks"):
                    if len(block) < 7 or block[6] != 0:
                        continue
                    text = clean_whitespace(block[4])
                    if not text or len(text) < 10:
                        continue
                    # Stop at references to avoid flagging author names in bibliography
                    if re.match(r"^(?:\d+\.?\s*)?(references|bibliography)\s*:?$", text, re.IGNORECASE):
                        return items
                    para_no += 1
                    items.append({"page": page_no, "paragraph": para_no, "text": text})
    elif ext == ".docx":
        doc = Document(filepath)
        for p in doc.paragraphs:
            text = clean_whitespace(p.text)
            if not text or len(text) < 10:
                continue
            if re.match(r"^(?:\d+\.?\s*)?(references|bibliography)\s*:?$", text, re.IGNORECASE):
                return items
            para_no += 1
            items.append({"page": 1, "paragraph": para_no, "text": text})
    else:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
        for chunk in re.split(r"\n\s*\n", raw):
            text = clean_whitespace(chunk)
            if not text or len(text) < 10:
                continue
            if re.match(r"^(?:\d+\.?\s*)?(references|bibliography)\s*:?$", text, re.IGNORECASE):
                return items
            para_no += 1
            items.append({"page": 1, "paragraph": para_no, "text": text})
    return items


def run_grammar_analysis(filepath: str, filename: str) -> dict[str, Any]:
    """Analyze spelling, grammar, punctuation, and academic style across the paper."""
    paragraphs = _extract_paragraphs_by_page(filepath)
    spell = SpellChecker(language="en")
    spell.word_frequency.load_words(list(ACADEMIC_WHITELIST))

    issues: list[dict[str, Any]] = []
    max_issues = 300
    total_words = 0

    for item in paragraphs:
        if len(issues) >= max_issues:
            break
        text = item["text"]
        page = item["page"]
        para_idx = item["paragraph"]
        total_words += len(text.split())

        # Strip URLs/emails before spell checking
        sentences = re.split(r"(?<=[.!?])\s+", text)
        for sent in sentences:
            if len(issues) >= max_issues:
                break
            if len(sent) < 8:
                continue

            # 1. Confused words
            for pattern, repl, err_type, explanation in CONFUSED_PAIRS:
                for m in pattern.finditer(sent):
                    mistake = m.group(0)
                    corrected = sent[: m.start()] + repl + sent[m.end() :]
                    issues.append(
                        {
                            "Issue No": len(issues) + 1,
                            "Paragraph": para_idx,
                            "Page": page,
                            "Priority": "High",
                            "Mistake": mistake,
                            "Original Line": sent[:240],
                            "Corrected Line": corrected[:240],
                            "Suggested Correction": repl,
                            "Error Type": err_type,
                            "Explanation": explanation,
                        }
                    )

            # 2. Grammar, punctuation & academic style rules
            for pattern, priority, err_type, explanation, suggestion in STYLE_AND_GRAMMAR_RULES:
                for m in pattern.finditer(sent):
                    if len(issues) >= max_issues:
                        break
                    mistake = m.group(0)
                    if err_type == "grammar" and pattern.pattern.startswith(r"\b(\w+)"):
                        repl = m.group(1)
                    elif err_type == "punctuation" and "en dash" in explanation:
                        repl = f"{m.group(1)}–{m.group(2)}"
                    elif mistake == "  " or mistake.startswith(" "):
                        repl = mistake.strip() or " "
                    else:
                        repl = suggestion
                    corrected = sent[: m.start()] + repl + sent[m.end() :]
                    issues.append(
                        {
                            "Issue No": len(issues) + 1,
                            "Paragraph": para_idx,
                            "Page": page,
                            "Priority": priority,
                            "Mistake": mistake,
                            "Original Line": sent[:240],
                            "Corrected Line": corrected[:240],
                            "Suggested Correction": repl,
                            "Error Type": err_type,
                            "Explanation": explanation,
                        }
                    )

            # 3. Spell check (skip capitalized proper nouns, acronyms, URLs, short tokens)
            cleaned_sent = re.sub(r"https?://\S+|\S+@\S+", " ", sent)
            for m in re.finditer(r"\b([a-z]{4,})\b", cleaned_sent):
                if len(issues) >= max_issues:
                    break
                word = m.group(1)
                if word in ACADEMIC_WHITELIST:
                    continue
                if word in spell:
                    continue
                correction = spell.correction(word)
                if not correction or correction == word:
                    continue
                corrected_sent = re.sub(
                    r"\b" + re.escape(word) + r"\b", correction, sent, count=1
                )
                issues.append(
                    {
                        "Issue No": len(issues) + 1,
                        "Paragraph": para_idx,
                        "Page": page,
                        "Priority": "High",
                        "Mistake": word,
                        "Original Line": sent[:240],
                        "Corrected Line": corrected_sent[:240],
                        "Suggested Correction": correction,
                        "Error Type": "typos",
                        "Explanation": "Possible spelling mistake found.",
                    }
                )

    by_type: dict[str, int] = {}
    by_priority: dict[str, int] = {}
    for row in issues:
        by_type[row["Error Type"]] = by_type.get(row["Error Type"], 0) + 1
        by_priority[row["Priority"]] = by_priority.get(row["Priority"], 0) + 1

    error_rate_per_100 = round((len(issues) / max(1, total_words)) * 100, 2)
    grammar_score = round(max(0.0, min(100.0, 100.0 - error_rate_per_100 * 6.5)), 2)

    strengths: list[str] = []
    weaknesses: list[str] = []

    if grammar_score >= 85:
        strengths.append(f"Strong overall language score ({grammar_score}%) across {total_words} words.")
    elif grammar_score >= 70:
        strengths.append(f"Acceptable baseline readability ({grammar_score}%) across {paragraphs_count := len(paragraphs)} paragraphs.")
    if by_type.get("grammar", 0) == 0 and by_type.get("confused_words", 0) == 0:
        strengths.append("No critical grammar or confused-word errors were triggered.")
    if by_type.get("style", 0) == 0:
        strengths.append("Consistent formal academic tone with no informal contractions or wordy phrases.")
    if not strengths:
        strengths.append(f"Scanned {len(paragraphs)} paragraph(s) and generated line-by-line suggested corrections.")

    if by_priority.get("High", 0) > 0:
        weaknesses.append(f"{by_priority['High']} high-priority spelling/grammar issue(s) require proofreading.")
    if by_type.get("punctuation", 0) > 0:
        weaknesses.append(f"{by_type['punctuation']} punctuation/formatting issue(s) (e.g., range dashes or spacing).")
    if by_type.get("style", 0) > 0:
        weaknesses.append(f"{by_type['style']} academic style issue(s) (wordy phrasing, contractions, or vague intensifiers).")
    if error_rate_per_100 > 3.0:
        weaknesses.append(f"Elevated issue density ({error_rate_per_100} issues per 100 words).")
    if not weaknesses:
        weaknesses.append("No major grammar, spelling, or academic style weaknesses detected.")

    return {
        "filename": filename,
        "paragraphs_analyzed": len(paragraphs),
        "total_words": total_words,
        "total_issues": len(issues),
        "error_rate_per_100_words": error_rate_per_100,
        "grammar_score": grammar_score,
        "by_type": by_type,
        "by_priority": by_priority,
        "issues": issues,
        "strengths": strengths,
        "weaknesses": weaknesses,
    }
