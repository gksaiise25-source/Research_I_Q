"""Tab 5: Automated Technical Review Engine (derived from automated_technical_review.pkl)."""

from __future__ import annotations

import re
from typing import Any

from .document_parser import (
    clean_text,
    extract_raw_text,
    extract_sections,
    word_count,
)


WEIGHTS: dict[str, float] = {
    "Abstract": 0.20,
    "Introduction": 0.20,
    "Methodology": 0.25,
    "Results": 0.20,
    "Conclusion": 0.15,
}


def _contains_any(text: str, keywords: list[str]) -> bool:
    text_lower = text.lower()
    return any(
        re.search(r"\b" + re.escape(word) + r"\b", text_lower)
        for word in keywords
    )


def _count_citations(text: str) -> int:
    numeric = re.findall(r"\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]", text)
    author_year = re.findall(
        r"\([A-Z][A-Za-z-]+(?:\s+et\s+al\.)?,?\s*(?:19|20)\d{2}\)",
        text,
    )
    return len(numeric) + len(author_year)


def evaluate_section(section_name: str, text: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add_check(description: str, passed: bool, feedback: str) -> None:
        checks.append(
            {
                "check": description,
                "status": "PASS" if passed else "NEEDS IMPROVEMENT",
                "feedback": feedback,
                "score": 1 if passed else 0,
            }
        )

    if not text.strip():
        return {
            "section": section_name,
            "words": 0,
            "score": 0.0,
            "status": "SECTION MISSING",
            "checks": [],
            "suggestions": [f"Add a properly labelled {section_name} section."],
        }

    text_lower = text.lower()
    words = word_count(text)

    if section_name == "Abstract":
        add_check(
            "Suitable abstract length (100-350 words)",
            100 <= words <= 350,
            "Keep the abstract concise and include the key research elements.",
        )
        add_check(
            "Research objective identified",
            _contains_any(
                text_lower,
                ["aim", "objective", "purpose", "this study", "this research"],
            ),
            "Clearly state the purpose or objective of the research.",
        )
        add_check(
            "Method or approach mentioned",
            _contains_any(
                text_lower,
                ["method", "approach", "model", "algorithm", "proposed"],
            ),
            "Briefly explain the method or approach used.",
        )
        add_check(
            "Results or findings mentioned",
            _contains_any(
                text_lower,
                [
                    "result",
                    "finding",
                    "accuracy",
                    "performance",
                    "achieved",
                    "improved",
                    "demonstrated",
                ],
            ),
            "Mention the main results or findings.",
        )
        add_check(
            "Conclusion or contribution mentioned",
            _contains_any(
                text_lower,
                [
                    "conclude",
                    "contribution",
                    "shows",
                    "indicates",
                    "demonstrates",
                    "proposes",
                ],
            ),
            "Explain the main outcome or contribution.",
        )
        add_check(
            "Quantitative evidence included",
            bool(re.search(r"\d+(?:\.\d+)?\s*%?", text)),
            "Include an important numerical result when appropriate.",
        )

    elif section_name == "Introduction":
        add_check(
            "Adequate introduction length (150+ words)",
            words >= 150,
            "Expand the background and context if necessary.",
        )
        add_check(
            "Research background present",
            _contains_any(
                text_lower,
                [
                    "background",
                    "research",
                    "technology",
                    "field",
                    "existing",
                    "previous",
                ],
            ),
            "Explain the background of the research topic.",
        )
        add_check(
            "Problem statement present",
            _contains_any(
                text_lower,
                ["problem", "challenge", "issue", "difficulty", "limitation"],
            ),
            "Clearly identify the problem being addressed.",
        )
        add_check(
            "Research gap identified",
            _contains_any(
                text_lower,
                [
                    "gap",
                    "however",
                    "limited",
                    "lack of",
                    "not addressed",
                    "remains unexplored",
                ],
            ),
            "Explain what existing research has not addressed.",
        )
        add_check(
            "Research objective present",
            _contains_any(
                text_lower,
                [
                    "objective",
                    "aim",
                    "purpose",
                    "this study",
                    "this paper",
                    "this research",
                ],
            ),
            "State the objective of the research.",
        )
        add_check(
            "References or citations present",
            _count_citations(text) > 0,
            "Support background statements with relevant citations.",
        )

    elif section_name == "Methodology":
        add_check(
            "Adequate methodology length (150+ words)",
            words >= 150,
            "Provide sufficient detail about the research procedure.",
        )
        add_check(
            "Data or sample described",
            _contains_any(
                text_lower,
                [
                    "dataset",
                    "data",
                    "sample",
                    "participants",
                    "survey",
                    "images",
                    "records",
                ],
            ),
            "Describe the dataset, sample or research material.",
        )
        add_check(
            "Procedure or research approach explained",
            _contains_any(
                text_lower,
                [
                    "procedure",
                    "process",
                    "steps",
                    "approach",
                    "framework",
                    "workflow",
                    "experiment",
                ],
            ),
            "Explain the research process step by step.",
        )
        add_check(
            "Tools, techniques or models identified",
            _contains_any(
                text_lower,
                [
                    "python",
                    "software",
                    "model",
                    "algorithm",
                    "tool",
                    "framework",
                    "library",
                    "machine learning",
                ],
            ),
            "Identify the tools, models or techniques used.",
        )
        add_check(
            "Evaluation method identified",
            _contains_any(
                text_lower,
                [
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "evaluation",
                    "metric",
                    "performance",
                    "error rate",
                    "validation",
                ],
            ),
            "Explain how the proposed method is evaluated.",
        )
        add_check(
            "Implementation or reproducibility details",
            _contains_any(
                text_lower,
                [
                    "parameter",
                    "configuration",
                    "training",
                    "testing",
                    "implementation",
                    "version",
                    "experimental setup",
                ],
            ),
            "Add details that would help another researcher reproduce the work.",
        )

    elif section_name == "Results":
        add_check(
            "Adequate results length (100+ words)",
            words >= 100,
            "Explain the findings in sufficient detail.",
        )
        add_check(
            "Findings discussed",
            _contains_any(
                text_lower,
                [
                    "result",
                    "observed",
                    "found",
                    "shows",
                    "indicates",
                    "demonstrates",
                ],
            ),
            "Clearly explain what the experiments revealed.",
        )
        add_check(
            "Numerical evidence present",
            bool(re.search(r"\d+(?:\.\d+)?\s*%?", text)),
            "Include numerical results where applicable.",
        )
        add_check(
            "Performance or evaluation metrics present",
            _contains_any(
                text_lower,
                [
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "rmse",
                    "mae",
                    "performance",
                    "score",
                ],
            ),
            "Report suitable evaluation metrics.",
        )
        add_check(
            "Comparison or interpretation present",
            _contains_any(
                text_lower,
                [
                    "compared",
                    "comparison",
                    "improved",
                    "higher",
                    "lower",
                    "baseline",
                    "previous",
                    "whereas",
                ],
            ),
            "Interpret the results or compare them with a baseline.",
        )
        add_check(
            "Figures or tables referenced",
            bool(re.search(r"\b(fig(?:ure)?s?|tables?)\s*\.?\s*\d+", text_lower)),
            "Reference relevant figures or tables in the text, if applicable.",
        )

    elif section_name == "Conclusion":
        add_check(
            "Adequate conclusion length (80+ words)",
            words >= 80,
            "Provide a meaningful summary of the research.",
        )
        add_check(
            "Main findings summarized",
            _contains_any(
                text_lower,
                [
                    "result",
                    "finding",
                    "demonstrated",
                    "showed",
                    "conclude",
                    "conclusion",
                ],
            ),
            "Summarize the most important research findings.",
        )
        add_check(
            "Research contribution explained",
            _contains_any(
                text_lower,
                [
                    "contribution",
                    "proposed",
                    "developed",
                    "achieved",
                    "introduced",
                    "provided",
                ],
            ),
            "Explain what the research contributes.",
        )
        add_check(
            "Limitations discussed",
            _contains_any(
                text_lower,
                [
                    "limitation",
                    "constraint",
                    "drawback",
                    "restricted",
                    "shortcoming",
                ],
            ),
            "Discuss limitations of the research.",
        )
        add_check(
            "Future work suggested",
            _contains_any(
                text_lower,
                [
                    "future work",
                    "future research",
                    "further research",
                    "in future",
                    "extension",
                ],
            ),
            "Mention possible future improvements or research.",
        )

    total_checks = len(checks)
    passed_checks = sum(c["score"] for c in checks)
    score = round((passed_checks / total_checks) * 100, 2) if total_checks else 0.0

    if score >= 80:
        status = "GOOD"
    elif score >= 60:
        status = "SATISFACTORY"
    elif score >= 40:
        status = "NEEDS IMPROVEMENT"
    else:
        status = "WEAK"

    suggestions = [
        c["feedback"] for c in checks if c["status"] != "PASS"
    ]

    return {
        "section": section_name,
        "words": words,
        "score": score,
        "status": status,
        "checks": checks,
        "suggestions": suggestions,
    }


def _compute_patentability_indicator(
    document_text: str,
    sections: dict[str, str],
    review_results: dict[str, dict[str, Any]],
    overall_score: float,
) -> dict[str, Any]:
    """Assess technical innovation level, commercial potential, and filing recommendation."""
    text_lower = document_text.lower()

    innovation_terms = [
        "novel", "propose", "proposed", "new framework", "new architecture",
        "algorithm", "method", "mechanism", "pipeline", "system", "device",
        "apparatus", "outperforms", "improved", "optimization", "patent",
        "proprietary", "automated", "real-time", "hybrid", "model",
    ]
    commercial_terms = [
        "industry", "industrial", "commercial", "clinical", "application",
        "deployment", "scalable", "scalability", "cost-effective", "cost",
        "efficiency", "enterprise", "market", "product", "production",
        "real-world", "practical", "platform", "workflow", "healthcare",
        "manufacturing", "automated", "throughput", "latency",
    ]

    innov_hits = [t for t in innovation_terms if re.search(r"\b" + re.escape(t) + r"\b", text_lower)]
    comm_hits = [t for t in commercial_terms if re.search(r"\b" + re.escape(t) + r"\b", text_lower)]

    meth_score = review_results.get("Methodology", {}).get("score", 0)
    res_score = review_results.get("Results", {}).get("score", 0)
    has_quant = bool(re.search(r"\b\d+(?:\.\d+)?\s*%", document_text))

    innov_points = len(innov_hits) + (3 if meth_score >= 75 else 0) + (2 if res_score >= 75 else 0) + (2 if has_quant else 0)
    comm_points = len(comm_hits) + (2 if overall_score >= 75 else 0) + (1 if sections.get("Results") else 0)

    if innov_points >= 9:
        innovation_level = "High"
    elif innov_points >= 5:
        innovation_level = "Moderate"
    else:
        innovation_level = "Emerging"

    if comm_points >= 7:
        commercial_potential = "Strong"
    elif comm_points >= 4:
        commercial_potential = "Moderate"
    else:
        commercial_potential = "Exploratory"

    if innovation_level == "High" and commercial_potential == "Strong":
        recommendation = "Consider Filing (Provisional Patent & Formal Prior-Art Search Recommended)"
    elif innovation_level == "High" or commercial_potential == "Strong":
        recommendation = "Consider Filing After Targeted Prior-Art Search & Claims Refinement"
    else:
        recommendation = "Strengthen Technical Differentiation & Commercial Use-Cases Before Filing"

    signals = []
    if innov_hits:
        signals.append(f"Innovation signals ({len(innov_hits)}): {', '.join(innov_hits[:6])}")
    if comm_hits:
        signals.append(f"Commercial signals ({len(comm_hits)}): {', '.join(comm_hits[:6])}")
    if has_quant:
        signals.append("Quantitative benchmark/percentage evidence present in manuscript")
    if meth_score >= 75:
        signals.append(f"Strong Methodology completeness ({meth_score}%) supporting reproducible claims")

    summary = (
        f"Innovation Level: {innovation_level} | Commercial Potential: {commercial_potential}. "
        f"Recommendation: {recommendation}."
    )

    return {
        "innovation_level": innovation_level,
        "commercial_potential": commercial_potential,
        "recommendation": recommendation,
        "signals_detected": signals,
        "summary": summary,
        "disclaimer": (
            "Heuristic technical & commercial readiness indicator only; "
            "consult a patent attorney and run a formal prior-art search before filing."
        ),
    }


def run_technical_review(filepath: str, filename: str) -> dict[str, Any]:
    """Run Automated Technical Review across all 5 core manuscript sections."""
    raw_text, _ = extract_raw_text(filepath)
    if len(raw_text.strip()) < 100:
        raise ValueError("Unable to extract sufficient text from uploaded file.")

    document_text = clean_text(raw_text)
    sections = extract_sections(document_text)

    review_results: dict[str, dict[str, Any]] = {}
    for section_name, section_text in sections.items():
        review_results[section_name] = evaluate_section(section_name, section_text)

    overall_score = round(
        sum(
            review_results[name]["score"] * weight
            for name, weight in WEIGHTS.items()
        ),
        2,
    )

    if overall_score >= 80:
        overall_status = "GOOD"
    elif overall_score >= 60:
        overall_status = "SATISFACTORY"
    elif overall_score >= 40:
        overall_status = "NEEDS IMPROVEMENT"
    else:
        overall_status = "WEAK"

    summary_rows = [
        {
            "Section": name,
            "Weight": f"{int(WEIGHTS[name] * 100)}%",
            "Word Count": result["words"],
            "Quality Score (%)": result["score"],
            "Status": result["status"],
            "Passed Checks": sum(1 for c in result["checks"] if c["status"] == "PASS"),
            "Total Checks": len(result["checks"]),
        }
        for name, result in review_results.items()
    ]

    all_suggestions = [
        {"Section": name, "Suggestion": suggestion}
        for name, result in review_results.items()
        for suggestion in result["suggestions"]
    ]

    strengths = [
        f"{name} scored {res['score']}% ({res['status']}, {res['words']} words)."
        for name, res in review_results.items()
        if res["score"] >= 80
    ]
    if not strengths:
        detected = [name for name, res in review_results.items() if res["words"] > 0]
        if detected:
            strengths.append(f"Detected {len(detected)} core manuscript section(s): {', '.join(detected)}.")

    weaknesses = [
        f"{name} is missing from the manuscript."
        for name, res in review_results.items()
        if res["words"] == 0
    ] + [
        f"{name} scored {res['score']}% ({res['status']}): {res['suggestions'][0]}"
        for name, res in review_results.items()
        if 0 < res["score"] < 80 and res["suggestions"]
    ]
    if not weaknesses:
        weaknesses.append("All 5 sections met >= 80% technical completeness criteria.")

    patentability = _compute_patentability_indicator(
        document_text, sections, review_results, overall_score
    )

    return {
        "filename": filename,
        "overall_score": overall_score,
        "overall_status": overall_status,
        "sections_detected": sum(1 for r in review_results.values() if r["words"] > 0),
        "total_words": word_count(document_text),
        "summary_rows": summary_rows,
        "sections": review_results,
        "suggestions": all_suggestions,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "patentability_indicator": patentability,
        "disclaimer": (
            "Checklist-based structural and completeness assessment; "
            "not a scientific validity or originality certification."
        ),
    }
