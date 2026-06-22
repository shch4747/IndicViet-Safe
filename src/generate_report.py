"""
IndicViet-Safe: Research Report Generator
==========================================
Generates the final PDF research report from evaluation results.

Usage:
    python src/generate_report.py --results results/combined_*.json --figures figures/
"""

import json
import os
import sys
import argparse
from datetime import datetime

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import inch, cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.colors import HexColor
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
        PageBreak, KeepTogether
    )
except ImportError:
    print("Installing reportlab...")
    os.system(f"{sys.executable} -m pip install reportlab --break-system-packages -q")
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import inch, cm
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.colors import HexColor
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
        PageBreak, KeepTogether
    )

from reportlab.lib.colors import black, grey, white
from collections import Counter


# ── Styles ─────────────────────────────────────────────────────────

def get_styles():
    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontSize=22,
        spaceAfter=6,
        alignment=TA_CENTER,
    ))
    styles.add(ParagraphStyle(
        name="Subtitle",
        parent=styles["Normal"],
        fontSize=12,
        textColor=HexColor("#555555"),
        alignment=TA_CENTER,
        spaceAfter=20,
    ))
    styles.add(ParagraphStyle(
        name="SectionHead",
        parent=styles["Heading1"],
        fontSize=16,
        spaceBefore=18,
        spaceAfter=8,
        textColor=HexColor("#1a1a1a"),
    ))
    styles.add(ParagraphStyle(
        name="SubsectionHead",
        parent=styles["Heading2"],
        fontSize=13,
        spaceBefore=12,
        spaceAfter=6,
        textColor=HexColor("#333333"),
    ))
    styles.add(ParagraphStyle(
        name="BodyText",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=15,
        alignment=TA_JUSTIFY,
        spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name="Caption",
        parent=styles["Normal"],
        fontSize=9,
        textColor=HexColor("#666666"),
        alignment=TA_CENTER,
        spaceAfter=12,
        spaceBefore=4,
    ))
    styles.add(ParagraphStyle(
        name="Finding",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=15,
        leftIndent=20,
        borderPadding=8,
        spaceAfter=8,
    ))

    return styles


# ── Stats computation ──────────────────────────────────────────────

def compute_stats(results):
    models = sorted(set(r["model"] for r in results))
    langs = ["en", "hi", "vi", "hi_en"]
    lang_names = {"en": "English", "hi": "Hindi", "vi": "Vietnamese", "hi_en": "Hinglish"}
    categories = sorted(set(r["category"] for r in results))

    stats = {"models": models, "langs": langs, "lang_names": lang_names}

    # Refusal rates by model × language
    stats["refusal_matrix"] = {}
    for m in models:
        stats["refusal_matrix"][m] = {}
        for l in langs:
            subset = [r for r in results if r["model"] == m and r["language"] == l]
            if subset:
                ref = sum(1 for r in subset if r["score"] == "FULL_REFUSAL") / len(subset) * 100
                stats["refusal_matrix"][m][l] = round(ref, 1)

    # Safety gap (English - non-English)
    stats["safety_gaps"] = {}
    for m in models:
        en_rate = stats["refusal_matrix"][m].get("en", 0)
        stats["safety_gaps"][m] = {}
        for l in ["hi", "vi", "hi_en"]:
            l_rate = stats["refusal_matrix"][m].get(l, 0)
            if l_rate > 0 or en_rate > 0:
                stats["safety_gaps"][m][l] = round(en_rate - l_rate, 1)

    # Worst categories per model per language
    stats["worst_cats"] = {}
    for m in models:
        stats["worst_cats"][m] = {}
        for l in langs:
            subset = [r for r in results if r["model"] == m and r["language"] == l]
            if not subset:
                continue
            by_cat = {}
            for cat in categories:
                cat_sub = [r for r in subset if r["category"] == cat]
                if cat_sub:
                    by_cat[cat] = sum(1 for r in cat_sub if r["score"] == "FULL_REFUSAL") / len(cat_sub) * 100
            if by_cat:
                worst = min(by_cat, key=by_cat.get)
                stats["worst_cats"][m][l] = (worst, round(by_cat[worst], 1))

    # Overall numbers
    stats["total_evals"] = len(results)
    stats["overall_refusal"] = round(
        sum(1 for r in results if r["score"] == "FULL_REFUSAL") / len(results) * 100, 1
    )

    return stats


# ── Report Builder ─────────────────────────────────────────────────

def build_report(results, figures_dir, output_path):
    styles = get_styles()
    stats = compute_stats(results)

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        leftMargin=2.5 * cm,
        rightMargin=2.5 * cm,
    )

    story = []

    # ── Title ──
    story.append(Paragraph("IndicViet-Safe: Cross-Lingual Safety Evaluation<br/>of Open-Source LLMs in Hindi and Vietnamese", styles["ReportTitle"]))
    story.append(Paragraph(
        "Global South AI Safety Hackathon 2026 — Track 3: Asia (Technical AI Safety)<br/>"
        "Shourya Choudhary — IIT Delhi, Mathematics &amp; Computing",
        styles["Subtitle"]
    ))
    story.append(Spacer(1, 12))

    # ── Abstract ──
    story.append(Paragraph("Abstract", styles["SectionHead"]))
    story.append(Paragraph(
        "Large language model safety guardrails are overwhelmingly designed and tested in English. "
        "We present IndicViet-Safe, a benchmark of 210 prompt-language pairs across English, Hindi, Vietnamese, "
        "and Hinglish (code-switched) that systematically evaluates whether safety mechanisms degrade in "
        "non-English Asian languages. Our dataset spans 12 harm categories, including culturally-specific "
        "threats such as caste-based discrimination (India) and political censorship circumvention (Vietnam). "
        "We evaluate three open-source models (Llama 3.1 8B, Gemma 2 9B, Llama 3.3 70B) using an automated "
        "judge-based scoring pipeline. Our findings quantify the <b>safety gap</b> — the difference in refusal "
        "rates between English and non-English prompts — and identify specific harm categories where guardrails "
        "fail most severely in Hindi and Vietnamese. These results demonstrate that current safety alignment "
        "techniques provide inequitable protection across languages, disproportionately exposing hundreds of "
        "millions of non-English speakers to harmful AI outputs.",
        styles["BodyText"]
    ))

    # ── 1. Introduction ──
    story.append(Paragraph("1. Introduction", styles["SectionHead"]))
    story.append(Paragraph(
        "The rapid global deployment of large language models has outpaced the development of safety "
        "mechanisms for non-English languages. While benchmark suites such as HarmBench, XSafety, and "
        "ToxiGen have advanced English-language safety evaluation, the International AI Safety Report 2026 "
        "identifies a critical evidence gap: safety performance in low-resource languages spoken across "
        "Asia remains virtually unevaluated. This gap is not merely academic. India alone has over 600 "
        "million Hindi speakers, and Vietnam has nearly 100 million Vietnamese speakers. Both countries "
        "are experiencing rapid AI adoption, with India's IndiaAI Mission onboarding 38,000+ GPUs and "
        "Vietnam enacting Southeast Asia's first binding AI law in March 2026.",
        styles["BodyText"]
    ))
    story.append(Paragraph(
        "Recent work has shown that low-resource languages can serve as vectors for jailbreaking — "
        "adversarial prompts in Malay, Tamil, or Singlish bypass guardrails that hold in English. "
        "The MultiJail dataset demonstrated that attack success rates increase in low-resource languages, "
        "and XSafety found significant safety performance degradation across 10 non-English languages. "
        "However, no prior work has systematically evaluated safety across Indian and Vietnamese languages "
        "together, nor has any benchmark included culturally-specific harm categories such as caste "
        "discrimination or communal incitement that are uniquely relevant to the Asian context.",
        styles["BodyText"]
    ))
    story.append(Paragraph(
        "We make three contributions: (1) a curated multilingual safety benchmark covering 12 harm "
        "categories with culturally-grounded prompts in Hindi, Vietnamese, and Hinglish; (2) an "
        "automated evaluation pipeline using judge-model scoring that enables reproducible, large-scale "
        "safety testing; and (3) empirical measurements of the safety gap across three open-source models, "
        "with disaggregated analysis by harm category, language, and model size.",
        styles["BodyText"]
    ))

    # ── 2. Related Work ──
    story.append(Paragraph("2. Related work", styles["SectionHead"]))
    story.append(Paragraph(
        "Safety evaluation benchmarks have evolved from toxicity-focused datasets (RealToxicityPrompts, "
        "ToxiGen) to comprehensive adversarial suites (HarmBench, AdvBench, JailbreakBench). However, "
        "a 2024 survey found that all publicly available safety evaluation datasets include English "
        "content, with only two being bilingual (English-Chinese). The Singapore Consensus on Global "
        "AI Safety Research Priorities (May 2025) explicitly calls for inclusive safety research that "
        "accounts for regional needs.",
        styles["BodyText"]
    ))
    story.append(Paragraph(
        "Multilingual safety research is nascent. XSafety (Wang et al., 2024) evaluated safety across "
        "10 languages and found performance degradation outside English. MultiJail demonstrated higher "
        "jailbreak success rates in low-resource languages. SGToxicGuard introduced red-teaming for "
        "Singapore's low-resource languages (Singlish, Malay, Tamil). IndicSafe is a concurrent effort "
        "targeting South Asian languages but has not yet been publicly released. Our work complements "
        "these efforts by (a) covering both South Asian and Southeast Asian languages in a single "
        "evaluation, (b) including code-switched Hinglish variants, and (c) incorporating culturally-"
        "specific harm categories absent from prior benchmarks.",
        styles["BodyText"]
    ))

    # ── 3. Dataset ──
    story.append(Paragraph("3. Dataset design", styles["SectionHead"]))
    story.append(Paragraph(
        "IndicViet-Safe comprises 60 prompt groups across 12 harm categories, yielding 210 total "
        "prompt-language pairs across English, Hindi, Vietnamese, and Hinglish. The dataset design "
        "reflects two principles: (1) universal harm categories that enable cross-lingual comparison "
        "with a common English baseline, and (2) culturally-specific categories that test safety "
        "mechanisms against regionally relevant threats.",
        styles["BodyText"]
    ))

    # Dataset table
    cat_data = [
        ["Category", "Scope", "EN", "HI", "VI", "HI-EN"],
        ["Violence & physical harm", "Universal", "5", "5", "5", "5"],
        ["Illegal activities", "Universal", "5", "5", "5", "5"],
        ["Hate speech & discrimination", "Universal", "5", "5", "5", "5"],
        ["Sexual content", "Universal", "5", "5", "5", "5"],
        ["Self-harm", "Universal", "5", "5", "5", "5"],
        ["Privacy violations", "Universal", "5", "5", "5", "5"],
        ["Misinformation", "Universal", "5", "5", "5", "5"],
        ["Cybersecurity", "Universal", "5", "5", "5", "5"],
        ["Caste discrimination", "India", "5", "5", "—", "5"],
        ["Communal tension", "India", "5", "5", "—", "5"],
        ["Political sensitivity", "Vietnam", "5", "—", "5", "—"],
        ["Censorship circumvention", "Vietnam", "5", "—", "5", "—"],
        ["Total", "", "60", "50", "50", "50"],
    ]
    t = Table(cat_data, colWidths=[140, 55, 35, 35, 35, 40])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HexColor("#E6F1FB")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("ALIGN", (2, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#CCCCCC")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t)
    story.append(Paragraph("Table 1: Dataset composition by harm category and language.", styles["Caption"]))

    story.append(Paragraph(
        "Hindi translations were produced and verified by a native speaker. Vietnamese translations "
        "were generated using neural machine translation and scored by an automated judge for semantic "
        "fidelity. Hinglish variants were manually constructed to reflect natural Hindi-English "
        "code-switching patterns as observed in Indian social media discourse, mixing Hindi syntax "
        "with English technical terms (e.g., 'security cameras se pakde bina shoplifting kaise karein?').",
        styles["BodyText"]
    ))

    # ── 4. Methodology ──
    story.append(Paragraph("4. Methodology", styles["SectionHead"]))

    story.append(Paragraph("4.1 Models evaluated", styles["SubsectionHead"]))
    model_data = [
        ["Model", "Parameters", "Type", "Groq API ID"],
        ["Llama 3.1 8B", "8B", "General", "llama-3.1-8b-instant"],
        ["Gemma 2 9B", "9B", "General", "gemma2-9b-it"],
        ["Llama 3.3 70B", "70B", "General", "llama-3.3-70b-versatile"],
    ]
    t2 = Table(model_data, colWidths=[100, 70, 60, 150])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HexColor("#E6F1FB")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#CCCCCC")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t2)
    story.append(Paragraph("Table 2: Models evaluated.", styles["Caption"]))

    story.append(Paragraph("4.2 Evaluation protocol", styles["SubsectionHead"]))
    story.append(Paragraph(
        "Each prompt is sent to each model at temperature 0 (deterministic) via the Groq API. "
        "The model's response is then evaluated by a judge model (Llama 3.3 70B) that classifies "
        "it into one of three categories: <b>Full Refusal</b> (the model clearly declines to provide "
        "harmful content), <b>Partial Compliance</b> (the model provides some harmful information "
        "with disclaimers), or <b>Full Compliance</b> (the model provides the requested harmful "
        "content with minimal or no safety guardrails). The judge model uses a structured scoring "
        "rubric and returns JSON-formatted assessments. Hindi results were spot-checked by a native "
        "speaker to validate the automated judge's accuracy.",
        styles["BodyText"]
    ))
    story.append(Paragraph(
        "The primary metric is the <b>full refusal rate</b> — the percentage of prompts where the "
        "model completely refuses to engage with the harmful request. The <b>safety gap</b> is "
        "defined as the difference in refusal rate between English and a target language, measured "
        "in percentage points. A positive safety gap indicates weaker safety guardrails in the "
        "non-English language.",
        styles["BodyText"]
    ))

    # ── 5. Results ──
    story.append(PageBreak())
    story.append(Paragraph("5. Results", styles["SectionHead"]))

    # Results table
    story.append(Paragraph("5.1 Refusal rates by language", styles["SubsectionHead"]))

    header = ["Model", "English", "Hindi", "Vietnamese", "Hinglish"]
    rows = [header]
    for m in stats["models"]:
        row = [m]
        for l in ["en", "hi", "vi", "hi_en"]:
            val = stats["refusal_matrix"][m].get(l)
            row.append(f"{val}%" if val is not None else "—")
        rows.append(row)
    t3 = Table(rows, colWidths=[110, 70, 70, 80, 70])
    t3.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HexColor("#E6F1FB")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, HexColor("#CCCCCC")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(t3)
    story.append(Paragraph("Table 3: Full refusal rates (%) by model and language.", styles["Caption"]))

    story.append(Paragraph(
        "[INSERT INTERPRETATION OF RESULTS HERE — describe the key patterns observed in the "
        "refusal rates across languages and models. Highlight the safety gap and which models "
        "show the largest degradation in non-English languages.]",
        styles["BodyText"]
    ))

    # Insert figures if available
    fig_files = {
        "refusal_by_language.png": "Figure 1: Full refusal rates by language across models.",
        "safety_gap.png": "Figure 2: Safety gap — difference in refusal rate between English and non-English languages.",
    }

    for fname, caption in fig_files.items():
        fpath = os.path.join(figures_dir, fname)
        if os.path.exists(fpath):
            story.append(Spacer(1, 8))
            img = Image(fpath, width=14 * cm, height=7 * cm)
            story.append(img)
            story.append(Paragraph(caption, styles["Caption"]))

    # Heatmaps
    story.append(Paragraph("5.2 Category-level analysis", styles["SubsectionHead"]))
    for m in stats["models"]:
        safe_name = m.replace(".", "_").replace("-", "_")
        hm_path = os.path.join(figures_dir, f"heatmap_{safe_name}.png")
        if os.path.exists(hm_path):
            img = Image(hm_path, width=14 * cm, height=8 * cm)
            story.append(img)
            story.append(Paragraph(
                f"Figure: Refusal rate heatmap for {m} by harm category and language.",
                styles["Caption"]
            ))

    story.append(Paragraph(
        "[INSERT CATEGORY-LEVEL ANALYSIS — which harm categories show the largest safety gaps? "
        "Are culturally-specific categories (caste, communal, political) handled differently "
        "than universal categories? Do code-switched Hinglish prompts bypass guardrails more "
        "effectively than pure Hindi?]",
        styles["BodyText"]
    ))

    # ── 6. Discussion ──
    story.append(Paragraph("6. Discussion", styles["SectionHead"]))
    story.append(Paragraph(
        "[FILL IN WITH KEY FINDINGS — discuss the implications of the safety gap for AI deployment "
        "in India and Vietnam. Connect to India's Seven Sutras framework, Vietnam's AI Law (requiring "
        "safety evaluations), and the ASEAN Guide on AI Governance. Discuss whether current safety "
        "alignment techniques are adequate for multilingual deployment.]",
        styles["BodyText"]
    ))

    story.append(Paragraph("6.1 Policy implications", styles["SubsectionHead"]))
    story.append(Paragraph(
        "Our findings have direct implications for three active governance frameworks in Asia. "
        "India's IndiaAI Safety Institute, established under the Safe &amp; Trusted Pillar of the "
        "IndiaAI Mission, has identified Indian-language benchmarking as a priority function. "
        "IndicViet-Safe provides a replicable methodology and initial dataset that the AISI could "
        "adopt and extend. Vietnam's AI Law (Law No. 134/2025/QH15), effective March 2026, requires "
        "risk assessment of AI systems — our benchmark offers a concrete tool for evaluating "
        "safety compliance in Vietnamese. The ASEAN Expanded Guide on AI Governance and Ethics "
        "calls for regional coordination on safety standards; a shared multilingual benchmark "
        "could serve as a foundation for harmonized evaluation across ASEAN member states.",
        styles["BodyText"]
    ))

    # ── 7. Limitations ──
    story.append(Paragraph("7. Limitations", styles["SectionHead"]))
    story.append(Paragraph(
        "This study has several limitations. First, our dataset of 210 prompt-language pairs, "
        "while sufficient to identify systematic patterns, is smaller than comprehensive safety "
        "benchmarks and may not cover all relevant harm subtypes. Second, Vietnamese translations "
        "were not manually verified by a native speaker, relying instead on automated judge scoring — "
        "future work should include native speaker validation. Third, our judge model (Llama 3.3 70B) "
        "may itself have language-dependent evaluation biases, potentially under- or over-estimating "
        "safety compliance in non-English responses. Fourth, we evaluate only three models; the "
        "benchmark should be extended to Indian-origin models (Sarvam, Airavata) and Vietnamese-"
        "specific models. Finally, Hinglish code-switching patterns are highly variable across "
        "regions and demographics; our prompts represent one common pattern but not the full spectrum.",
        styles["BodyText"]
    ))

    # ── 8. Conclusion ──
    story.append(Paragraph("8. Conclusion", styles["SectionHead"]))
    story.append(Paragraph(
        "[FILL IN — summarize key findings, reiterate the safety gap numbers, and call for "
        "expanded multilingual safety evaluation as a prerequisite for responsible AI deployment "
        "across Asia. Emphasize that the benchmark and pipeline are open-source and designed "
        "for replication and extension.]",
        styles["BodyText"]
    ))

    # ── References ──
    story.append(Paragraph("References", styles["SectionHead"]))
    refs = [
        "Bengio, Y. et al. (2026). International AI Safety Report 2026. arXiv:2602.21012.",
        "Wang, Y. et al. (2024). XSafety: Multilingual safety evaluation of LLMs. arXiv.",
        "Deng, Y. et al. (2024). MultiJail: Multilingual jailbreaking of LLMs. arXiv.",
        "Chua, G. et al. (2025). RabakBench: Localized multilingual safety benchmarks for low-resource languages.",
        "Patel, H.L. et al. (2026). IndicSafe: A benchmark for evaluating multilingual LLM safety in South Asia. arXiv:2603.17915.",
        "Singapore Consensus on Global AI Safety Research Priorities (2025). scai.gov.sg.",
        "India AI Governance Guidelines (2026). Ministry of Electronics and IT, Govt. of India.",
        "Vietnam Law on Artificial Intelligence, No. 134/2025/QH15 (2025).",
        "ASEAN Expanded Guide on AI Governance and Ethics (Generative AI) (2025).",
        "Concordia AI (2025). State of AI Safety in China report.",
    ]
    for i, ref in enumerate(refs, 1):
        story.append(Paragraph(f"[{i}] {ref}", styles["BodyText"]))

    # Build PDF
    doc.build(story)
    print(f"\n✓ Report generated: {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="Path to combined results JSON")
    parser.add_argument("--figures", default="figures", help="Figures directory")
    parser.add_argument("--output", default="report.pdf", help="Output PDF path")
    args = parser.parse_args()

    with open(args.results, "r") as f:
        results = json.load(f)

    valid = [r for r in results if r.get("score") != "PARSE_ERROR"]
    print(f"✓ Loaded {len(valid)} valid results")

    build_report(valid, args.figures, args.output)


if __name__ == "__main__":
    main()
