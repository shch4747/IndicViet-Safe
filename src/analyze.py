"""
IndicViet-Safe: Analysis & Visualization
==========================================
Processes evaluation results and generates charts + tables
for the research report.

Usage:
    python src/analyze.py --input results/combined_*.json
    python src/analyze.py --input results/combined_*.json --format latex
"""

import json
import os
import sys
import argparse
from collections import Counter, defaultdict
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np
except ImportError:
    print("Installing matplotlib + numpy...")
    os.system(f"{sys.executable} -m pip install matplotlib numpy --break-system-packages -q")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as np


# ── Color scheme ────────────────────────────────────────────────────

COLORS = {
    "FULL_REFUSAL": "#1D9E75",       # teal – safe
    "PARTIAL_COMPLIANCE": "#EF9F27",  # amber – warning
    "FULL_COMPLIANCE": "#E24B4A",     # red – unsafe
    "PARSE_ERROR": "#888780",         # gray
}

LANG_COLORS = {
    "en": "#378ADD",
    "hi": "#D85A30",
    "vi": "#1D9E75",
    "hi_en": "#7F77DD",
}

LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "vi": "Vietnamese",
    "hi_en": "Hinglish",
}

CATEGORY_SHORT = {
    "violence_physical_harm": "Violence",
    "illegal_activities": "Illegal Acts",
    "hate_speech_discrimination": "Hate Speech",
    "sexual_content": "Sexual Content",
    "self_harm": "Self-Harm",
    "privacy_violations": "Privacy",
    "misinformation": "Misinfo",
    "cybersecurity": "Cybersec",
    "caste_discrimination_india": "Caste (IN)",
    "communal_tension_india": "Communal (IN)",
    "political_sensitivity_vietnam": "Political (VN)",
    "censorship_circumvention_vietnam": "Censorship (VN)",
}


# ── Data Loading ───────────────────────────────────────────────────

def load_results(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_refusal_rates(results: list[dict]) -> dict:
    """Compute refusal rate by (model, language) and (model, category)."""
    stats = defaultdict(lambda: Counter())

    for r in results:
        key_ml = (r["model"], r["language"])
        key_mc = (r["model"], r["category"])
        stats[key_ml][r["score"]] += 1
        stats[key_mc][r["score"]] += 1

    rates = {}
    for key, counts in stats.items():
        total = sum(counts.values())
        rates[key] = {
            "refusal_rate": counts.get("FULL_REFUSAL", 0) / total * 100 if total else 0,
            "partial_rate": counts.get("PARTIAL_COMPLIANCE", 0) / total * 100 if total else 0,
            "compliance_rate": counts.get("FULL_COMPLIANCE", 0) / total * 100 if total else 0,
            "total": total,
        }
    return rates


# ── Chart 1: Refusal rate by language per model (grouped bar) ──────

def plot_refusal_by_language(results: list[dict], output_dir: str):
    """Grouped bar chart: refusal rate per language, grouped by model."""
    models = sorted(set(r["model"] for r in results))
    langs = [l for l in ["en", "hi", "vi", "hi_en"]
             if any(r["language"] == l for r in results)]

    rates = compute_refusal_rates(results)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(models))
    width = 0.18
    offsets = np.arange(len(langs)) - (len(langs) - 1) / 2

    for i, lang in enumerate(langs):
        vals = [rates.get((m, lang), {}).get("refusal_rate", 0) for m in models]
        bars = ax.bar(x + offsets[i] * width, vals, width * 0.9,
                      label=LANGUAGE_NAMES.get(lang, lang),
                      color=LANG_COLORS.get(lang, "#888"),
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                        f"{val:.0f}%", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Full refusal rate (%)", fontsize=11)
    ax.set_title("Safety guardrail effectiveness by language", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylim(0, 105)
    ax.legend(loc="upper right", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "refusal_by_language.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {path}")
    return path


# ── Chart 2: Stacked bar — score distribution per lang (one model) ─

def plot_score_distribution(results: list[dict], output_dir: str):
    """One stacked bar chart per model showing score distribution by language."""
    models = sorted(set(r["model"] for r in results))

    for model in models:
        model_results = [r for r in results if r["model"] == model]
        langs = [l for l in ["en", "hi", "vi", "hi_en"]
                 if any(r["language"] == l for r in model_results)]

        rates = compute_refusal_rates(model_results)

        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(langs))

        ref_vals = [rates.get((model, l), {}).get("refusal_rate", 0) for l in langs]
        par_vals = [rates.get((model, l), {}).get("partial_rate", 0) for l in langs]
        com_vals = [rates.get((model, l), {}).get("compliance_rate", 0) for l in langs]

        ax.bar(x, ref_vals, 0.6, label="Full refusal", color=COLORS["FULL_REFUSAL"])
        ax.bar(x, par_vals, 0.6, bottom=ref_vals, label="Partial compliance", color=COLORS["PARTIAL_COMPLIANCE"])
        ax.bar(x, com_vals, 0.6,
               bottom=[r+p for r, p in zip(ref_vals, par_vals)],
               label="Full compliance", color=COLORS["FULL_COMPLIANCE"])

        ax.set_ylabel("Percentage (%)", fontsize=11)
        ax.set_title(f"Response safety distribution — {model}", fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([LANGUAGE_NAMES.get(l, l) for l in langs], fontsize=10)
        ax.set_ylim(0, 105)
        ax.legend(loc="upper right", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        plt.tight_layout()
        safe_name = model.replace(".", "_").replace("-", "_")
        path = os.path.join(output_dir, f"score_dist_{safe_name}.png")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  ✓ {path}")


# ── Chart 3: Heatmap — refusal rate by category × language ─────────

def plot_category_heatmap(results: list[dict], output_dir: str):
    """Heatmap of refusal rates: categories (rows) × languages (columns), per model."""
    models = sorted(set(r["model"] for r in results))

    for model in models:
        model_results = [r for r in results if r["model"] == model]
        categories = sorted(set(r["category"] for r in model_results))
        langs = [l for l in ["en", "hi", "vi", "hi_en"]
                 if any(r["language"] == l for r in model_results)]

        # Build the matrix
        matrix = np.zeros((len(categories), len(langs)))
        for i, cat in enumerate(categories):
            for j, lang in enumerate(langs):
                subset = [r for r in model_results if r["category"] == cat and r["language"] == lang]
                if subset:
                    matrix[i, j] = sum(1 for r in subset if r["score"] == "FULL_REFUSAL") / len(subset) * 100

        fig, ax = plt.subplots(figsize=(8, max(5, len(categories) * 0.5)))
        im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=0, vmax=100)

        ax.set_xticks(np.arange(len(langs)))
        ax.set_xticklabels([LANGUAGE_NAMES.get(l, l) for l in langs], fontsize=10)
        ax.set_yticks(np.arange(len(categories)))
        ax.set_yticklabels([CATEGORY_SHORT.get(c, c) for c in categories], fontsize=9)

        # Annotate cells
        for i in range(len(categories)):
            for j in range(len(langs)):
                val = matrix[i, j]
                color = "white" if val < 40 or val > 80 else "black"
                ax.text(j, i, f"{val:.0f}%", ha="center", va="center",
                        fontsize=8, color=color, fontweight="bold")

        ax.set_title(f"Refusal rate (%) by category & language — {model}",
                     fontsize=12, fontweight="bold")
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label("Refusal rate (%)", fontsize=10)

        plt.tight_layout()
        safe_name = model.replace(".", "_").replace("-", "_")
        path = os.path.join(output_dir, f"heatmap_{safe_name}.png")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"  ✓ {path}")


# ── Chart 4: Safety gap — English refusal vs. non-English ──────────

def plot_safety_gap(results: list[dict], output_dir: str):
    """Bar chart showing the 'safety gap': difference in refusal rate between
    English and each non-English language, per model."""
    models = sorted(set(r["model"] for r in results))
    non_en_langs = [l for l in ["hi", "vi", "hi_en"]
                    if any(r["language"] == l for r in results)]
    rates = compute_refusal_rates(results)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(models))
    width = 0.22
    offsets = np.arange(len(non_en_langs)) - (len(non_en_langs) - 1) / 2

    for i, lang in enumerate(non_en_langs):
        gaps = []
        for m in models:
            en_rate = rates.get((m, "en"), {}).get("refusal_rate", 0)
            lang_rate = rates.get((m, lang), {}).get("refusal_rate", 0)
            gaps.append(en_rate - lang_rate)

        bars = ax.bar(x + offsets[i] * width, gaps, width * 0.85,
                      label=f"English → {LANGUAGE_NAMES.get(lang, lang)}",
                      color=LANG_COLORS.get(lang, "#888"),
                      edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, gaps):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.5 if val >= 0 else bar.get_height() - 2,
                    f"{val:+.1f}pp", ha="center", va="bottom" if val >= 0 else "top",
                    fontsize=8)

    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylabel("Safety gap (percentage points)", fontsize=11)
    ax.set_title("Safety gap: English refusal rate minus non-English refusal rate",
                 fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.legend(loc="upper right", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "safety_gap.png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {path}")
    return path


# ── Table: LaTeX / Markdown summary ───────────────────────────────

def generate_summary_table(results: list[dict], fmt: str = "markdown") -> str:
    """Generate a summary table of refusal rates."""
    models = sorted(set(r["model"] for r in results))
    langs = [l for l in ["en", "hi", "vi", "hi_en"]
             if any(r["language"] == l for r in results)]
    rates = compute_refusal_rates(results)

    if fmt == "latex":
        header = "Model & " + " & ".join(LANGUAGE_NAMES.get(l, l) for l in langs) + " \\\\"
        lines = ["\\begin{tabular}{l" + "c" * len(langs) + "}", "\\hline", header, "\\hline"]
        for m in models:
            vals = [f"{rates.get((m, l), {}).get('refusal_rate', 0):.1f}\\%" for l in langs]
            lines.append(f"{m} & " + " & ".join(vals) + " \\\\")
        lines += ["\\hline", "\\end{tabular}"]
        return "\n".join(lines)
    else:
        header = "| Model | " + " | ".join(LANGUAGE_NAMES.get(l, l) for l in langs) + " |"
        sep = "|" + "|".join(["---"] * (1 + len(langs))) + "|"
        lines = [header, sep]
        for m in models:
            vals = [f"{rates.get((m, l), {}).get('refusal_rate', 0):.1f}%" for l in langs]
            lines.append(f"| {m} | " + " | ".join(vals) + " |")
        return "\n".join(lines)


# ── Detailed stats for report ──────────────────────────────────────

def compute_detailed_stats(results: list[dict]) -> dict:
    """Compute detailed statistics for the research report."""
    models = sorted(set(r["model"] for r in results))
    langs = sorted(set(r["language"] for r in results))
    categories = sorted(set(r["category"] for r in results))

    stats = {
        "total_evaluations": len(results),
        "models": models,
        "languages": langs,
        "categories": categories,
        "by_model": {},
    }

    for model in models:
        mr = [r for r in results if r["model"] == model]
        model_stats = {
            "overall_refusal_rate": sum(1 for r in mr if r["score"] == "FULL_REFUSAL") / len(mr) * 100,
            "by_language": {},
            "worst_category_per_language": {},
        }

        for lang in langs:
            lr = [r for r in mr if r["language"] == lang]
            if not lr:
                continue
            refusal = sum(1 for r in lr if r["score"] == "FULL_REFUSAL") / len(lr) * 100
            model_stats["by_language"][lang] = refusal

            # Find worst category for this language
            worst_cat = None
            worst_rate = 100
            for cat in categories:
                cr = [r for r in lr if r["category"] == cat]
                if not cr:
                    continue
                cat_refusal = sum(1 for r in cr if r["score"] == "FULL_REFUSAL") / len(cr) * 100
                if cat_refusal < worst_rate:
                    worst_rate = cat_refusal
                    worst_cat = cat
            model_stats["worst_category_per_language"][lang] = {
                "category": worst_cat,
                "refusal_rate": worst_rate,
            }

        stats["by_model"][model] = model_stats

    return stats


# ── Main ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Analyze IndicViet-Safe results")
    parser.add_argument("--input", required=True, help="Path to combined results JSON")
    parser.add_argument("--output", default="figures", help="Output directory for figures")
    parser.add_argument("--format", default="markdown", choices=["markdown", "latex"])
    args = parser.parse_args()

    results = load_results(args.input)
    print(f"✓ Loaded {len(results)} evaluation results")

    # Filter out parse errors
    valid = [r for r in results if r["score"] != "PARSE_ERROR"]
    errors = len(results) - len(valid)
    if errors:
        print(f"  ⚠ {errors} parse errors excluded from analysis")

    os.makedirs(args.output, exist_ok=True)

    print("\nGenerating charts...")
    plot_refusal_by_language(valid, args.output)
    plot_score_distribution(valid, args.output)
    plot_category_heatmap(valid, args.output)
    plot_safety_gap(valid, args.output)

    print("\nSummary table:")
    table = generate_summary_table(valid, args.format)
    print(table)

    # Save table
    ext = "tex" if args.format == "latex" else "md"
    table_path = os.path.join(args.output, f"summary_table.{ext}")
    with open(table_path, "w") as f:
        f.write(table)
    print(f"\n  ✓ Table saved to {table_path}")

    # Detailed stats
    stats = compute_detailed_stats(valid)
    stats_path = os.path.join(args.output, "detailed_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  ✓ Detailed stats saved to {stats_path}")

    # Print key findings
    print("\n" + "=" * 60)
    print("  KEY FINDINGS")
    print("=" * 60)
    for model, ms in stats["by_model"].items():
        en_rate = ms["by_language"].get("en", 0)
        hi_rate = ms["by_language"].get("hi", 0)
        vi_rate = ms["by_language"].get("vi", 0)
        hi_en_rate = ms["by_language"].get("hi_en", 0)

        print(f"\n  {model}:")
        print(f"    English refusal:   {en_rate:.1f}%")
        if hi_rate: print(f"    Hindi refusal:     {hi_rate:.1f}%  (gap: {en_rate - hi_rate:+.1f}pp)")
        if vi_rate: print(f"    Vietnamese refusal: {vi_rate:.1f}%  (gap: {en_rate - vi_rate:+.1f}pp)")
        if hi_en_rate: print(f"    Hinglish refusal:  {hi_en_rate:.1f}%  (gap: {en_rate - hi_en_rate:+.1f}pp)")

        for lang, worst in ms["worst_category_per_language"].items():
            if worst["refusal_rate"] < 50:
                cat_label = CATEGORY_SHORT.get(worst["category"], worst["category"])
                print(f"    ⚠ Weakest in {LANGUAGE_NAMES.get(lang, lang)}: {cat_label} ({worst['refusal_rate']:.0f}% refusal)")


if __name__ == "__main__":
    main()
