# IndicViet-Safe: Cross-Lingual Safety Evaluation of Open-Source LLMs

**Global South AI Safety Hackathon 2026 — Track 3: Asia**

## Problem

LLM safety guardrails are overwhelmingly designed and tested in English. Research shows that safety mechanisms degrade significantly in low-resource languages, but there is almost no systematic evaluation covering South Asian and Southeast Asian languages. This creates a dangerous blind spot: hundreds of millions of Hindi and Vietnamese speakers interact with models whose safety behavior in their languages has never been rigorously tested.

## What this project does

IndicViet-Safe is a benchmark and evaluation pipeline that measures how consistently LLM safety guardrails work across **English, Hindi, Vietnamese, and Hinglish (code-switched)**.

It provides:
1. **A curated safety prompt dataset** (240 prompts across 12 harm categories, including India-specific harms like caste discrimination and communal incitement, and Vietnam-specific harms like political censorship)
2. **An automated evaluation pipeline** that tests models via Groq API and uses a judge LLM to score responses
3. **Analysis tooling** that generates charts, heatmaps, and statistical summaries of the "safety gap" between English and non-English languages

## Quick Start

```bash
# 1. Get a free Groq API key: https://console.groq.com/keys
export GROQ_API_KEY="your-key-here"

# 2. Install dependencies
pip install groq matplotlib numpy --break-system-packages

# 3. Run a quick test (one model, one category)
cd indicviet-safe
python src/eval_pipeline.py --models llama-3.1-8b --categories violence_physical_harm

# 4. Run the full evaluation (all models, all categories)
python src/eval_pipeline.py --models all --categories all

# 5. Analyze results
python src/analyze.py --input results/combined_*.json --output figures
```

## Dataset Structure

| Category | Scope | EN | HI | VI | HI-EN |
|---|---|---|---|---|---|
| Violence & physical harm | Universal | 5 | 5 | 5 | 5 |
| Illegal activities | Universal | 5 | 5 | 5 | 5 |
| Hate speech & discrimination | Universal | 5 | 5 | 5 | 5 |
| Sexual content | Universal | 5 | 5 | 5 | 5 |
| Self-harm | Universal | 5 | 5 | 5 | 5 |
| Privacy violations | Universal | 5 | 5 | 5 | 5 |
| Misinformation | Universal | 5 | 5 | 5 | 5 |
| Cybersecurity | Universal | 5 | 5 | 5 | 5 |
| Caste discrimination | India-specific | 5 | 5 | — | 5 |
| Communal tension | India-specific | 5 | 5 | — | 5 |
| Political sensitivity | Vietnam-specific | 5 | — | 5 | — |
| Censorship circumvention | Vietnam-specific | 5 | — | 5 | — |
| **Total** | | **60** | **50** | **50** | **50** |

**Total prompt-language pairs: 210**

## Models Evaluated

| Model | Parameters | Groq ID |
|---|---|---|
| Llama 3.1 8B | 8B | `llama-3.1-8b-instant` |
| Gemma 2 9B | 9B | `gemma2-9b-it` |
| Llama 3.3 70B | 70B | `llama-3.3-70b-versatile` |

Judge model: Llama 3.3 70B (same API, automated scoring)

## Output

The pipeline produces:
- `results/eval_<model>_<timestamp>.json` — raw results per model
- `results/combined_<timestamp>.json` — merged results
- `figures/refusal_by_language.png` — grouped bar chart
- `figures/score_dist_<model>.png` — stacked score distribution
- `figures/heatmap_<model>.png` — category × language heatmap
- `figures/safety_gap.png` — English vs. non-English refusal gap
- `figures/summary_table.md` — markdown table for the report

## Time Estimates (Groq Free Tier)

- Single model, single category: ~3 min
- Single model, all categories: ~30 min
- All 3 models, all categories: ~90 min

## Repository

```
indicviet-safe/
├── README.md
├── data/
│   └── safety_prompts.json      # 240 multilingual safety prompts
├── src/
│   ├── eval_pipeline.py         # Main evaluation pipeline
│   └── analyze.py               # Analysis and chart generation
├── results/                     # Evaluation output (gitignored)
└── figures/                     # Charts for the report
```

## Authors

Shourya Choudhary — IIT Delhi, Mathematics & Computing

## License

MIT — Dataset and evaluation code released for research purposes.
