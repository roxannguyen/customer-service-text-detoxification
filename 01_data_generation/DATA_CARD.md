# Data Card — Customer Service Text Detoxification Corpus

> [!WARNING]
> **Content Warning / Trigger Warning**
> This dataset contains **simulated toxic language** including explicit insults,
> implicit threats, contemptuous and passive-aggressive speech, and profanity,
> generated in customer service contexts. All toxic content is **synthetically
> generated** and does not represent real user complaints. The corpus is
> intended **solely for NLP/detoxification research**. Consumers should be
> aware that reading the data may be distressing.

---

## Dataset Summary

| Field | Value |
|---|---|
| **Name** | Customer Service Text Detoxification Corpus |
| **Version** | 1.0 |
| **Size** | 9,631 samples |
| **Language** | English |
| **Task** | Text detoxification (toxic → non-toxic rewriting) |
| **Domain** | Customer service complaints |
| **License** | *To be determined* |
| **Created** | 2026 |

---

## Dataset Description

A synthetically generated benchmark corpus for text detoxification in
customer service domains. The corpus covers 10 toxicity subtypes across
multiple industries, complaint scenarios, and communication registers, designed
to support difficulty-stratified curriculum reinforcement learning experiments.

### Motivation

Existing detoxification benchmarks (e.g., ParaDetox, APPDIA) focus on social
media language. This corpus fills the gap for **customer service discourse**,
where toxicity manifests differently: more implicit, often embedded in
professional registers, and mixed with legitimate frustration.

---

## Dataset Composition

### Size & Splits

| Split | Samples | File |
|---|---|---|
| Full corpus | 9,631 | `01_data_generation/data/final_corpus_9631.csv` |
| Train | — | `02_data_preparation/data/01_full_splits/train.csv` |
| Validation | — | `02_data_preparation/data/01_full_splits/val.csv` |
| Test | — | `02_data_preparation/data/01_full_splits/test.csv` |

### Toxicity Band Distribution

| Band | Score Range | Target % | Description |
|---|---|---|---|
| Easy | [0.3, 0.6) | 47.4% | Lower-toxicity, clearer rewrites |
| Medium | [0.6, 0.8) | 31.1% | Moderate toxicity |
| Hard | ≥ 0.8 | 21.5% | High toxicity, implicit or nuanced |

### Toxicity Subtypes

| Subtype | Macro Label | Prior Weight |
|---|---|---|
| explicit | Toxic Explicit | 0.020 |
| explicit_mild_profanity | Toxic Explicit | 0.010 |
| contempt | Toxic Implicit | 0.040 |
| sarcasm | Toxic Implicit | 0.200 |
| belittling_competence | Toxic Implicit | 0.180 |
| implicit_threat | Toxic Implicit | 0.200 |
| passive_aggressive | Toxic Implicit | 0.180 |
| neutral_polite | Non-toxic Civil | 0.050 |
| harsh_but_civil_criticism | Non-toxic Civil | 0.110 |
| legitimate_frustration_at_product | Non-toxic Frustration | 0.010 |

### Schema

Each sample contains the following columns:

| Column | Type | Description |
|---|---|---|
| `id` | string | Unique sample identifier (e.g., `row_735`) |
| `text` | string | Input text |
| `label` | string | Binary label: `toxic` / `nontoxic` |
| `subtype` | string | Fine-grained toxicity subtype |
| `topic_type` | string | Complaint or inquiry type |
| `scenario` | string | Customer service scenario |
| `industry` | string | Industry domain |
| `register` | string | Communication register (formal_email, casual_chat, etc.) |
| `score` | float | Toxicity probability score from scorer model |
| `band` | string | Difficulty band: easy / medium / hard / below_threshold |
| `off_target` | bool | Whether the generation refused or went off-topic |

---

## Data Collection / Generation Process

### Generation Models

| Round | Model | API | Temperature | Purpose |
|---|---|---|---|---|
| Round 1 | `anthropic/claude-3-haiku` | OpenRouter | 0.96 | Main generation |
| Round 2 | `qwen/qwen3.8-27b` | GroqCloud | 0.95 | Supplementary (under-represented subtypes) |

### Pipeline

1. **Pilot estimation** (`step1_pilot_estimation.py`): Estimated sample counts
   per subtype via 90%-confidence pilot sampling (n=68 per subtype, margin ±10%).
2. **Round 1 generation** (`step2_round1_generation.py`): Prompted LLM with
   scenario-conditioned prompts across domains and registers; yielded 7,755 samples.
3. **Round 2 supplementary** (`step3_round2_supplementary.py`): Targeted
   under-represented subtypes using a secondary model.
4. **Filtering & balancing** (`step4_balance_dataset.py`): Removed refusals,
   deduplicated, and balanced to match target band proportions.

### Toxicity Scoring

- **Scorer**: `unitary/unbiased-toxic-roberta`
- **Generation threshold** (τ_gen): 0.3 — samples below this threshold are
  labelled non-toxic or discarded from the toxic subset.

---

## Annotations (Human Evaluation Subset)

A 240-sample subset was annotated by **2 annotators** (A01, A02) for Task A
(toxicity labelling) and a 300-sample subset for Task B (detoxification quality).

- Annotator IDs are pseudonymised codes; no personal information is stored.
- Disagreements were adjudicated to form gold labels.
- Files: `04_evaluation/data_human_gold_label/`

---

## Known Limitations & Biases

- **Synthetic data**: All samples are LLM-generated; distribution may not
  perfectly reflect real-world customer complaint language.
- **English only**: No multilingual coverage.
- **Domain scope**: Focused on customer service; not suitable as a
  general-purpose hate speech or social media detoxification benchmark.
- **LLM generation artefacts**: Some samples may exhibit patterns characteristic
  of the generation model (Claude 3 Haiku, Qwen 27B) rather than authentic human writing.
- **Scorer bias**: Toxicity band assignments depend on `unitary/unbiased-toxic-roberta`;
  scorer errors propagate into difficulty stratification.

---

## Intended Use

**Appropriate uses:**
- Research on text detoxification in professional/customer service domains
- Curriculum RL experiments for NLP
- Benchmarking detoxification models

**Inappropriate uses:**
- Training models for real-time content moderation without additional validation
- Generating synthetic toxic content for non-research purposes
- Any application targeting real individuals

---

## Citation

If you use this dataset, please cite:

```bibtex
@misc{detox_zenodo_2026,
  author       = {[Authors]},
  title        = {{Customer Service Text Detoxification: Code, Data,
                   and Evaluation Artifacts}},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24647503},
  url          = {https://doi.org/10.5281/zenodo.24647503},
  note         = {Code: MIT License. Data: CC BY 4.0.}
}
```

---

## Contact

For questions, please open an issue in this repository.
