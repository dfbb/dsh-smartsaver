# P1 Neon Discovery Prompt: Pre-Execution Capability Questions

You are running offline P1 capability discovery for `dsh-smartsaver`.

## Strict Data Boundary (Anti-Leakage Rule)

1. Read **ONLY** `data/processed/p1_discovery_diff.json`.
2. **NEVER** read `data/processed/benchmark_results.parquet`, `data/dataset_split_manifest.json`, `data/raw/`, or any `cv_train`, `auto_gate_val`, or `frozen_milestone_holdout` tasks/files.
3. Inspect all tasks in `data/processed/p1_discovery_diff.json` (the file is already sorted so high-contrast tasks appear first, including tasks where `deepseek-flash` fails while strong models succeed, cross-strong divergence cases, and MaxxBench same-`group_key` variant pairs).

## Goal

Discover **30 to 60** concrete, observable, pre-execution capability questions that explain **why cheap/fast models (`deepseek-flash`) and stronger models (`claude-opus-5-5`, `claude-sonnet-5-5`, `claude-fable-5-2`, `gpt-6.2-sol`, `gpt-6.2-astra`) succeed or fail differently** across the observed `discovery` tasks.

Do **NOT** impose a preset taxonomy or guess generic categories from memory. Derive every question directly from concrete differences you observe in `data/processed/p1_discovery_diff.json` (including contrasting pairs in the same `group_key` where one variant passes on Flash and another fails).

## Hard Quality & Gate Requirements

Every candidate question MUST pass both schema validation and the P1 **Label Reliability Gate** (dual strong teachers `claude-opus-5-5` & `gpt-6.2-sol` agreement **>= 85%**, and Cloudflare **Clef** match on teacher-agreed labels **>= 80%**):

1. **Strictly Pre-Execution Observable (Zero Train-Serve Skew):**
   - Each question MUST be answerable solely from the user request / task description (`task_text`) **before** any tools run, files are opened, or outputs exist.
   - **NEVER** ask about post-execution properties (e.g., number of files edited, test suite outcomes, tool output length, runtime duration, or final patch size).

2. **Concrete, Unambiguous Wording (High Agreement & Clef-Friendly):**
   - Avoid vague or subjective words like *"hard"*, *"complex"*, *"tricky"*, *"advanced"*, or *"ambiguous"* without a concrete criterion.
   - Phrase each prompt as a sharp, self-contained classification question with clear inclusion/exclusion cues so independent raters and a lightweight classifier (Clef) arrive at the same label.
   - Prefer binary `["yes", "no", "unclear"]` or narrow, mutually exclusive 2–4 concrete labels plus `"unclear"`.

3. **Mandatory `"unclear"` Option & Schema Constraints:**
   - Total count: **between 30 and 60** questions inclusive.
   - Unique `snake_case` `id` for every question (e.g., `"requires_exact_binary_format"`).
   - Non-empty unique `prompt` for every question (no duplicates or minor rewordings of another question).
   - Every `options` array MUST contain **unique non-empty strings** and MUST include `"unclear"` (e.g., `["yes", "no", "unclear"]`).

## Output Format

Write a valid JSON array directly to `data/processed/raw_candidates.json` matching:

```json
[
  {
    "id": "concise_snake_case_id",
    "prompt": "Does the task description explicitly require ...?",
    "options": ["yes", "no", "unclear"]
  }
]
```

After writing `data/processed/raw_candidates.json`, verify schema validity with:

```bash
.venv/bin/python -c "from pathlib import Path; from offline.discovery.validator import validate_candidate_questions; qs = validate_candidate_questions(Path('data/processed/raw_candidates.json')); print(f'Validated {len(qs)} candidates')"
```
