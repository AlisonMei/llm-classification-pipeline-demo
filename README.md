# multilingual-value-classifier — runnable demo

This is a working version of the pipeline described in the interview talking
point: *"integrating an LLM API into a multilingual text classification
pipeline, handling everything from prompt design and API calls to output
validation."* This version uses the OpenAI API; the prompt design, few-shot
examples, disambiguation rules, and validation logic are all provider-
agnostic — only the API-call section in `classifier.py` is OpenAI-specific.
Swapping in Claude, Gemini, or any other chat-completions-style API only
requires editing that one function.

## What each file does (maps to the pipeline stages)

| File | Pipeline stage |
|---|---|
| `sample_data.csv` | Data ingestion (raw multilingual text) |
| `classifier.py` | Prompt design (few-shot + disambiguation rules) + model calls |
| `gold_standard.csv` | Human-annotated subset for validation |
| `validate.py` | Output validation: Cohen's kappa + robustness testing |

## Setup

```bash
pip install openai scikit-learn
export OPENAI_API_KEY=your_key_here
```

## Run the classifier

```bash
python classifier.py --input sample_data.csv --output results.csv
```

This calls the OpenAI API once per row (default model: `gpt-4o-mini`, edit
`MODEL` in `classifier.py` if you have access to a different one), using a
system prompt that embeds three gold-standard few-shot examples and the
disambiguation rules from the project codebook. `response_format` is set to
JSON mode so the output is always parseable. Output is a structured CSV with
label, confidence, and a low_confidence flag.

## Validate against human labels

```bash
python validate.py --predictions results.csv --gold gold_standard.csv
```

This joins predictions to `gold_standard.csv` on the text field and reports
Cohen's kappa plus a per-class precision/recall breakdown. Target: kappa >= 0.70.

## Robustness check (optional, run from a Python shell)

```python
from openai import OpenAI
import os, csv
from validate import robustness_check

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
rows = list(csv.DictReader(open("sample_data.csv")))
texts_and_languages = [(r["text"], r["language"]) for r in rows]
robustness_check(client, texts_and_languages)
```

This reruns each text through 3 reworded system prompts and reports how many
labels flip — a lightweight stand-in for the robustness testing referenced
in the pipeline.

## Honest scope note

This demo uses a tiny illustrative dataset (6 rows) so it's cheap and fast to
run before an interview. The real PhD project ran this same logic over 739
responses from 183 participants. If asked in interview, say so directly —
the point of this demo is to prove the pipeline runs end-to-end, not to
reproduce the full study.

## Turning this into the front-end/back-end MVP

To extend this into the front-end + API demo discussed separately: wrap
`classify_one()` in a FastAPI POST endpoint, then point a v0-generated
front-end at it. This file is the "back-end services & APIs" half of that
plan.
