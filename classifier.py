"""
multilingual_value_classifier / classifier.py

Few-shot classification of open-text survey responses into the IPBES
value typology (instrumental / relational / intrinsic) using the
OpenAI API. This is the "model integration" layer of the pipeline:
design input -> call the model -> return structured output.

The LLM provider is swappable by design -- the prompt design, few-shot
examples, disambiguation rules, and validation logic are all provider-
agnostic. Only this file's API-call section is OpenAI-specific.

Usage:
    export OPENAI_API_KEY=your_key_here
    python classifier.py --input sample_data.csv --output results.csv
"""

import os
import json
import argparse
import csv
import time
from dataclasses import dataclass, asdict
from typing import Optional

from openai import OpenAI

MODEL = "gpt-4o-mini"  # swap for whichever OpenAI model you have access to

# ---------------------------------------------------------------------------
# 1. Few-shot examples (gold-standard, one per category, kept short on
#    purpose -- in the real project these come from the annotated codebook)
# ---------------------------------------------------------------------------
FEW_SHOT_EXAMPLES = [
    {
        "text": "Ik kom hier graag wandelen met mijn hond, het is rustig en groen.",
        "language": "nl",
        "label": "relational",
        "reason": "Emphasizes personal routine and sense of place, not a resource or an abstract value.",
    },
    {
        "text": "This forest provides wood and clean water for the whole region.",
        "language": "en",
        "label": "instrumental",
        "reason": "Describes the area as a resource providing material benefits.",
    },
    {
        "text": "Die Natur hier sollte einfach so bleiben, unabhängig davon, ob Menschen sie nutzen.",
        "language": "de",
        "label": "intrinsic",
        "reason": "Value is attributed to nature existing on its own terms, independent of human use.",
    },
]

# ---------------------------------------------------------------------------
# 2. Disambiguation rules (from the project codebook) -- these get embedded
#    directly in the prompt so the model applies the same tie-breakers a
#    human coder would use.
# ---------------------------------------------------------------------------
DISAMBIGUATION_RULES = """
Disambiguation rules:
- If a response mentions both a personal/emotional connection AND a material
  benefit, classify as "relational" if the personal connection is the main
  subject of the sentence, otherwise "instrumental".
- If a response expresses that nature has worth independent of any human
  benefit (including emotional benefit), classify as "intrinsic" even if
  it is brief.
- If a response is purely descriptive with no evaluative content, classify
  as "instrumental" by default and flag low_confidence=true.
"""

SYSTEM_PROMPT = f"""You are assisting with a research project that classifies
open-text survey responses about valued natural areas into the IPBES value
typology. There are exactly three categories:

- instrumental: nature valued as a resource or for material/practical benefit
- relational: nature valued through personal, cultural, or relational connection
- intrinsic: nature valued for its own sake, independent of human benefit

{DISAMBIGUATION_RULES}

Respond ONLY with a JSON object in this exact format, no other text:
{{"label": "instrumental" | "relational" | "intrinsic", "confidence": 0.0-1.0, "low_confidence": true|false}}
"""


def build_few_shot_block() -> str:
    """Turn the gold-standard examples into a prompt block."""
    lines = []
    for ex in FEW_SHOT_EXAMPLES:
        lines.append(
            f'Text ({ex["language"]}): "{ex["text"]}"\n'
            f'-> {{"label": "{ex["label"]}", "confidence": 0.95, "low_confidence": false}}\n'
            f'(Reason, for your reference only, do not repeat in output: {ex["reason"]})'
        )
    return "\n\n".join(lines)


@dataclass
class ClassificationResult:
    text: str
    language: str
    label: Optional[str]
    confidence: Optional[float]
    low_confidence: Optional[bool]
    raw_response: str
    error: Optional[str] = None


def classify_one(client: OpenAI, text: str, language: str) -> ClassificationResult:
    """Call the OpenAI API once for a single response. This is the
    'call the model' step of the pipeline."""
    user_prompt = (
        f"{build_few_shot_block()}\n\n"
        f'Now classify this new response.\n'
        f'Text ({language}): "{text}"\n->'
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            max_tokens=200,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        raw = response.choices[0].message.content.strip()
        parsed = json.loads(raw)
        return ClassificationResult(
            text=text,
            language=language,
            label=parsed.get("label"),
            confidence=parsed.get("confidence"),
            low_confidence=parsed.get("low_confidence"),
            raw_response=raw,
        )
    except json.JSONDecodeError as e:
        return ClassificationResult(
            text=text, language=language, label=None, confidence=None,
            low_confidence=None, raw_response=raw, error=f"JSON parse error: {e}",
        )
    except Exception as e:
        return ClassificationResult(
            text=text, language=language, label=None, confidence=None,
            low_confidence=None, raw_response="", error=str(e),
        )


def classify_batch(input_csv: str, output_csv: str, sleep_seconds: float = 0.5):
    """Process the pipeline's 'output' step: run every row through the
    classifier and write structured results to disk."""
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    with open(input_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    results = []
    for i, row in enumerate(rows, 1):
        result = classify_one(client, row["text"], row["language"])
        results.append(result)
        print(f"[{i}/{len(rows)}] {row['language']} -> {result.label} "
              f"(conf={result.confidence}, low_confidence={result.low_confidence})")
        time.sleep(sleep_seconds)  # be polite to the API

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))

    print(f"\nWrote {len(results)} results to {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="sample_data.csv")
    parser.add_argument("--output", default="results.csv")
    args = parser.parse_args()
    classify_batch(args.input, args.output)
