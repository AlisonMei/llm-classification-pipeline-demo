"""
multilingual_value_classifier / validate.py

The 'output validation' layer of the pipeline. Two checks:

1. Reliability: how well does the model agree with a human-annotated
   gold-standard subset? (Cohen's kappa)
2. Robustness: does the model's answer change if we reword the prompt
   slightly, holding the input text constant?

Usage:
    python validate.py --predictions results.csv --gold gold_standard.csv
"""

import argparse
import csv
from sklearn.metrics import cohen_kappa_score, classification_report


def load_labels(path: str, id_field: str, label_field: str) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {row[id_field]: row[label_field] for row in rows}


def compute_agreement(predictions_csv: str, gold_csv: str):
    """Compare model output to a human-coded gold-standard subset.
    Both files must share a 'text' column to join on."""
    preds = load_labels(predictions_csv, id_field="text", label_field="label")
    gold = load_labels(gold_csv, id_field="text", label_field="gold_label")

    shared_texts = [t for t in gold if t in preds and preds[t]]
    if not shared_texts:
        print("No overlapping, successfully-labeled texts found between the two files.")
        return

    y_true = [gold[t] for t in shared_texts]
    y_pred = [preds[t] for t in shared_texts]

    kappa = cohen_kappa_score(y_true, y_pred)
    print(f"Gold-standard subset size: {len(shared_texts)}")
    print(f"Cohen's kappa (human vs. model): {kappa:.3f}")
    print(f"Target threshold: >= 0.70\n")
    print(classification_report(y_true, y_pred, zero_division=0))

    if kappa < 0.70:
        print("⚠ Below target threshold — inspect disagreements before trusting "
              "the classifier on unlabeled data.")


def robustness_check(client, texts_and_languages, n_variants: int = 3):
    """Re-run the same texts through the classifier with reworded prompt
    variants and report how often the label flips. This is a lightweight
    version of the robustness testing referenced in the project.
    `client` is an OpenAI client instance (see classifier.py)."""
    from classifier import classify_one, SYSTEM_PROMPT

    variants = [
        SYSTEM_PROMPT,
        SYSTEM_PROMPT.replace("assisting with a research project", "helping analyze survey data"),
        SYSTEM_PROMPT.replace("Respond ONLY with a JSON object", "Answer using only a JSON object"),
    ][:n_variants]

    flip_count = 0
    total = 0
    for text, lang in texts_and_languages:
        labels = []
        for variant_prompt in variants:
            import classifier as clf_module
            clf_module.SYSTEM_PROMPT = variant_prompt  # swap prompt for this call
            result = classify_one(client, text, lang)
            labels.append(result.label)
        total += 1
        if len(set(labels)) > 1:
            flip_count += 1
            print(f"⚠ Inconsistent across prompt variants: \"{text[:50]}...\" -> {labels}")

    print(f"\n{flip_count}/{total} texts had unstable labels across "
          f"{n_variants} prompt phrasings ({flip_count/total:.0%}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="results.csv")
    parser.add_argument("--gold", default="gold_standard.csv")
    args = parser.parse_args()
    compute_agreement(args.predictions, args.gold)
