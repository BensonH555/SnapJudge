"""
Evaluate detector predictions on the test set.

Reads prediction files written by scripts/inference.py or scripts/inference_image.py. For proofs and prose separately,
prints the false-positive rate on human-written passages and, for every model, the share of its AI-polished and
AI-generated passages that are flagged as not human-written and the share given the correct class, with the Frontier
and Open averages (unweighted means over the models). With --thresholds the passages are classified again from their
window scores.

Usage:
  python scripts/eval/evaluate.py --predictions latex_predictions.jsonl
"""

import argparse
import json

import numpy as np
import pandas as pd

LABELS = {0: "human", 1: "polished", 2: "generated"}
FRONTIER = ["GPT-4.1", "GPT-5.1", "o4-mini", "Claude Sonnet 5", "Gemini 3.1 Pro",
            "Claude Opus 5.5", "GPT-6 astra", "GPT-6 sol", "GPT-6 luna"]
COLUMNS = ["polished: not human", "polished: correct", "generated: not human", "generated: correct"]


def load_predictions(path):
    """.jsonl or .csv prediction file."""
    if path.endswith(".csv"):
        df = pd.read_csv(path, keep_default_na=False)
        df["window_scores"] = [json.loads(s) for s in df["window_scores"]]
        return df
    with open(path) as f:
        return pd.DataFrame([json.loads(line) for line in f])


def load_thresholds(path, fpr, polished_fpr):
    thresholds = json.load(open(path))["thresholds"]
    return {
        "threshold_not_human": thresholds["threshold_not_human"][fpr],
        "threshold_generated": thresholds["threshold_generated"][polished_fpr],
    }


def classify(scores, thresholds):
    if not scores:
        return None
    flagged = [g >= thresholds["threshold_generated"] for n, g in scores if n >= thresholds["threshold_not_human"]]
    if not flagged:
        return "human"
    return "generated" if any(flagged) else "polished"


def evaluate(df):
    """False-positive rate and rates per model with Frontier / Open averages."""
    true = df["label"].astype(int).map(LABELS).values
    pred, models = df["prediction"].values, df["model"].values
    cells = {}
    for cls in ("polished", "generated"):
        for model in set(models[true == cls]):
            sel = (true == cls) & (models == model)
            cells.setdefault(model, {})[f"{cls}: not human"] = np.mean(pred[sel] != "human")
            cells[model][f"{cls}: correct"] = np.mean(pred[sel] == cls)
    frontier = [m for m in FRONTIER if m in cells]
    open_weight = sorted(set(cells) - set(FRONTIER))
    for name, group in (("Frontier avg.", frontier), ("Open avg.", open_weight)):
        cells[name] = {c: np.mean([cells[m][c] for m in group if c in cells[m]] or [np.nan]) for c in COLUMNS}
    rows = frontier + open_weight + ["Frontier avg.", "Open avg."]
    return np.mean(pred[true == "human"] != "human"), pd.DataFrame([cells[m] for m in rows], index=rows, columns=COLUMNS)


def main():
    parser = argparse.ArgumentParser(description="Evaluate detector predictions on the test set")
    parser.add_argument("--predictions", required=True, help="Prediction file (.jsonl or .csv)")
    parser.add_argument("--thresholds", help="thresholds.json to classify the passages with instead of the saved predictions")
    parser.add_argument("--fpr", default="0.005%", choices=["0.1%", "0.05%", "0.01%", "0.005%", "0.001%"])
    parser.add_argument("--polished_fpr", default="0.1%", choices=["1%", "0.1%"])
    args = parser.parse_args()

    df = load_predictions(args.predictions)
    if args.thresholds:
        thresholds = load_thresholds(args.thresholds, args.fpr, args.polished_fpr)
        df["prediction"] = [classify(s, thresholds) for s in df["window_scores"]]

    for register in ("proof", "prose"):
        sub = df[df["register"] == register]
        counts = sub["label"].astype(int).map(LABELS).value_counts()
        fpr, table = evaluate(sub)
        print(f"\n{register}: {counts.get('human', 0)} human-written, {counts.get('polished', 0)} AI-polished, "
              f"{counts.get('generated', 0)} AI-generated")
        print(f"False-positive rate: {fpr:.4f}")
        print(table.to_string(float_format=lambda x: f"{x:.4f}", na_rep="-"))


if __name__ == "__main__":
    main()
