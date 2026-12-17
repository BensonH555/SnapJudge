"""
Score passages with the LaTeX or text-based detector.

Each passage is split into 512-token windows (stride 256, the last window aligned to the end of the passage). Every
window is classified with the thresholds in the checkpoint's thresholds.json, and the passage takes the most AI-involved
class among its windows. Adds the columns `prediction` (human, polished or generated) and `window_scores`
([non-human score, generated-minus-polished score] of every window).

Usage:
  python scripts/inference.py \
    --config configs/latex.yaml \
    --checkpoint SnapJudge/three-class/latex \
    --dataset Benson555/SnapJudge \
    --split test \
    --output predictions.jsonl
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import yaml
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from preprocess import clean_text

# Order of the classifier outputs; HEAD_INDEX maps the dataset label (0 human, 1 polished, 2 generated) to it.
CLASSES = ["human", "generated", "polished"]
HEAD_INDEX = {0: 0, 1: 2, 2: 1}


class NormedLinear(torch.nn.Module):
    """LayerNorm + bias-free linear layer on the last token's hidden state."""

    def __init__(self, hidden_size, num_labels, device=None, dtype=None):
        super().__init__()
        self.norm = torch.nn.LayerNorm(hidden_size, device=device, dtype=dtype)
        self.linear = torch.nn.Linear(hidden_size, num_labels, bias=False, device=device, dtype=dtype)

    def forward(self, x):
        return self.linear(self.norm(x.to(self.norm.weight.dtype)))


def load_base_model(cfg, device_map=None):
    """Language model of Qwen3.5-27B with a new three-class head."""
    name = cfg["model"]["name"]
    revision = None if os.path.isdir(name) else cfg["model"]["revision"]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    config = AutoConfig.from_pretrained(name, revision=revision).text_config
    config.architectures = ["Qwen3_5TextForSequenceClassification"]
    config.num_labels = len(CLASSES)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        name,
        config=config,
        revision=revision,
        dtype=torch.bfloat16,
        device_map=device_map,
        output_loading_info=True,
    )
    missing = [k for k in info["missing_keys"] if not k.startswith("score.")]
    if missing or info["mismatched_keys"]:
        raise RuntimeError(f"Backbone weights not loaded correctly: {missing[:5]}")
    model.config.pad_token_id = tokenizer.pad_token_id
    device = model.model.norm.weight.device
    model.score = NormedLinear(model.config.hidden_size, len(CLASSES), device=device, dtype=torch.bfloat16)
    return model, tokenizer


def load_model(cfg, checkpoint):
    model, tokenizer = load_base_model(cfg, device_map={"": "cuda"})
    model = PeftModel.from_pretrained(model, checkpoint).eval()
    model.base_model.model.score.float()
    return model, tokenizer


def make_windows(tokenizer, text, window, stride):
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= window:
        return [text]
    starts = list(range(0, len(ids) - window + 1, stride))
    if starts[-1] != len(ids) - window:
        starts.append(len(ids) - window)
    return [tokenizer.decode(ids[s:s + window]) for s in starts]


def window_scores(logits):
    """Logits (human, generated, polished) -> [logsumexp(generated, polished) - human, generated - polished]."""
    z = logits.double()
    return torch.stack([torch.logaddexp(z[:, 1], z[:, 2]) - z[:, 0], z[:, 1] - z[:, 2]], 1).tolist()


def load_thresholds(path, fpr, polished_fpr):
    thresholds = json.load(open(path))["thresholds"]
    return {
        "threshold_not_human": thresholds["threshold_not_human"][fpr],
        "threshold_generated": thresholds["threshold_generated"][polished_fpr],
    }


def classify(scores, thresholds):
    """Window scores of a passage -> human, polished or generated (None if the passage is empty)."""
    if not scores:
        return None
    flagged = [g >= thresholds["threshold_generated"] for n, g in scores if n >= thresholds["threshold_not_human"]]
    if not flagged:
        return "human"
    return "generated" if any(flagged) else "polished"


def selection_score(scores, labels, fpr=0.001):
    """Mean accuracy on AI-generated and AI-polished passages (labels = classifier outputs) when the non-human threshold
    flags a fraction fpr of the human passages; flagged windows are generated if z_generated >= z_polished."""
    labels = np.asarray(labels)
    top = np.array([max(n for n, _ in s) for s in scores])
    human = np.sort(top[labels == 0])[::-1]
    thresholds = {"threshold_not_human": np.nextafter(human[int(fpr * len(human))], np.inf), "threshold_generated": 0.0}
    pred = np.array([classify(s, thresholds) for s in scores])
    return float(np.mean([np.mean(pred[labels == i] == CLASSES[i]) for i in (1, 2)]))


@torch.no_grad()
def score_texts(model, tokenizer, texts, cfg):
    """Window scores per passage (None if the passage is empty)."""
    window, stride = cfg["data"]["window"], cfg["data"]["stride"]
    batch_size = cfg["inference"]["batch_size"]

    windows, owner = [], []
    for i, text in enumerate(texts):
        text = clean_text(text)
        if text:
            w = make_windows(tokenizer, text, window, stride)
            windows += w
            owner += [i] * len(w)

    device = next(model.parameters()).device
    scores = []
    for i in range(0, len(windows), batch_size):
        enc = tokenizer(
            windows[i:i + batch_size], truncation=True, max_length=window, padding=True, return_tensors="pt"
        ).to(device)
        scores += window_scores(model(**enc).logits)

    out = [[] for _ in texts]
    for i, s in zip(owner, scores):
        out[i].append(s)
    return [s or None for s in out]


def load_split(path, name, split):
    """Hugging Face dataset (remote or local copy) or a .csv / .jsonl / .parquet file."""
    if os.path.isfile(path):
        ext = os.path.splitext(path)[1].lstrip(".")
        return load_dataset("json" if ext == "jsonl" else ext, data_files=path, split="train")
    return load_dataset(path, name, split=split)


def save(ds, predictions, scores, path):
    ds = ds.remove_columns([c for c in ds.column_names if c == "image"])
    rows = [dict(row, prediction=p, window_scores=s) for row, p, s in zip(ds, predictions, scores)]
    if path.endswith(".csv"):
        pd.DataFrame(rows).assign(window_scores=[json.dumps(s) for s in scores]).to_csv(path, index=False)
    else:
        with open(path, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Score passages with the LaTeX or text-based detector")
    parser.add_argument("--config", required=True, help="configs/latex.yaml or configs/text.yaml")
    parser.add_argument("--checkpoint", required=True, help="Trained adapter and thresholds.json (local directory)")
    parser.add_argument("--dataset", default=None, help="Hugging Face dataset, local copy, or .csv/.jsonl/.parquet file")
    parser.add_argument("--split", default="test")
    parser.add_argument("--text_col", default="text")
    parser.add_argument("--fpr", default="0.005%", choices=["0.1%", "0.05%", "0.01%", "0.005%", "0.001%"])
    parser.add_argument("--polished_fpr", default="0.1%", choices=["1%", "0.1%"])
    parser.add_argument("--output", required=True, help="Output file (.jsonl or .csv)")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    thresholds = load_thresholds(os.path.join(args.checkpoint, "thresholds.json"), args.fpr, args.polished_fpr)
    ds = load_split(args.dataset or cfg["data"]["path"], cfg["data"].get("config"), args.split)
    model, tokenizer = load_model(cfg, args.checkpoint)
    scores = score_texts(model, tokenizer, list(ds[args.text_col]), cfg)
    save(ds, [classify(s, thresholds) for s in scores], scores, args.output)
    print(f"Scored {len(ds)} passages. Saved to {args.output}")


if __name__ == "__main__":
    main()
