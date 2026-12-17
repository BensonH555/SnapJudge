"""
Score images with the image detector SnapJudge.

Every image is classified with the thresholds in the checkpoint's thresholds.json. Adds the columns `prediction`
(human, polished or generated) and `window_scores` ([[non-human score, generated-minus-polished score]]).

Usage:
  python scripts/inference_image.py \
    --config configs/image.yaml \
    --checkpoint SnapJudge/three-class/image \
    --dataset images.parquet \
    --output predictions.jsonl
"""

import argparse
import io
import json
import os

import torch
import yaml
from datasets import Image as ImageFeature
from peft import PeftModel
from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoModelForImageTextToText, AutoProcessor

from inference import CLASSES, HEAD_INDEX, classify, load_split, load_thresholds, save, window_scores

Image.MAX_IMAGE_PIXELS = None


class Head(torch.nn.Module):
    """LayerNorm + bias-free linear layer on the last token's hidden state."""

    def __init__(self, hidden_size):
        super().__init__()
        self.ln = torch.nn.LayerNorm(hidden_size)
        self.fc = torch.nn.Linear(hidden_size, len(CLASSES), bias=False)

    def forward(self, h):
        return self.fc(self.ln(h))


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds.cast_column("image", ImageFeature(decode=False))

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        row = self.ds[i]
        image = row["image"]
        image = Image.open(io.BytesIO(image["bytes"]) if image["bytes"] else image["path"]).convert("RGB")
        return image, HEAD_INDEX.get(row.get("label"), -1)


def build_processor(cfg):
    name = cfg["model"]["name"]
    revision = None if os.path.isdir(name) else cfg["model"]["revision"]
    processor = AutoProcessor.from_pretrained(
        name, revision=revision, min_pixels=cfg["data"]["min_pixels"], max_pixels=cfg["data"]["max_pixels"]
    )
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": cfg["data"]["prompt"]}]}]
    chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor, chat


def collate_fn(processor, chat):
    def collate(batch):
        enc = processor(text=[chat] * len(batch), images=[b[0] for b in batch], padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([b[1] for b in batch])
        return enc

    return collate


def load_backbone(cfg):
    name = cfg["model"]["name"]
    revision = None if os.path.isdir(name) else cfg["model"]["revision"]
    model = AutoModelForImageTextToText.from_pretrained(
        name, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    return model


def forward(model, head, enc):
    inputs = {k: v for k, v in enc.items() if k != "labels"}
    out = model(**inputs, output_hidden_states=True, logits_to_keep=1)
    h = out.hidden_states[-1]
    last = enc["attention_mask"].sum(1) - 1
    h = h[torch.arange(h.size(0), device=h.device), last]
    return head(h.float())


def load_model(cfg, checkpoint, device="cuda"):
    """checkpoint: directory with the LoRA adapter and head.pt."""
    processor, chat = build_processor(cfg)
    model = load_backbone(cfg).to(device)
    model = PeftModel.from_pretrained(model, checkpoint).eval()
    state = torch.load(os.path.join(checkpoint, "head.pt"), map_location="cpu")
    head = Head(state["fc.weight"].shape[1])
    head.load_state_dict(state)
    return model, head.to(device).eval(), processor, chat


@torch.no_grad()
def score_images(model, head, processor, chat, data, batch_size, device="cuda"):
    loader = DataLoader(
        data, batch_size=batch_size, num_workers=6, collate_fn=collate_fn(processor, chat), pin_memory=True
    )
    scores = []
    for enc in loader:
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        scores += [[s] for s in window_scores(forward(model, head, enc))]
    return scores


def main():
    parser = argparse.ArgumentParser(description="Score images with SnapJudge")
    parser.add_argument("--config", required=True, help="configs/image.yaml")
    parser.add_argument("--checkpoint", required=True, help="Trained adapter, head.pt and thresholds.json (local directory)")
    parser.add_argument("--dataset", default=None, help="Hugging Face dataset, local copy, or .parquet file with an image column")
    parser.add_argument("--split", default="test")
    parser.add_argument("--fpr", default="0.005%", choices=["0.1%", "0.05%", "0.01%", "0.005%", "0.001%"])
    parser.add_argument("--polished_fpr", default="0.1%", choices=["1%", "0.1%"])
    parser.add_argument("--output", required=True, help="Output file (.jsonl or .csv)")
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config))
    thresholds = load_thresholds(os.path.join(args.checkpoint, "thresholds.json"), args.fpr, args.polished_fpr)
    ds = load_split(args.dataset or cfg["data"]["path"], cfg["data"].get("config"), args.split)
    model, head, processor, chat = load_model(cfg, args.checkpoint)
    scores = score_images(model, head, processor, chat, ImageDataset(ds), cfg["inference"]["batch_size"])
    save(ds, [classify(s, thresholds) for s in scores], scores, args.output)
    print(f"Scored {len(ds)} images. Saved to {args.output}")


if __name__ == "__main__":
    main()
