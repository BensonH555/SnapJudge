# Multimodal AI Detection for Math-Heavy Scientific Text

This is the accompanying repository for the paper [Multimodal AI Detection for Math-Heavy Scientific Text](https://arxiv.org/abs/2610.21062), which detects AI-generated mathematical writing from three representations of a passage: its LaTeX source (LaTeX detector), the extracted text of the compiled PDF (text-based detector) and a rendered image (SnapJudge).

The detectors here classify a passage as human-written, AI-polished or AI-generated. The code and data of the paper are at the tag `paper-v1` of this repository and of the dataset, and its models are in `latex/`, `text/` and `image/` of the model repository.

## Links

- **Paper:** [arXiv:2610.21062](https://arxiv.org/abs/2610.21062)
- **Models:** [Benson555/SnapJudge on HuggingFace](https://huggingface.co/Benson555/SnapJudge)
- **Dataset:** [Benson555/SnapJudge on HuggingFace](https://huggingface.co/datasets/Benson555/SnapJudge)
- **Demo:** [nlplab.cs.duke.edu/snapjudge](https://nlplab.cs.duke.edu/snapjudge)

## Setup

```bash
pip install -r requirements.txt
```

## Training

Configs for the three detectors are in `configs/`. All three fine-tune [Qwen/Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) with LoRA. The effective batch size is 16 for the LaTeX and text-based detectors and 64 for SnapJudge.

### LaTeX detector

```bash
torchrun --nproc_per_node 4 scripts/train.py --config configs/latex.yaml
```

### Text-based detector

```bash
torchrun --nproc_per_node 4 scripts/train.py --config configs/text.yaml
```

### SnapJudge

SnapJudge is trained on a local image dataset in `data/image` with the splits `train` and `validation` and the columns `image`, `label` and `model`.

```bash
torchrun --nproc_per_node 4 scripts/train_image.py --config configs/image.yaml
```

## Inference

Run inference on any HuggingFace dataset (remote or local) or on a `.csv`, `.jsonl` or `.parquet` file. The scripts add the columns `prediction` (`human`, `polished` or `generated`) and `window_scores`. The LaTeX and text-based detectors split a passage into 512-token windows with stride 256; SnapJudge scores one image as a single window.

```bash
hf download Benson555/SnapJudge --include "three-class/*" --local-dir SnapJudge

python scripts/inference.py \
  --config configs/latex.yaml \
  --checkpoint SnapJudge/three-class/latex \
  --dataset Benson555/SnapJudge \
  --split test \
  --output latex_predictions.jsonl

python scripts/inference.py \
  --config configs/text.yaml \
  --checkpoint SnapJudge/three-class/text \
  --dataset Benson555/SnapJudge \
  --split test \
  --output text_predictions.jsonl

python scripts/inference_image.py \
  --config configs/image.yaml \
  --checkpoint SnapJudge/three-class/image \
  --dataset images.parquet \
  --output image_predictions.jsonl
```

### Whole papers

`scripts/inference_arxiv.py` runs the LaTeX detector on whole papers, given as arXiv IDs, local sources (a `.tex`, `.gz` or `.tar.gz` file or a folder) or a `.txt` file that lists one of them per line. It merges the `.tex` files of a paper and scores the running text and mathematics section by section. `--appendix` also scores the appendix.

```bash
python scripts/inference_arxiv.py \
  --config configs/latex.yaml \
  --checkpoint SnapJudge/three-class/latex \
  --papers 2101.01234 math/0601001 \
  --output papers.jsonl
```

Each row of the output gives the `verdict`, the number of `windows`, the `generated_fraction` and the `polished_fraction` of a paper, and the same values for each of its sections.

## Thresholds

Let `z_human`, `z_generated` and `z_polished` be the logits of a window. The window is not human-written if `logsumexp(z_generated, z_polished) - z_human >= t_not_human`; it is then AI-generated if `z_generated - z_polished >= t_generated` and AI-polished otherwise. A passage is AI-generated if any of its windows is, otherwise AI-polished if any of its windows is, and otherwise human-written. The thresholds are in `thresholds.json` of each model folder.

| Detector | `t_not_human` | `t_generated` |
|---|---|---|
| LaTeX | 11.20847791260897 | 9.836561024000002 |
| Text-based | 11.956236158275674 | 10.595131635665895 |
| SnapJudge | 10.58141622472989 | -5.27596765756607 |

## Evaluation

For proofs and prose separately, the script reports the false-positive rate on human-written passages and, for every model, the share of its AI-polished and AI-generated passages flagged as not human-written and the share given the correct class, with the Frontier and Open averages.

```bash
python scripts/eval/evaluate.py --predictions latex_predictions.jsonl
```

## Citation

If you use the code, dataset, or models in this repository, please cite our paper:

```bibtex
@misc{huang2026multimodal,
      title={Multimodal AI Detection for Math-Heavy Scientific Text},
      author={Yixuan Huang and Danish Pruthi and Bhuwan Dhingra},
      year={2026},
      eprint={2610.21062},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2610.21062},
}
```

## License

[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
