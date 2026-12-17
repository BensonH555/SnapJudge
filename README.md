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

Each row of the output gives the `verdict`, the number of `windows`, the `generated_fraction` and the `polished_fraction` of a paper, and the same values for each of its sections. `window_scores` lists, for every window, `logsumexp(z_generated, z_polished) - z_human` and `z_generated - z_polished` (see [Thresholds](#thresholds)).

## Thresholds

Let `z_human`, `z_generated` and `z_polished` be the logits of a window. The window is not human-written if `logsumexp(z_generated, z_polished) - z_human >= t_not_human`; it is then AI-generated if `z_generated - z_polished >= t_generated` and AI-polished otherwise. A passage is AI-generated if any of its windows is, otherwise AI-polished if any of its windows is, and otherwise human-written.

`t_not_human` keeps the share of human-written text that reaches it within the rate `--fpr` (default `0.005%`), and `t_generated` keeps the share of AI-polished text that reaches it within the rate `--polished_fpr` (default `0.1%`). The thresholds are in `thresholds.json` of each model folder.

| `t_not_human` | 0.1% | 0.05% | 0.01% | 0.005% | 0.001% |
|---|---|---|---|---|---|
| LaTeX | 9.533882428406034 | 9.921787045864843 | 10.763141456828011 | 11.17007509687441 | 11.911339479453456 |
| Text-based | 9.218882373530938 | 9.699637898305959 | 10.767836682773352 | 11.217452329585441 | 11.88922201014112 |
| SnapJudge | 8.314440507490087 | 8.95274372621853 | 10.027953579639997 | 10.58141622472989 | 11.63892209263198 |

| `t_generated` | 1% | 0.1% |
|---|---|---|
| LaTeX | 0.01749424636 | 8.454929233 |
| Text-based | 3.4090934200000005 | 9.962565183 |
| SnapJudge | 2.3288533687591553 | 8.240695476531982 |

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
