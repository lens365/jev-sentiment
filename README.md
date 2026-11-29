# jev-sentiment

Sentiment experiments using Qev decision primitives (`Noul`, `Choice`, `Score`). This repository contains the training implementation, selected experiment configurations, data preparation scripts, and the fixed evaluation protocol. The Qev package is adapted from [QiqianFu/Qev](https://github.com/QiqianFu/Qev); its Apache-2.0 license and notices are preserved under `Qev/`.

| Model | Test accuracy, source macro | Brier, source macro | ECE-10, source macro |
| --- | ---: | ---: | ---: |
| [jev-sentiment-4b](https://huggingface.co/Lensarism/jev-sentiment-4b) | 0.8017 | 0.2722 | 0.0383 |
| [jev-sentiment-0.8b](https://huggingface.co/Lensarism/jev-sentiment-0.8b) | 0.7909 | 0.2857 | 0.0235 |
| [jev-sentiment-xlm-r](https://huggingface.co/Lensarism/jev-sentiment-xlm-r) | 0.7599 | 0.3156 | 0.0354 |
| [jev-sentiment-tfidf](https://huggingface.co/Lensarism/jev-sentiment-tfidf) | 0.5707 | 0.5023 | 0.0457 |

The prepared dataset contains 269,271 train, 6,750 dev, and 24,709 test questions from 15 sources; see [`metadata/dataset-manifest.json`](metadata/dataset-manifest.json) for counts and checksums. The source texts are third-party datasets and are not redistributed here. The exact final dataset rendering script was not present in the source checkout; the included preparation scripts cover the available upstream stages, but the final data assembly is not reproducible from this repository alone.

Qev checkpoints require the corresponding [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) or [Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base). XLM-R requires [xlm-roberta-large](https://huggingface.co/FacebookAI/xlm-roberta-large). Model repositories contain inference weights only.

## Quickstart

Install the adapted `qev` package and evaluation dependencies:

```bash
pip install -e ./Qev
```

Evaluate a checkpoint on prepared JSONL data:

```bash
python scripts/eval_qev.py \
  --checkpoint Lensarism/jev-sentiment-4b \
  --base Qwen/Qwen3.5-4B-Base \
  --data path/to/prepared-data \
  --split test
```
