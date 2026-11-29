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

## Detailed Test Metrics

### By Decision Primitive

| Primitive (`n`) | Model | Acc | Macro-F1 | Brier ↓ | ECE-10 ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| `noul` (`7,982`) | `Qev-4B` zero-shot | 0.8558 | 0.8556 | 0.2148 | 0.0142 |
| | `jev-sentiment-tfidf` | 0.4970 | 0.3320 | 0.5000 | **0.0062** |
| | `jev-sentiment-xlm-r` | 0.8444 | 0.8443 | 0.2039 | 0.0271 |
| | `jev-sentiment-0.8b` | 0.8836 | 0.8836 | 0.1666 | 0.0128 |
| | `jev-sentiment-4b` | **0.8945** | **0.8945** | **0.1527** | 0.0265 |
| `choice` (`12,728`) | `Qev-4B` zero-shot | 0.6283 | 0.5857 | 0.4943 | 0.0551 |
| | `jev-sentiment-tfidf` | 0.6559 | 0.5979 | 0.4683 | 0.0706 |
| | `jev-sentiment-xlm-r` | 0.7525 | 0.7076 | 0.3417 | 0.0196 |
| | `jev-sentiment-0.8b` | 0.7661 | 0.7690 | 0.3235 | **0.0112** |
| | `jev-sentiment-4b` | **0.7733** | **0.7728** | **0.3146** | 0.0301 |
| `score` (`3,999`) | `Qev-4B` zero-shot | 0.5119 | 0.5239 | 0.6049 | 0.0292 |
| | `jev-sentiment-tfidf` | 0.4776 | 0.4652 | 0.6396 | 0.0438 |
| | `jev-sentiment-xlm-r` | 0.5659 | 0.5655 | 0.5420 | **0.0183** |
| | `jev-sentiment-0.8b` | 0.5831 | 0.5809 | 0.5303 | 0.0300 |
| | `jev-sentiment-4b` | **0.5936** | **0.6051** | **0.5108** | 0.0203 |

### By Source (`Acc / Brier`)

| Source | `Qev-4B` zero-shot | `jev-sentiment-tfidf` | `jev-sentiment-xlm-r` | `jev-sentiment-0.8b` | `jev-sentiment-4b` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `asap` | 0.6310 / 0.4811 | 0.6635 / 0.4599 | **0.6990 / 0.4012** | 0.6850 / 0.4167 | 0.6845 / 0.4193 |
| `chinese_logic` | 0.9062 / 0.1430 | 0.5115 / 0.4998 | 0.9594 / 0.0620 | 0.9656 / 0.0519 | **0.9823 / 0.0336** |
| `chnsenticorp` | 0.8916 / 0.1687 | 0.5043 / 0.5000 | 0.9283 / 0.1164 | 0.9300 / 0.1183 | **0.9334 / 0.1081** |
| `douban_243k` | 0.4875 / 0.6250 | 0.4795 / 0.6288 | 0.6270 / 0.4715 | 0.6340 / 0.4735 | **0.6485 / 0.4356** |
| `douban_dmsc` | 0.5225 / 0.5984 | 0.4950 / 0.6195 | 0.5740 / 0.5261 | 0.5830 / 0.5174 | **0.6240 / 0.4765** |
| `go_emotions` | 0.5890 / 0.5749 | 0.5480 / 0.6430 | 0.6320 / 0.4995 | **0.6840 / 0.4420** | 0.6735 / 0.4598 |
| `imdb` | 0.9555 / 0.0761 | 0.4880 / 0.5002 | 0.9305 / 0.1037 | 0.9635 / 0.0564 | **0.9710 / 0.0442** |
| `nlpcc2014` | 0.5062 / 0.6096 | 0.6933 / 0.4322 | 0.7840 / 0.3074 | 0.8212 / 0.2584 | **0.8349 / 0.2414** |
| `rotten_tomatoes` | 0.9015 / 0.1633 | 0.4916 / 0.5001 | 0.8874 / 0.1663 | 0.8987 / 0.1545 | **0.9212 / 0.1151** |
| `smp2020_usual` | 0.6805 / 0.4395 | 0.7690 / 0.3491 | 0.8355 / 0.2413 | 0.8375 / 0.2261 | **0.8530 / 0.2080** |
| `smp2020_virus` | 0.4660 / 0.6731 | 0.7485 / 0.3507 | 0.8010 / 0.2851 | 0.8135 / 0.2610 | **0.8255 / 0.2468** |
| `tweeteval_irony` | 0.8023 / 0.2906 | 0.4962 / 0.5001 | 0.5128 / 0.5062 | 0.7653 / 0.3116 | **0.8048 / 0.2980** |
| `tweeteval_sentiment` | 0.7085 / 0.3967 | 0.5555 / 0.5719 | 0.7230 / 0.3795 | **0.7335 / 0.3690** | 0.7060 / 0.3937 |
| `weibo` | 0.7075 / 0.4126 | 0.4980 / 0.5000 | 0.7610 / 0.3252 | **0.7755** / 0.3097 | 0.7740 / **0.3074** |
| `yelp` | 0.7530 / 0.3448 | 0.6180 / 0.4790 | 0.7440 / 0.3421 | 0.7725 / 0.3197 | **0.7895 / 0.2960** |

## Quickstart

Install the adapted `qev` package and evaluation dependencies:

```bash
pip install -e ./Qev
```

Evaluate a checkpoint on prepared JSONL data:

```bash
python scripts/eval_qev.py \
  --checkpoint Lensarism/jev-sentiment-0.8b \
  --base Qwen/Qwen3.5-0.8B-Base \
  --data path/to/prepared-data \
  --split test
```

For `Lensarism/jev-sentiment-4b`, download the repository first and pass the `sft` (or `rlcr`) subdirectory as `--checkpoint` with `--base Qwen/Qwen3.5-4B-Base`.
