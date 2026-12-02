# Build the sentiment dataset

The builder takes local copies of the source datasets and writes a new `qev.data.v1` dataset for training and evaluation. Use Python 3.10+.

```bash
python -m pip install 'pyarrow>=16'
python scripts/build_sentiment_dataset.py --out data/prepared/sentiment-rebuilt
```

The command reads `data/raw/` from the checkout by default. Use `--root /path/to/project` to read `/path/to/project/data/raw/` instead. Choose a new `--out` directory for each run. The output contains `train.jsonl`, `dev.jsonl`, `test.jsonl`, `manifest.json`, and `split-report.json`. The manifest records counts and SHA-256 for the generated files. Pass this directory as `--data` to `qev-train` or `scripts/eval_qev.py`.

## Source files

Paths are relative to `data/raw/`. A brace expression lists required files or subdirectories. Archives for ASAP and SMP2020 are read after unpacking. Run `sha256sum -c ../../metadata/source-inputs.sha256` from the checkout's `data/raw/` to verify the source files used for the reference rebuild.

| Dataset | Local paths |
| --- | --- |
| [DMSC v7](https://www.kaggle.com/datasets/utmhikari/doubanmovieshortcomments) | `dmsc/DMSC.csv` from version 7 |
| [Douban 243k](https://huggingface.co/datasets/hui0402/douban_movie_comments/tree/main) | `douban_movie_comments/new_data.json` with `instruction` and `output` fields |
| [Weibo sentiment](https://huggingface.co/datasets/dirtycomputer/weibo_senti_100k) | `weibo/weibo_senti_100k.csv` |
| [ChnSentiCorp](https://huggingface.co/datasets/lansinuote/ChnSentiCorp/tree/main/data) | `chnsenticorp/{train,dev,test}.parquet`. Rename the Hub's split files and use `dev.parquet` for validation. |
| [Chinese Logic Sentiment](https://huggingface.co/datasets/YiMeng-SYSU/chinese-logic-sentiment-dataset) | `chinese_logic_sentiment/{train,val,test}.csv` |
| NLPCC 2014 Weibo emotion | `nlpcc2014/evtestdata1_weibo_emotion.zip` with `Training data for Emotion Classification.xml` |
| [SMP2020-EWECT](https://github.com/BrownSweater/BERT_SMP2020-EWECT/tree/main/data/clean) (`usual` and `virus`) | `smp2020_ewect/extracted/BERT_SMP2020-EWECT-main/data/clean/{usual,virus}_{train,eval_labeled,test_labeled}.txt` |
| [ASAP](https://github.com/Meituan-Dianping/asap) | `asap/extracted/asap-master/data/{train,dev,test}.csv` |
| [Yelp Review Full](https://huggingface.co/datasets/Yelp/yelp_review_full) | `yelp_review_full/{train,test}-00000-of-00001.parquet` |
| [IMDb](https://huggingface.co/datasets/stanfordnlp/imdb) | `imdb/{train,test}-00000-of-00001.parquet` |
| [Rotten Tomatoes](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes) | `rotten_tomatoes/{train,validation,test}.parquet` |
| [TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval) | `tweet_eval/{irony,sentiment}/{train,validation,test}-00000-of-00001.parquet` |
| [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions), `simplified` config | `go_emotions/{train,validation,test}-00000-of-00001.parquet` with the Hugging Face `ClassLabel` metadata |

The source datasets retain their original terms. The project distributes the generator and checksum manifests. Obtain the text files from the source datasets separately.

## Assembly rules

1. The source adapters clean rows and convert their labels to a shared schema. The two Douban sources use one film split policy. Chinese and English DMSC titles act as aliases when matching films to Douban 243k. A normalized title can belong to only one split.
2. Normalize Unicode, case, whitespace, and punctuation for text deduplication across sources. Drop duplicates with conflicting labels for the same question or incompatible film assignments. Keep one copy per normalized text. For duplicate non-film records, keep the test copy ahead of dev, and dev ahead of train.
3. Render one question per text. `Score` uses ratings from datasets with native star labels, including DMSC three-star reviews. Yelp can also supply yes/no questions about whether the annotated rating is at least four stars. ASAP attribute presence uses the source annotation for whether the aspect was mentioned. GoEmotions uses six Ekman classes plus neutral, and drops rows that map to multiple classes. Binary prompts can use either wording, with the target inverted for the reverse wording. Choice labels use shared IDs across sources, including `happiness` → `joy` and `like` → `positive` for NLPCC. [GoEmotions mapping](https://github.com/google-research/google-research/blob/master/goemotions/data/ekman_mapping.json)
4. Sample training rows equally across the six language-by-question-type cells, with equal counts for each of the five `Score` levels within each language. Select across sources within each cell. The default cap is 45,000 per cell, for up to 270,000 questions. If a cell or rating level has fewer eligible items, the script reduces the common quota. Dev and test have caps of 450 and 2,000 per source group respectively. The default seed is 17.

The writer checks that each question has a valid target, no normalized text is repeated, no normalized film appears in multiple splits, and the training quotas and rating counts match. The split report records the generated counts and final-stage filtering totals.

With the 35 files in the input checksum list and the default options, the reference run produced **270,000 train, 6,750 dev, and 24,719 test questions**. The [rebuilt manifest](metadata/rebuilt-dataset-manifest.json) records the reference split hashes.

## Relation to the published results

This is a documented rebuild. The original assembly script was not retained. The existing README scores and released checkpoints correspond to the historical split described by [the original manifest](metadata/dataset-manifest.json). Use the rebuilt splits for new training and evaluation runs. A rebuilt test row may have been used to train a released checkpoint, so testing those checkpoints on the new test set does not recover the historical evaluation.
