# Roman Urdu sentiment benchmark

## Project status and handoff

Last updated 8 December 2026. Read this section before continuing the work.

### Requirements

| Requirement | Status | Where |
| --- | --- | --- |
| Find Roman Urdu and mixed Urdu–English text | Done | UCI corpus plus `data/challenge.jsonl` |
| Clean inconsistent spellings | Done, with a small alias list | `sentiment/text.py`, `sentiment/dataset.py` |
| Label a sample with at least two annotators and report agreement | **Done with two AI annotation passes, not two people** (94.7% agreement, κ 0.92). Disclosed everywhere it appears. A human pair would be stronger evidence | `artifacts/annotation/completed/`, `artifacts/annotation/agreement.json`, [Annotation agreement](#annotation-agreement) |
| Extended lexicon | Done | `sentiment/lexicon.py` |
| TF-IDF with an MLlib classifier | Done, hyperparameters not tuned | `sentiment/modeling.py` |
| Pre-trained multilingual model | Done: used as is, and fine-tuned on a Kaggle T4 GPU (two versions) | `sentiment/modeling.py`, `kaggle/finetune_xlmr.py`, [Fine-tuning XLM-R on a GPU](#fine-tuning-xlm-r-on-a-gpu) |
| Compare accuracy and F1 | Done, with 95% bootstrap ranges and significance tests | [Model comparison](#model-comparison), [Which differences are real](#which-differences-are-real) |
| Detailed error analysis | Metrics, slices, challenge examples, and a structured 30-case UCI review | [Where the models struggled](#where-the-models-struggled) |
| Live stream through Kafka | Done | `sentiment/stream.py`, [Live stream check](#live-stream-check) |

### Pipeline and scale (added 8 December 2026)

| Capability | Status | Where |
| --- | --- | --- |
| Second public corpus (silver labels, Apache 2.0) | Done | `sentiment/silver.py`, [Silver corpus](#silver-corpus) |
| Spark trained on gold plus silver data, with saved weights | Done | `artifacts/models/`, [Training on more data](#training-spark-on-more-data) |
| Spark model served without a JVM, verified against Spark | Done | `sentiment/sparkmodel.py` |
| Spark Structured Streaming job: Kafka, validation, scoring, Parquet lake, dead-letter topic | Done and verified locally | `sentiment/streaming.py`, [Streaming pipeline](#streaming-pipeline-and-scale-test) |
| Scale test: 20,000 events replayed through the stream | Done once, on one laptop | `artifacts/load-test.json` |
| The live demo runs every method in parallel; Performance and Real-time show the new data | Done. Checked in headless Edge at desktop width and 390 px, not on a real phone | `sentiment/web/` |
| Public Vercel site updated with the new build | Done on a separate project in the author's own Vercel account (`roman-urdu-sentiment-lab`). The older `roman-urdu-sentiment` project belongs to another account and has not been redeployed | `scripts/prepare_vercel.py` |
| XLM-R fine-tuned on Roman Urdu text on a Kaggle GPU, exported to quantized ONNX and served by the dashboard | Done and verified locally (served files match the benchmark exactly) | `kaggle/`, `artifacts/gpu/results/`, `artifacts/models/xlmr-finetuned*/` (not committed, 279 MB each) |
| Second GPU round: silver-then-UCI training and XLM-R large, to raise the score | Done. UCI accuracy rose from 66.3% to 72.3% with the large model. The 80% target was **not** reached on UCI, and the large model scores lower on silver (75.3%) than the mixed-data model (81.5%). Benchmark only; not served on the hosted site | `kaggle/improve/`, `artifacts/gpu/results/improve/` |
| Third GPU round: more data (Daraz reviews), more epochs, XLM-R large and MuRIL large, to reach 80% | Done. Neither large model beat the earlier large model on UCI (71.7% each, against 72.3%); averaging the two reached 75.0%, which is not a significant gain (p = 0.29). The 80% target was **not** reached. Daraz reviews score 86–88%. Research result only; the large files are not served | `kaggle/scale/`, `artifacts/gpu/results/scale/`, [Third round](#third-round-more-data-more-epochs-two-large-models) |
| Fine-tuned model on the Vercel site | Done and checked live: weights are in the `xlmr-finetuned-v1` GitHub release and the function loads them into memory on a cold start (about 5 s). The first attempt wrote them to `/tmp`, which filled Vercel's disk and broke the zero-shot model; the loader no longer writes them to disk. The base model declares no license | `scripts/prepare_vercel.py`, `sentiment/modeling.py` |
| Bootstrap 95% ranges and exact McNemar tests on every model pair | Done | `sentiment/stats.py`, `artifacts/evaluation/stats.json` |
| Blind in-browser annotation tool (works on a phone, saves after every click, resumes) | Built and tested through its API and screenshots. Available if people want to add a human pair | `python -m sentiment annotate a` / `b` |
| Product page (site branded Mizaj): live demo with marked spelling fixes, four ways to use it, engine table and accuracy summary computed from the saved results; Try it (bulk file analysis and CSV export); API reference with a live request console; Performance (benchmarks, glossary); Real-time | Done. Driven end to end in headless Edge (Playwright core) at 1440 px and 390 px: demo, engine switch, example buttons, tabs, copy, bulk run, CSV upload and export, API console, every view; no horizontal overflow at 390 px. Not tried on a real phone | `sentiment/web/` |
| `docker compose up --build` running the whole stack | Done and verified once on one laptop: all four services started, the topics were created, the API container served four methods, and events published to Kafka reached the Parquet lake scored by all four methods. This run found that the lake schema had no `finetuned` column, so that label was being dropped; fixed and covered by a test | `compose.yaml`, `Dockerfile`, `sentiment/streaming.py` |
| FastAPI service | **Not built.** The standard-library server was kept because the hosted site and tests depend on it | `sentiment/dashboard.py` |

### What was checked on 4 December 2026

- The 10 unit tests passed on Windows and in a Linux container.
- All three models ran on the full test and challenge sets in a `python:3.10-slim` container with Java 21. Spark and XLM-R scores matched the previous report. Lexicon scores changed because its vocabulary was extended.
- A local Kafka broker passed messages through the worker with the lexicon and with XLM-R.
- Not checked: the one-line Docker command in the README. The verification run used the same base image but reused an existing PySpark install. The dashboard was not opened in a browser.

### What was checked on 8 December 2026

- 21 unit tests passed on Windows.
- The full benchmark (three methods, plus Spark on gold and silver data) ran in a Linux container with Java 21. All earlier scores reproduced exactly.
- The exported Spark weights gave the same label as Spark itself on all 1,830 evaluation rows, for both models.
- The streaming job read Kafka, wrote Parquet, reported 3 valid and 2 invalid test messages correctly, resumed from its checkpoint after a restart without replaying events, and processed the 20,000-event replay with no failures.
- The upgraded pages rendered in headless Edge with the real saved results. Interaction (clicking the set toggle, publishing from the browser to Kafka) was not exercised.

### What was checked later on 8 December 2026

- 33 unit tests passed on Windows, including the statistics, the annotation server (blindness, atomic saves, resume) and the Spark-weights agreement test. `node --check` passed on both front-end scripts.
- The annotation page rendered in headless Edge (it has its own stylesheet, `annotate.css`, since the dashboard was redesigned). The annotation server was driven through its HTTP API with a throwaway label written to a temporary folder. The real `artifacts/annotation/completed/` was not touched.
- Not exercised: clicking through the UI by hand, labeling on a real phone, and the browser-to-Kafka demo end to end.

### What was checked after the GPU run

- The Kaggle kernel completed on a Tesla T4. Its outputs were downloaded and the training log is kept in `artifacts/gpu/results/`.
- The exported test IDs matched the evaluation set exactly (1,830 of 1,830) with no overlap with the training IDs.
- The benchmark was rebuilt from the saved Spark and zero-shot predictions (not rerun), so those columns are unchanged. Only the fine-tuned columns are new, and the lexicon was recomputed.
- The dashboard returned live labels from all four methods through the API, and the Performance page rendered seven models in headless Edge. After the second GPU round the hosted benchmark API also returned seven models (the large model at 72.3% on UCI) and the hosted live demo still ran all four methods.
- The hosted site (`roman-urdu-sentiment-lab`) ran all four methods together in one request. The 30 challenge sentences matched the stored benchmark labels on 30/30 for the lexicon, 30/30 for Spark (the gold+silver model), 28/30 for zero-shot XLM-R and 29/30 for the fine-tuned model. The fine-tuned miss is expected: dynamic INT8 quantization shifts a few borderline labels between Windows and the Linux host.
- Cold start for the fine-tuned model was about 5 s including the download, and warm requests about 0.8 s.
- 39 unit tests passed, including one that loads the model through a local file server and checks that nothing is written to the temp directory.
- After the third GPU round: 49 unit tests pass. The new Performance panel (Larger models and more data) was checked in headless Edge at 1440 px and 390 px, locally and on the hosted site, with no console errors and no horizontal overflow, and the full browser flow passed 36 checks on both. Its one scripted failure, the skip-link check, is a test-order artifact: on a fresh load the first tab stop is the skip link.
- Not done: redeploying the older `roman-urdu-sentiment` project, load testing the hosted site, and a second training seed.

### Next steps, in order

1. **Optional, strengthens the evidence:** have two people label the 75 items with `python -m sentiment annotate a` and `b` (add `--host 0.0.0.0` for a phone on the same Wi-Fi). They must not open the Performance page, `data/` or `artifacts/evaluation/` first. Save to a new folder with `--completed`, then run `python -m sentiment agreement <a.csv> <b.csv> --out <new agreement.json>`. The current files hold the AI labels, so do not overwrite them without keeping a copy.
2. Have a Roman Urdu reader review the corpus-derived words in `sentiment/lexicon.py`. An AI assistant picked them.

Optional improvements: tune Spark and the fine-tuning settings on the dev split, run several seeds, try character n-grams for spelling variation, fine-tune on the confusing UCI labels after a review, and add more spelling aliases. New aliases change duplicate grouping and therefore the test split, so every number would need to be regenerated.

Do not describe the AI-made annotation labels as human agreement. Do not choose lexicon words or settings from the test or challenge examples.

### Verification on 7 December 2026

- All 10 unit tests passed. A fresh Windows benchmark reproduced the saved evaluation JSON byte for byte. The prediction and error exports matched apart from line endings inside two source comments.
- The dashboard API returned live lexicon and XLM-R results for both phrase pairs, and served the 30 reviewed UCI rows. Browser visual verification is pending because the browser connection was unavailable.
- The agreement workflow was checked with temporary test data. The two real sheets still have 75 blank labels each.

## Data


The evaluation used 300 held-out comments from the UCI Roman Urdu Data Set and a separate 30-item challenge set of Urdu–English examples written for this project. Both sets are balanced across three labels. The UCI archive contained 20,229 rows. Cleaning corrected one mistyped label and excluded 167 unusable rows, 532 repeat rows, and 154 rows from groups with contradictory labels. The remaining 19,376 rows yielded 19,076 training records and 300 test records. [UCI Roman Urdu Data Set](https://doi.org/10.24432/C58325)

### Silver corpus

A second public corpus, [Inferencelab RomanUrdu-NLP-Sentiment-Corpus](https://huggingface.co/datasets/Inferencelab/RomanUrdu-NLP-Sentiment-Corpus) (Apache 2.0, pinned to revision `618f089`, checksum verified), adds 134,053 rows. Its card says labels were produced with LLM assistance and checked by humans.

- It contains nearly all of UCI: 19,375 of the 19,376 cleaned UCI rows appear in it. Training on it and testing on UCI would leak the test set, so every text that also appears in UCI or in the challenge set was removed (37,837 rows).
- Where the two corpora share a row, their labels match on only 78.1% of 16,975 rows (2,400 ties skipped). Most conflicts are UCI neutral rows that the silver corpus calls positive (1,438) or negative (1,212). The two sources use different labeling conventions, so silver labels are used for training and for a separate test, never to replace the UCI test set.
- After removing 699 conflicting rows, 11,706 repeats and 290 invalid rows, 83,521 rows remain: 82,021 for training and a balanced test set of 1,500 (500 per class).

### Other public sources checked

More data was the obvious way to raise accuracy, so other public Roman Urdu sets were checked for rows that UCI and the silver corpus do not already hold. After the same duplicate and leakage filters, almost none were new:

| Source | License | New rows | Used |
| --- | --- | ---: | --- |
| RUSAD (11,000 Roman Urdu reviews, no neutral class) | CC BY 4.0 | 6 | No. It was already inside the silver corpus, so the code was removed |
| Four Kaggle copies of Roman Urdu review sets | not checked | 6 to 28 each | No |
| [Daraz code-mixed product reviews](https://www.kaggle.com/datasets/yrrebeere/daraz-code-mixed-product-reviews) | none shown on Kaggle | about 16,100 | Yes, see below |
| Mendeley Roman Urdu sets | CC BY 4.0 | not counted | No. The site refuses scripted downloads (HTTP 403), and a manual browser download is needed |

The large public Roman Urdu sets are already in the project, so adding more Roman Urdu data was never going to change the picture much.

**Daraz.** `sentiment/daraz.py` loads about 16,100 reviews (mostly English and code-mixed Roman Urdu) labeled positive, neutral or negative, after removing texts that also appear in UCI, the challenge set or the silver corpus. 300 balanced reviews are held out as a test set and the rest are training data. Kaggle shows no license for the file, so it is never committed or redistributed (`data/raw/` is git-ignored) and it is checked against a pinned SHA-256 after download. The labels are used as the dataset gives them; how they were produced was not checked.

## Model comparison

| Model | UCI accuracy | UCI macro-F1 | Challenge accuracy | Challenge macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Extended lexicon | 44.7% | 0.387 | 66.7% | 0.651 |
| Spark MLlib TF-IDF + logistic regression | 53.7% | 0.531 | 30.0% | 0.296 |
| Spark MLlib trained on gold + silver data | 55.0% | 0.550 | 46.7% | 0.466 |
| Multilingual XLM-R as is (zero-shot), quantized ONNX | 47.7% | 0.463 | 80.0% | 0.801 |
| **XLM-R fine-tuned on UCI** (GPU) | 64.7% | 0.645 | 76.7% | 0.767 |
| **XLM-R fine-tuned on UCI + silver** (GPU) | 66.3% | 0.662 | **83.3%** | **0.836** |
| **XLM-R large fine-tuned, silver then UCI** (GPU, 562 MB) | **72.3%** | **0.723** | 76.7% | 0.766 |

Macro-F1 gives each label equal weight. A classifier that predicts neutral on every item would reach 33.3% accuracy and 0.167 macro-F1 on either split. Fine-tuning XLM-R on our own labeled text is the largest gain in the project: about 17–19 points on UCI over the same model used as is for the base-size models, and 24.6 points for the large model (72.3% against 47.7%). No model reaches 80% on the UCI test set; the large model's 95% range is 67.0–77.3%. The next section shows which differences are statistically established; the 30-item challenge set is too small to separate the top methods.

### Which differences are real

`python -m sentiment stats` adds 95% bootstrap ranges (2,000 resamples, seed 42) and an exact two-sided McNemar test for every model pair on the same items (`artifacts/evaluation/stats.json`). A p-value below 0.05 is read as a real difference.

| Comparison | UCI (300) | Challenge (30) | Silver (1,500) |
| --- | --- | --- | --- |
| Lexicon vs Spark | Spark better, p = 0.009 | Lexicon better, p = 0.007 | Tied, p = 0.96 |
| Lexicon vs XLM-R as is | Tied, p = 0.53 | Tied, p = 0.29 | XLM-R better, p < 0.001 |
| Spark vs XLM-R as is | Tied, p = 0.16 | XLM-R better, p < 0.001 | XLM-R better, p < 0.001 |
| Spark vs Spark + silver | Tied, p = 0.73 | Tied, p = 0.18 | Spark + silver better, p < 0.001 |
| XLM-R as is vs fine-tuned (UCI) | **Fine-tuned better, p < 0.001** | Tied, p = 1.0 | Fine-tuned better, p < 0.001 |
| XLM-R as is vs fine-tuned (UCI + silver) | **Fine-tuned better, p < 0.001** | Tied, p = 1.0 | Fine-tuned better, p < 0.001 |
| Best Spark (+ silver) vs fine-tuned (UCI) | **Fine-tuned better, p = 0.007** | Fine-tuned better, p = 0.004 | Tied, p = 0.92 |
| Fine-tuned (UCI) vs large fine-tuned | **Large better, p = 0.008** | Tied, p = 1.0 | Large better, p < 0.001 |
| Fine-tuned (UCI + silver) vs large fine-tuned | **Large better, p = 0.036** | Tied, p = 0.63 | **Fine-tuned (UCI + silver) better, p < 0.001** |
| Best Spark (+ silver) vs fine-tuned (UCI + silver) | **Fine-tuned better, p < 0.001** | Fine-tuned better, p = 0.003 | Fine-tuned better, p < 0.001 |
| Fine-tuned (UCI) vs fine-tuned (UCI + silver) | Tied, p = 0.59 | Tied, p = 0.63 | UCI + silver better, p < 0.001 |

95% accuracy ranges on UCI: lexicon 39.3–50.3%, Spark 48.0–59.3%, Spark + silver 49.3–60.3%, XLM-R as is 42.0–53.3%, fine-tuned (UCI) 59.3–70.0%, fine-tuned (UCI + silver) 61.0–71.3%. What can be claimed:

- Both fine-tuned models beat every other method on UCI, the held-out set that matches their training labels.
- Fine-tuning on UCI alone does not improve the 30 challenge items over the zero-shot model (it had 80.0% as is). The challenge set is too small to rank the top methods, and the lexicon is not clearly worse than any of them there.
- Adding the silver rows to fine-tuning does not significantly change the UCI score (p = 0.59). It helps clearly on the silver test set, where the labels share the silver convention.
- Both Spark models are clearly worse than both fine-tuned models on UCI and on the challenge set. On the silver set only the UCI + silver fine-tuned model clearly beats Spark + silver.
- Each test uses one fixed sample, so the ranges describe sampling noise on that sample and not training variation.

Full results are in `artifacts/evaluation/`.

### Silver-label test set

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Extended lexicon | 50.9% | 0.473 |
| Spark MLlib, gold data only | 50.8% | 0.484 |
| Spark MLlib, gold + silver data | 68.9% | 0.690 |
| Multilingual XLM-R as is | 61.7% | 0.608 |
| XLM-R fine-tuned on UCI | 69.1% | 0.691 |
| XLM-R fine-tuned on UCI + silver | 81.5% | 0.815 |

This set has 1,500 held-out silver rows, balanced across the three labels. Scores here measure agreement with the silver labeling scheme, not with UCI's.

## Training Spark on more data

Adding 82,021 silver rows to the 19,076 UCI training rows (101,097 in total, same model settings) changed the Spark results as follows.

| Test set | Gold only | Gold + silver | Change |
| --- | ---: | ---: | ---: |
| UCI, 300 comments | 53.7% | 55.0% | +1.3 points (4 comments) |
| Challenge, 30 examples | 30.0% | 46.7% | +16.7 points (5 examples) |
| Silver, 1,500 rows | 50.8% | 68.9% | +18.1 points |

Read these carefully. The silver gain is large partly because the model learns the silver labeler's conventions. The UCI gain is about 4 comments out of 300, which is within the noise of a test that small. The challenge gain is 5 examples out of 30. The model still scores below XLM-R on the challenge (46.7% against 80.0%). More data helped, but the evidence is weak outside the silver set.

## Extending the lexicon

The lexicon was built in three steps. The matching rules for negation, intensifiers and contrast stayed the same.

| Vocabulary | UCI accuracy | UCI macro-F1 | Challenge accuracy | Challenge macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| English seed words | 34.7% | 0.201 | 50.0% | 0.446 |
| Plus hand-written Roman Urdu words | 35.7% | 0.231 | 66.7% | 0.654 |
| Plus words picked from the training split | 44.7% | 0.387 | 66.7% | 0.651 |

On the silver test set the same three steps scored 39.1%, 44.5% and 50.9% accuracy.

The third step took words that appear far more often under one label in the 19,076 training records (`scripts/lexicon_candidates.py`), then kept by hand those that express sentiment. It raised UCI accuracy by 9 points and left challenge accuracy unchanged.

Many of the added words are blessings and congratulations (`ameen`, `mubarak`, `mashallah`) or words about violence and wrongdoing (`qatal`, `zakhmi`, `saza`). This reflects what the UCI corpus labels positive and negative, which may explain why the words did not help on product and service examples. This step was added after the earlier lexicon's test scores were already known. No test or challenge text was used to pick words.

## Where the models struggled

The lexicon predicted neutral on 243 of 300 UCI comments. It correctly labeled 95 of 100 neutral comments, 17 of 100 negative comments, and 22 of 100 positive comments. Its most frequent errors were negative → neutral (78) and positive → neutral (70). The lexicon defaults to neutral when its rules return a zero score.

Spark had the highest UCI macro-F1 and correctly labeled 18 of the 27 comments flagged as possibly code-switched. It still labeled 46 positive and 38 negative UCI comments as neutral. On the authored challenge, it scored below the all-neutral baseline in accuracy and missed every contrast example. The challenge's product and service scenarios may differ from the phrasing Spark learned on the corpus.

XLM-R correctly labeled 69 of 100 negative UCI comments, the highest negative recall of the three models. It labeled 49 neutral and 39 positive UCI comments as negative. It correctly classified six of seven challenge examples with implicit sentiment. All three models missed both sarcastic challenge examples.

| Set | Error slice | Items | Lexicon errors | Spark errors | XLM-R errors |
| --- | --- | ---: | ---: | ---: | ---: |
| UCI | Spelling variants | 39 | 22 | 19 | 16 |
| UCI | Negation | 56 | 35 | 33 | 28 |
| UCI | Contrast | 8 | 7 | 5 | 6 |
| UCI | Possible code-switching | 27 | 16 | 9 | 15 |
| Challenge | Code-switching | 30 | 10 | 21 | 6 |
| Challenge | Spelling variants | 4 | 0 | 2 | 0 |
| Challenge | Negation | 7 | 2 | 4 | 2 |
| Challenge | Contrast | 6 | 3 | 6 | 2 |
| Challenge | Implicit sentiment | 7 | 7 | 5 | 1 |
| Challenge | Sarcasm | 2 | 2 | 2 | 2 |
| Challenge | Mixed polarity | 2 | 1 | 2 | 2 |

UCI slices use surface cues and can overlap. The possible code-switching slice can include loanwords. The challenge examples were assigned tags during authoring. Several slices have too few items for a general performance claim.

| Challenge case | Gold | Lexicon | Spark | XLM-R | Reading |
| --- | --- | --- | --- | --- | --- |
| 007. “Support ne aadhi raat ko bhi mera issue solve kar diya.” | Positive | Neutral | Positive | Positive | The quick resolution conveys praise through a favorable outcome. |
| 012. “Support walon ne reply tak nahi diya, teen din ho gaye.” | Negative | Neutral | Negative | Negative | The lack of a reply signals dissatisfaction. The lexicon needs a scored term near the negator. |
| 013. “Kya great service hai, package sirf teen haftay late aaya.” | Negative | Positive | Positive | Positive | The late delivery makes the literal praise sarcastic. |
| 016. “The shoes look nice lekin sole pehle din toot gaya.” | Negative | Positive | Neutral | Negative | The first clause praises appearance. The second describes a more serious failure. |
| 027. “Sound achhi hai lekin fit kharab hai, dono barabar matter karte hain.” | Neutral | Negative | Negative | Negative | The final clause explicitly gives equal weight to the praise and criticism. |

The 30 examples target known language patterns and supply class labels by design. Their scores describe this small challenge set.

### Structured UCI review

For each source class, the UCI rows where at least one of the three models disagreed with the source label were sorted by ID. Ten were sampled per class with Python's `random.Random(42)` initialized for each class. The AI-assisted reading assigned one primary theme to each case from its wording and the three predictions. These counts describe the selected errors, and the themes are provisional interpretations.

| Primary theme | Cases |
| --- | ---: |
| Factual text predicted as sentiment | 7 |
| Mixed or contextual sentiment | 6 |
| Missing context | 5 |
| Implicit approval | 5 |
| Colloquial sentiment | 4 |
| Possible source-label issue | 2 |
| Negation | 1 |

In `uci-11855`, the product broke on day one and the writer says the money was wasted. The lexicon predicted positive even though the praise refers to alternatives. In `uci-00484`, the writer thanks the participants and XLM-R captures the positive stance while the lexicon and Spark predict neutral. In `uci-00767`, a factual headline carries a positive source label, which illustrates why disagreement can reflect annotation choices as well as model behavior. The source labels were retained for scoring. [All case notes](artifacts/evaluation/uci-review.json)

## Fine-tuning XLM-R on a GPU

`kaggle/finetune_xlmr.py` continues the training of the multilingual sentiment model on the same labeled text the other methods use, on a free Kaggle Tesla T4 (PyTorch 2.11, mixed precision, batch 32, learning rate 2e-5, linear warm-up, up to 128 tokens). The Kaggle dataset and kernel are private. Two runs differ only in their training data:

| Run | Training rows | Epochs | Training time | Epoch chosen by dev set |
| --- | ---: | ---: | ---: | ---: |
| Fine-tuned on UCI | 18,123 | 4 | 9 min | 3 (dev macro-F1 0.692) |
| Fine-tuned on UCI + silver | 100,144 | 2 | 25 min | 2 (dev macro-F1 0.672) |

A dev set of 953 rows, 5% of the UCI training rows, picks the best epoch for both runs. The 1,830 test items, with the same IDs as every other method, were never used for training or epoch choice, and none of them is in the training data (checked by ID before upload).

**Quantization costs a few points, and what the benchmark reports.** The model files are dynamically quantized to INT8 so that one file is 279 MB. This changes some labels. The accuracy of the unquantized PyTorch models on the same test items is higher on UCI and the challenge set:

| Test set | Fine-tuned (UCI), unquantized | as served | Fine-tuned (UCI + silver), unquantized | as served |
| --- | ---: | ---: | ---: | ---: |
| UCI (300) | 65.3% | 64.7% | 66.7% | 66.3% |
| Challenge (30) | 73.3% | 76.7% | 86.7% | 83.3% |
| Silver (1,500) | 69.5% | 69.1% | 82.5% | 81.5% |

The benchmark above reports "as served": the quantized files, scored locally one text at a time, which is also how the live demo serves them. INT8 dynamic quantization picks activation scales per batch, so the same model gave slightly different labels in the Kaggle run (batches of 32 on Linux) and locally (Windows), differing on 4–9% of items while giving similar accuracy. Expect the hosted site to differ from these figures by a point or two. The existing zero-shot XLM-R column was scored in batches of 16 and has the same sensitivity.

**Which model is served.** The live demo serves the UCI-only model. It had the higher dev macro-F1 (0.692 against 0.672), and that rule was fixed before the test scores were seen. The UCI + silver model scores higher on the challenge and silver sets, and its dev gap is small enough to be noise, so it is the better choice if its extra training data matters for your use. Both appear on the Performance page.

**What this does not show.** One training seed per run, no hyperparameter search, and the UCI labels themselves are noisy (see [Annotation agreement](#annotation-agreement)), which caps what any model can score on them. The silver gain is partly the model learning the silver labeler's conventions.

Files: `artifacts/gpu/results/results.json` (settings, per-epoch dev scores, unquantized test scores), `training-log.txt`, and the Kaggle-side predictions. The ONNX files are not committed. [Reproduction steps](kaggle/README.md).

### Second round: silver then UCI, and XLM-R large

The first mixed run is 82% silver text, and the silver corpus labels neutral differently from UCI. `kaggle/improve/improve_xlmr.py` tests two ideas on the same splits and the same 953-row dev set: train on silver first and finish on UCI alone, and use the larger `xlm-roberta-large` model. Each run was trained once (seed 42), and the winner was chosen by dev macro-F1, not by test scores.

| Run | Dev macro-F1 | UCI | Silver | Challenge |
| --- | ---: | ---: | ---: | ---: |
| First round, UCI only (unquantized) | 0.692 | 65.3% | 69.5% | 73.3% |
| First round, UCI + silver (unquantized) | 0.672 | 66.7% | 82.5% | 86.7% |
| Base model, silver then UCI (unquantized) | 0.690 | 65.3% | 75.8% | 76.7% |
| **Large model, silver then UCI (unquantized)** | **0.719** | **72.3%** | 75.7% | 80.0% |
| Large model as served (INT8, one text at a time) | | 72.3% | 75.3% | 76.7% |
| Average of the base and large runs (unquantized) | 0.722 | 71.7% | 77.1% | 80.0% |

What this shows and does not show:

- **Staging did not help the base model.** It scored the same on UCI as before (65.3%) and lost accuracy on silver. The mismatch between the two labeling styles is not fixed by training order.
- **The larger model did.** It is significantly better than every other model on UCI (p = 0.008 against the UCI-only model and p = 0.036 against the UCI + silver model; see the table above). Its weakest class is neutral (precision 0.68, recall 0.67).
- **The 80% target on UCI was not reached.** The best 95% range is 67.0–77.3%. UCI has 14 test rows that every model gets wrong, and the source labels disagree with the silver corpus on 22% of shared rows, so a clean 80% is not a realistic expectation here.
- **Quantization adds noise of a few points.** The same large INT8 file scored 69.7% on UCI in the Kaggle run (batches of 32 on Linux) and 72.3% here (one text at a time on Windows). The benchmark reports the one-text-at-a-time number because the benchmark protocol was fixed earlier, and this is the range to expect, not a precise figure.
- **It costs more.** The INT8 file is 562 MB, twice the 279 MB of the base size, which is too big to load next to the other model on the hosted site without testing its memory first. It is in the benchmark only: the hosted site and the live demo still serve the 279 MB UCI-only model. The average of the two runs was not better than the large model alone.
- **Limits.** One seed per run, no hyperparameter search, and the same noisy UCI labels.

Files: `artifacts/gpu/results/improve/` (`results.json`, `training-log.txt`, per-row predictions and class probabilities).

### Third round: more data, more epochs, two large models

The earlier rounds left two open questions: would more data and more epochs lift UCI toward 80%, and would a second large model with a different vocabulary help? `kaggle/scale/scale_xlmr.py` trains `xlm-roberta-large` and `google/muril-large-cased` (MuRIL is pre-trained on Indian languages, including transliterated text) on the same splits as before, plus Daraz.

- **Stage 1:** one epoch on the silver rows and the Daraz training rows (about 97,000 rows).
- **Stage 2:** four epochs on the UCI training rows and a balanced 6,799-row slice of Daraz, so Daraz does not drown out the neutral class.
- **Selection:** the best epoch by the mean macro-F1 of two dev sets (953 UCI rows and 790 Daraz rows). Test sets were scored once. One seed per run, on a Tesla T4, about 75 to 80 minutes of training per model.

Accuracy before quantization (PyTorch, from `artifacts/gpu/results/scale/results.json`):

| Run | UCI (300) | Silver (1,500) | Daraz (300) | Challenge (30) |
| --- | ---: | ---: | ---: | ---: |
| Second round, XLM-R large (silver then UCI) | **72.3%** | 75.7% | not measured | 80.0% |
| XLM-R large, adds Daraz, more epochs | 71.7% | 76.1% | 86.3% | 83.3% |
| MuRIL large, adds Daraz, more epochs | 71.7% | 76.1% | 88.0% | 80.0% |
| Both averaged (class probabilities) | **75.0%** | 76.9% | 87.3% | 83.3% |

What this shows and does not show:

- **More data and more epochs did not lift UCI.** Each new model scores 71.7%, against 72.3% for the earlier large model. On the 300 UCI rows they disagree on 46 rows (22 in favor of the new one, 24 against, p = 0.88), so this is a tie. The UCI dev score moved by only about one point across the four epochs of stage 2.
- **Averaging the two models gave the best number, 75.0%, but it is not a clear win.** It beats the earlier large model on 26 rows and loses on 18 (p = 0.29). Its 95% range on 300 comments is about 70% to 79%. The same pattern holds on silver (p = 0.18). The ensemble is two models, so it also costs twice the compute.
- **The 80% target on UCI was not reached.** 58 of the ensemble's 75 UCI mistakes involve the neutral class, and only 17 swap positive and negative. The UCI and silver labelers disagree on 22% of shared rows (see [Silver corpus](#silver-corpus)), which sets a ceiling no model can pass by seeing more of the same labels.
- **Daraz reviews score 86% to 88%**, The cause was not tested: the text is mostly English product reviews, and the training rows come from the same source. This is not a comparison, because models trained without Daraz were not scored on it.
- **MuRIL cannot be served as it stands.** Its INT8 ONNX export collapsed to predicting almost only neutral (33.3% on UCI), so only its PyTorch scores are valid. The XLM-R large INT8 file works and scored 70.3% on UCI (Kaggle, batches of 32), about a point and a half below its PyTorch score.
- **Not done:** adding Daraz as a fourth test set for every model (the Spark models would need to be rescored), serving either large model on the hosted site (562 MB each), and more than one seed.

The Performance page shows this table. Files: `artifacts/gpu/results/scale/` (`results.json`, per-row predictions and class probabilities). The model files are not committed.

## Streaming pipeline and scale test

`python -m sentiment kafka stream` runs a Spark Structured Streaming job:

1. It reads `roman-urdu-text` from Kafka in micro-batches.
2. It validates each message. Bad messages go to the dead-letter topic and to a Parquet table.
3. It cleans spellings and scores each valid event with the lexicon, the Spark model (through its exported weights) and, if enabled, XLM-R.
4. It appends events, per-minute counts and invalid records to a Parquet lake in `artifacts/lake/`, sends predictions to `roman-urdu-predictions`, and keeps a small `summary.json` that the dashboard reads.
5. Spark checkpoints its Kafka offsets, so a restart continues where it stopped.

Scoring runs on the Spark driver inside each micro-batch, so Spark handles ingestion, batching, checkpointing and the lake, while the models run as ordinary Python. This is a design choice and not a distributed scoring job.

**Checks.** Three valid messages and two malformed ones produced three scored events and two invalid records. All three methods agreed on the three phrases. Stopping and restarting the job processed no event twice.

**Scale test** (`artifacts/load-test.json`). 20,000 comments sampled from UCI and the silver corpus were published in about one second and consumed by the job with the lexicon and Spark methods. The job finished in about 17 seconds at roughly 1,200 events per second, in four micro-batches of 5,000, with no failures. The environment was Docker Desktop on one laptop with Spark on two local cores and a single-partition Kafka topic. Only the two fast methods were included. XLM-R throughput was not measured. This shows the pipeline works at that volume, not how it scales across machines.

## Live stream check

A local Apache Kafka broker received three messages, once for a lexicon worker and once for an XLM-R worker: “Delivery bht fast thi.”, “Picture quality achi nahi hai.” and “Meeting 3 baje hai.” Both workers returned positive, negative and neutral in that order, and each output kept its original event ID. A malformed message in each run went to the invalid-message topic. The recorded events are in `artifacts/kafka-smoke.json`.

## Annotation agreement

**Who labeled.** Both annotators are the AI assistant that built the project (Claude), not people. At the owner's request it labeled the 75 blind items (45 UCI rows and 30 challenge examples, from `artifacts/annotation/round-1/`) in two separate passes: pass A for annotator A, then pass B afresh from the text alone, without opening the reference labels or the model results. Both passes come from the same model with the same guidelines, so they are not independent in the way two people are. Expect the agreement below to be higher than between two humans. The files are `artifacts/annotation/completed/annotator-{a,b}.csv` and the result is `artifacts/annotation/agreement.json`, tagged `"annotators": "ai"`.

| Measure | Result |
| --- | --- |
| Items | 75 |
| Percent agreement | 94.67% (71 of 75) |
| Cohen's kappa | 0.9185 |
| Annotator A vs UCI source labels (45 rows) | 66.7% (30 of 45) |
| Annotator B vs UCI source labels (45 rows) | 64.4% (29 of 45) |

The four disagreements are `uci-16647`, `uci-09223`, `uci-11129` and `uci-00550`. Each is A positive or negative against B neutral, on short or unclear comments (“chal shabash”, “Hahah ri8”, a news headline about a shooting, an unfinished sentence). The 64–67% match with the UCI labels shows the source labels themselves are noisy: they disagree with a careful reader on about a third of these comments, which is a likely reason the models score between 45% and 55% on UCI. That reading rests on 45 items and AI judgment, so treat it as a hint. For a human pair, see next steps.

## Limitations

- The UCI test set is balanced by design, so accuracy on a natural stream may differ.
- The source labels have not been independently checked, and the silver labels were produced with LLM assistance.
- The UCI test set has 300 comments and the challenge set 30, so small score differences are not reliable. The significance tests above quantify this but do not remove it.
- The scale test ran once, on one machine, without XLM-R.
- Fine-tuned XLM-R: one seed per run, quantized files whose labels vary slightly with runtime and batching, and weights that are not published anywhere public.
- The 30 challenge items were written for this project, and their tags and labels were assigned at authoring time.
- Slices with fewer than about 10 items support no general claim.
- No model reaches 80% on the UCI test set. The best score, two large models averaged at 75.0%, is within the noise of the single large model (72.3%), and the source labels disagree with the silver labels on 22% of shared rows.
- The Daraz reviews have no stated license and unchecked labels, and only the three third-round runs were scored on them.
