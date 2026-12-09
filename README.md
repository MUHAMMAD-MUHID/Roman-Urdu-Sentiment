# Roman Urdu Sentiment

This MVP classifies Roman Urdu and Urdu–English text as positive, neutral, or negative. It includes a reproducible benchmark, a blind annotation workflow, and a live Kafka pipeline. The command-line interface works without a browser.

## Status

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the project charter, assignment checklist, dashboard design, and five-minute classroom demo.

The dataset cleaning, model comparison (with confidence ranges and significance tests), error analysis, Spark streaming job and Kafka pipeline are built. Inter-annotator agreement is measured on 75 items, but **by two AI annotation passes, not two people** (see [Independent annotation](#independent-annotation)). A human pair can be added with the tool described there. [REPORT.md](REPORT.md#project-status-and-handoff) lists what is done, what is not, and what to do next.

## Where to find each requirement

| Requirement | Where to look |
| --- | --- |
| Collect Roman Urdu and mixed text | UCI corpus, second corpus (`sentiment/silver.py`), `data/challenge.jsonl` |
| Clean inconsistent spellings | `sentiment/text.py`; the live demo marks each standardized word |
| Two annotators and agreement | [Independent annotation](#independent-annotation) (94.7%, κ 0.92, **AI annotators**) |
| Lexicon, Spark MLlib TF-IDF classifier, pretrained multilingual model | The live demo on the Product page runs them side by side; code in `sentiment/lexicon.py`, `modeling.py`; GPU fine-tuning in `kaggle/` |
| Accuracy and F1, with proof the gaps are real | Performance page, `artifacts/evaluation/stats.json`, [REPORT.md](REPORT.md#which-differences-are-real) |
| Error analysis | Performance page and [REPORT.md](REPORT.md#where-the-models-struggled) |
| Live stream through Kafka and Spark | Real-time page, [Spark streaming job](#spark-streaming-job-and-scale-test) |

The **Product** page, the dashboard's home, is the best first stop: it shows what the system does and how to use it, and builds its accuracy summary from the saved results. The site is branded **Mizaj**.

## Architecture

```
UCI + silver corpus ──► Kafka ──► Spark Structured Streaming ──► Parquet lake (events, metrics, invalid)
 or live messages                  validate, clean, score                │
                                   (lexicon, Spark weights, XLM-R)       ▼
                                          │                        summary.json ──► dashboard
                                          └──► predictions topic ──────────────────► live feed
```

- **Backend:** Python 3.10, the standard-library HTTP server in `sentiment/dashboard.py`, Spark 4 for training and streaming, Kafka for messages, ONNX Runtime for XLM-R.
- **Models:** an extended lexicon (rules), Spark MLlib TF-IDF logistic regression (trained here, on gold or gold plus silver data), a pretrained XLM-R used as is, and three copies of XLM-R **fine-tuned on a Kaggle GPU** with our labeled text, two base-size and one large (the strongest models, see [REPORT.md](REPORT.md#fine-tuning-xlm-r-on-a-gpu)).
- **Frontend:** plain HTML, CSS and JavaScript in `sentiment/web/`.

## Demo dashboard

From the project folder, start the local UI with the installed virtual environment.

```powershell
.\.venv\Scripts\python.exe -m sentiment serve
```

Open [the local dashboard](http://127.0.0.1:8000). It opens on **Product**, with a live demo that marks each standardized spelling and shows the verdict of the engine you pick. **Try it** labels a pasted list or an uploaded .csv/.txt file (up to 100 messages a run) and exports the results, and its wording test compares spelling variants and negation across every engine. **API** documents the JSON endpoints and sends real requests. **Performance** shows accuracy, macro-F1 with 95% ranges, which model differences are real, confusion matrices, reviewed UCI errors, challenge examples, and annotation agreement when available. **Real-time** publishes real messages to Kafka and highlights the prediction with the matching event ID.

Complete [Get started](#get-started) once first. Run the setup and worker commands in [Live Kafka demo](#live-kafka-demo) before publishing from the browser. Every page except Real-time works with Kafka offline. Use `--port 8080` to select a different local port. If the benchmark or annotation exports are missing, generate them using the corresponding commands below.

## Vercel deployment

The [public dashboard](https://roman-urdu-sentiment.vercel.app) includes the live demo, bulk analysis, the API reference and the saved benchmarks. XLM-R downloads its checkpoint when first requested in a new runtime. Use the local dashboard for the live Kafka demonstration.

From the project root, build a fresh deployment folder, then deploy it with a signed-in Vercel CLI.

```powershell
$Preview = Join-Path $env:TEMP ("sentiment-vercel-" + [guid]::NewGuid())
.\.venv\Scripts\python.exe scripts/prepare_vercel.py $Preview
npx vercel --cwd $Preview
```

To let the hosted site also run the fine-tuned model, pass the URL of a folder that serves its three model files over HTTPS: `scripts/prepare_vercel.py $Preview --finetuned-url https://HOST/PATH`. The files are published as the [`xlmr-finetuned-v1` release](https://github.com/MUHAMMAD-MUHID/Roman-Urdu-Sentiment/releases/tag/xlmr-finetuned-v1), so the URL is `https://github.com/MUHAMMAD-MUHID/Roman-Urdu-Sentiment/releases/download/xlmr-finetuned-v1`. The function downloads the files once per cold start (about 5 s) and keeps them in memory, not on disk, because Vercel's `/tmp` holds only about 500 MB and the zero-shot model's own download already fills most of it. Without the option the hosted site shows the fine-tuned scores in Benchmarks and skips that method live. The base model declares no license, so reuse the released weights only as it allows.

The staging script includes the dashboard, aggregate benchmark metrics, project-authored challenge examples, and inference code. Individual UCI comments, human annotation sheets, model caches, and local Git files stay local.

## Get started

Use Python 3.10 and Java 17 or 21. Install Docker Desktop for the Kafka demo. Installing Spark and fetching the 279 MB multilingual checkpoint can take several minutes.

```powershell
py -3.10 -m venv .venv
$Python = ".\.venv\Scripts\python.exe"
& $Python -m pip install -r requirements.txt
& $Python -m sentiment download
& $Python -m sentiment predict "Delivery bht fast thi, mujhe service pasand aayi."
& $Python -m sentiment evaluate
```

To also use the second corpus and save the fitted Spark pipelines, run these instead of the plain `evaluate` command. The saved weights in `artifacts/models/` are what the live demo, the streaming job and the Vercel site load.

```powershell
& $Python -m sentiment download --silver
& $Python -m sentiment evaluate --silver --save-models artifacts/models
```

After an evaluation, `& $Python -m sentiment stats` writes the confidence ranges and significance tests to `artifacts/evaluation/stats.json`. Use `py -3.10 -m sentiment evaluate --models lexicon` for a benchmark without third-party Python dependencies. Use `--train-per-label 1000` to reduce Spark training time or `--test-per-label 20` to check the full pipeline on a smaller sample. Keep the default benchmark settings when reproducing the project results.

## Fine-tuned XLM-R (GPU)

The most accurate methods are copies of XLM-R fine-tuned on a free Kaggle T4. Two base-size models (about 40 minutes for both) reach 64.7% and 66.3% accuracy on the UCI test set, and a second round with XLM-R large (silver data first, then UCI, about 1.5 hours with the base-size comparison run) reaches 72.3%. The same base model used as is reaches 47.7% and Spark MLlib 53.7–55.0%. A third round added about 16,000 Daraz product reviews, more epochs, and a second large model (MuRIL); the two large models averaged reach 75.0%, which is not a significant gain over 72.3%. No model reaches 80% on UCI; the labels themselves are noisy and the two public label sources disagree on 22% of shared rows, see [REPORT.md](REPORT.md#third-round-more-data-more-epochs-two-large-models). The large model (562 MB) is in the benchmark only; the live demo serves the 279 MB UCI-only model. Training code and steps are in [kaggle/](kaggle/README.md). The 279 MB model files are not committed. To use them locally, place `config.json`, `tokenizer.json` and `model_quantized.onnx` in `artifacts/models/xlmr-finetuned/`; the live demo then lists an "XLM-R tuned" engine. Without those files that method is simply hidden and the benchmark numbers remain.

## Dataset and models

- The public UCI Roman Urdu Data Set supplies labeled comments and reviews, including examples with English words alongside Roman Urdu. Attribution goes to Zareen Sharf (2017), DOI 10.24432/C58325, licensed CC BY 4.0. [Dataset and license](https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set). The tracked files under `artifacts/` include excerpts of this data.
- The 30 labeled examples in [data/challenge.jsonl](data/challenge.jsonl) were written for this MVP. They form a separate evaluation set with manually assigned tags for negation, contrast, sarcasm, spelling variants, implicit sentiment, and mixed polarity.
- The classical models normalize Unicode and common spelling aliases, such as `nhi → nahi` and `bht → bohat`. The corpus loader fixes a source label typo, groups duplicates by normalized text before splitting, discards conflicting duplicate groups, and excludes exact normalized overlaps with the challenge set.
- The extended lexicon grows a small English seed list in two steps: hand-written Roman Urdu words and phrases, then words hand-picked from the training split only. It handles local negation, intensifiers, and contrast cues. The evaluation reports the score at each step.
- Spark MLlib trains multinomial logistic regression on hashed unigram and bigram TF-IDF. IDF and classifier parameters are fitted only on the training set.
- The Cardiff NLP multilingual XLM-R sentiment checkpoint runs without fine-tuning through a pinned quantized ONNX export. It uses the model card's input conventions for URLs and mentions and reads the first 128 tokens. The default local model cache is `artifacts/hf/hub`. Results measure transfer to this corpus because the model card lists no Roman Urdu sentiment fine-tuning set. [Model card](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment) · [ONNX export](https://huggingface.co/onnx-community/twitter-xlm-roberta-base-sentiment-ONNX)

## Benchmark and error analysis

The default test set has 100 corpus records per class, drawn with seed 42. All selected models see the same held-out records and challenge examples. The balanced test set makes per-class comparison straightforward. Accuracy on a naturally distributed stream may differ.

The CLI writes `artifacts/evaluation/evaluation.json` with accuracy, macro-F1, per-class precision, recall and F1, confusion matrices, and overlapping error slices. It also exports `predictions.csv` and `errors.csv` with the source text, gold label, tags, and predictions. Corpus tags are lexical heuristics. The possible code-switch slice uses Urdu function words and a small English cue list, so its coverage is incomplete and includes loanwords. Challenge tags are provided with each example. On slices with missing classes, macro-F1 assigns zero to unsupported classes, so the error count and accuracy are easier to compare.

See [the benchmark report](REPORT.md) for results and examples.

## Independent annotation

The 75 items (45 UCI rows and 30 challenge examples) were labeled blind by two separate AI passes, and the result is stored in `artifacts/annotation/agreement.json` with `"annotators": "ai"`: 94.7% agreement, Cohen's kappa 0.92. Because both passes come from the same model, this is not equivalent to two people, and the dashboard says so. To add a human pair, give each person one command, ideally on separate computers or at separate times, and keep their output in a different folder so the AI labels are not overwritten:

```powershell
& $Python -m sentiment annotate a --completed artifacts/annotation/human      # person A
& $Python -m sentiment annotate b --completed artifacts/annotation/human      # person B
& $Python -m sentiment agreement artifacts/annotation/human/annotator-a.csv artifacts/annotation/human/annotator-b.csv --out artifacts/annotation/agreement-human.json
```

Each command opens a small local page (default port 8001, use `--port` to change it) that shows one message at a time with Positive, Neutral and Negative buttons (keys 1, 2, 3), plus Back and Skip. It saves after every click, resumes at the first unlabeled item, and sends only the item IDs and text, never the reference labels. Add `--host 0.0.0.0` to open it from a phone on the same Wi-Fi. Labeling in a spreadsheet also works: fill the `label` column of the sheets in `artifacts/annotation/round-1/`.

With no arguments, `agreement` reads the default files in `artifacts/annotation/completed/` (add `--annotators ai` to tag AI labels). It reports percent agreement, Cohen's kappa, label-pair counts, disagreement IDs, and each person's agreement with the UCI source labels, and writes `artifacts/annotation/agreement.json`. The dashboard then shows the aggregate result. Discuss disagreements only after computing agreement, and do not open the Performance page before labeling. Start a new round with `annotation-sample --include-challenge --out <new folder>`; the repository already contains the blank round-one sheets.

- **Positive**. The writer expresses approval, satisfaction, praise, or a favorable outcome.
- **Negative**. The writer expresses criticism, dissatisfaction, or an unfavorable outcome.
- **Neutral**. The writer gives a fact, asks a question without implied judgment, or presents equally strong opposing views.

Label the overall stance toward the item under discussion. For mixed views, choose the dominant stance if one is clear. Treat sarcasm according to the intended sentiment when the text gives enough evidence. 

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover tests
```

The tests cover normalization, the lexicon, metrics, agreement, silver-corpus cleaning, the exported Spark model (including agreement with Spark's own saved predictions), stream message handling, the streaming batch logic, the bootstrap and McNemar statistics, and the annotation server. They need no Spark, Java or Kafka.

## Running Spark without a local Java install

With Docker running, this executes the full benchmark in a container and writes the results into `artifacts/evaluation/`:

```powershell
docker run --rm -v "${PWD}:/app" -w /app python:3.10-slim bash -c "apt-get update -qq && apt-get install -y -qq default-jre-headless && pip install -q -r requirements.txt && python -m sentiment download && python -m sentiment evaluate"
```

The first run needs the model checkpoint in `artifacts/hf/hub` or network access to fetch it.

## Spark streaming job and scale test

With the broker and topics from [Live Kafka demo](#live-kafka-demo) running and Java 17 or 21 installed, start the Spark job. The first start downloads the Spark Kafka connector.

```powershell
& $Python -m sentiment kafka stream --methods lexicon spark
```

It writes `artifacts/lake/` (Parquet tables and `summary.json`), sends predictions to `roman-urdu-predictions`, and the dashboard's Real-time page shows its throughput. Add `transformer` to `--methods` to include XLM-R, which is much slower on a CPU. In another terminal, replay real comments at full speed:

```powershell
& $Python -m sentiment kafka load --count 20000
```

`docker compose up --build` runs Kafka, the topic setup, the streaming job and the dashboard together. It was run once on one laptop: all services started, the topics were created, the dashboard API on port 8000 returned all four methods, and events published to Kafka were scored and written to the Parquet lake. The `kafka worker` and `kafka watch` commands are not compose services, so run them yourself when you want the predictions topic. The numbers from one run are in [REPORT.md](REPORT.md#streaming-pipeline-and-scale-test).

## Live Kafka demo

Start the local broker and create the three topics.

```powershell
docker compose up -d kafka
& $Python -m sentiment kafka init
```

Run these in separate terminals using the same Python environment.

```powershell
# Terminal 1
.\.venv\Scripts\python.exe -m sentiment kafka worker

# Terminal 2
.\.venv\Scripts\python.exe -m sentiment kafka watch

# Terminal 3
.\.venv\Scripts\python.exe -m sentiment kafka publish "Picture quality achi nahi hai."
```

Omit the text argument to publish one event per line from stdin. The worker reads `roman-urdu-text`, predicts with the lexicon (add `--model transformer` after `worker` to use XLM-R) and emits JSON to `roman-urdu-predictions`. The default watcher displays available predictions before following new ones. Invalid messages go to `roman-urdu-invalid`. The worker commits input offsets after the output is acknowledged, so a restart can replay an event with the same ID. Use `--broker HOST:PORT` immediately after `kafka` to point commands at another broker. Use `docker compose down` to stop the local demo.
