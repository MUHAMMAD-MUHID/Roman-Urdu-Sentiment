# Roman Urdu Sentiment

This MVP classifies Roman Urdu and Urdu–English text as positive, neutral, or negative. It includes a reproducible benchmark, a blind annotation workflow, and a live Kafka pipeline. The command-line interface works without a browser.

## Demo dashboard

From the project folder, start the local UI with the installed virtual environment.

```powershell
.\.venv\Scripts\python.exe -m sentiment serve
```

Open [the local dashboard](http://127.0.0.1:8000). The Playground runs the lexicon or multilingual XLM-R and shows spelling changes. The Benchmarks view reads the saved evaluation of all three models, lets you filter challenge examples, and offers the annotation sheets. The Live Stream view publishes real messages to Kafka and displays predictions as the worker sends them back.

Run the setup and worker commands in [Live Kafka demo](#live-kafka-demo) before publishing from the browser. The Playground and Benchmarks views work with Kafka offline. Use `--port 8080` to select a different local port. If the benchmark or annotation exports are missing, generate them using the corresponding commands below.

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

Use `py -3.10 -m sentiment evaluate --models lexicon` for a benchmark without third-party Python dependencies. Use `--train-per-label 1000` to reduce Spark training time or `--test-per-label 20` to check the full pipeline on a smaller sample. Keep the default benchmark settings when reproducing the project results.

## Dataset and models

- The public UCI Roman Urdu Data Set supplies labeled comments and reviews, including examples with English words alongside Roman Urdu. Attribution goes to Zareen Sharf (2017), DOI 10.24432/C58325, licensed CC BY 4.0. [Dataset and license](https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set)
- The 30 labeled examples in [data/challenge.jsonl](data/challenge.jsonl) were written for this MVP. They form a separate evaluation set with manually assigned tags for negation, contrast, sarcasm, spelling variants, implicit sentiment, and mixed polarity.
- The classical models normalize Unicode and common spelling aliases, such as `nhi → nahi` and `bht → bohat`. The corpus loader fixes a source label typo, groups duplicates by normalized text before splitting, discards conflicting duplicate groups, and excludes exact normalized overlaps with the challenge set.
- The extended lexicon adds Roman Urdu sentiment words and phrases to a small English seed list. It handles local negation, intensifiers, and contrast cues.
- Spark MLlib trains multinomial logistic regression on hashed unigram and bigram TF-IDF. IDF and classifier parameters are fitted only on the training set.
- The Cardiff NLP multilingual XLM-R sentiment checkpoint runs without fine-tuning through a pinned quantized ONNX export. It uses the model card's input conventions for URLs and mentions and reads the first 128 tokens. The default local model cache is `artifacts/hf/hub`. Results measure transfer to this corpus because the model card lists no Roman Urdu sentiment fine-tuning set. [Model card](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment) · [ONNX export](https://huggingface.co/onnx-community/twitter-xlm-roberta-base-sentiment-ONNX)

## Benchmark and error analysis

The default test set has 100 corpus records per class, drawn with seed 42. All selected models see the same held-out records and challenge examples. The balanced test set makes per-class comparison straightforward. Accuracy on a naturally distributed stream may differ.

The CLI writes `artifacts/evaluation/evaluation.json` with accuracy, macro-F1, per-class precision, recall and F1, confusion matrices, and overlapping error slices. It also exports `predictions.csv` and `errors.csv` with the source text, gold label, tags, and predictions. Corpus tags are lexical heuristics. The possible code-switch slice uses Urdu function words and a small English cue list, so its coverage is incomplete and includes loanwords. Challenge tags are provided with each example. On slices with missing classes, macro-F1 assigns zero to unsupported classes, so the error count and accuracy are easier to compare.

See [the benchmark report](REPORT.md) for results and examples.

## Independent annotation

```powershell
& $Python -m sentiment annotation-sample --include-challenge --out artifacts/annotation/round-1
& $Python -m sentiment agreement artifacts/annotation/round-1/annotator-a.csv artifacts/annotation/round-1/annotator-b.csv --out artifacts/annotation/agreement.json
```

This workspace already has the round-one sheets. Run the first command when setting up a fresh copy. Give one sheet to each Roman Urdu reader. Each reader fills the label column independently and leaves IDs and text as supplied. Run the second command once both sheets are complete. It reports percent agreement, Cohen's kappa, label-pair counts, and disagreement IDs. Discuss disagreements only after computing agreement.

- **Positive**. The writer expresses approval, satisfaction, praise, or a favorable outcome.
- **Negative**. The writer expresses criticism, dissatisfaction, or an unfavorable outcome.
- **Neutral**. The writer gives a fact, asks a question without implied judgment, or presents equally strong opposing views.

Label the overall stance toward the item under discussion. For mixed views, choose the dominant stance if one is clear. Treat sarcasm according to the intended sentiment when the text gives enough evidence. The 75-item sample includes 45 UCI rows and 30 challenge examples. Human agreement is pending two completed sheets.

## Live Kafka demo

Start the local broker and create the three topics.

```powershell
docker compose up -d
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

Omit the text argument to publish one event per line from stdin. The worker reads `roman-urdu-text`, predicts with the lexicon and emits JSON to `roman-urdu-predictions`. The default watcher displays available predictions before following new ones. Invalid messages go to `roman-urdu-invalid`. The worker commits input offsets after the output is acknowledged, so a restart can replay an event with the same ID. Use `--broker HOST:PORT` immediately after `kafka` to point commands at another broker. Use `docker compose down` to stop the local demo.
