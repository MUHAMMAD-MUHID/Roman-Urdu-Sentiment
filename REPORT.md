# Roman Urdu sentiment benchmark

## Project status and handoff

Last updated 7 December 2026. Read this section before continuing the work.

### Requirements

| Requirement | Status | Where |
| --- | --- | --- |
| Find Roman Urdu and mixed Urdu–English text | Done | UCI corpus plus `data/challenge.jsonl` |
| Clean inconsistent spellings | Done, with a small alias list | `sentiment/text.py`, `sentiment/dataset.py` |
| Label a sample with at least two annotators and report agreement | **Not done** | Blank sheets in `artifacts/annotation/round-1/` |
| Extended lexicon | Done | `sentiment/lexicon.py` |
| TF-IDF with an MLlib classifier | Done, hyperparameters not tuned | `sentiment/modeling.py` |
| Pre-trained multilingual model | Done, not fine-tuned | `sentiment/modeling.py` |
| Compare accuracy and F1 | Done | [Model comparison](#model-comparison) |
| Detailed error analysis | Metrics, slices, challenge examples, and a structured 30-case UCI review | [Where the models struggled](#where-the-models-struggled) |
| Live stream through Kafka | Done | `sentiment/stream.py`, [Live stream check](#live-stream-check) |

### What was checked on 4 December 2026

- The 10 unit tests passed on Windows and in a Linux container.
- All three models ran on the full test and challenge sets in a `python:3.10-slim` container with Java 21. Spark and XLM-R scores matched the previous report. Lexicon scores changed because its vocabulary was extended.
- A local Kafka broker passed messages through the worker with the lexicon and with XLM-R.
- Not checked: the one-line Docker command in the README. The verification run used the same base image but reused an existing PySpark install. The dashboard was not opened in a browser.

### Next steps, in order

1. **Two people label the sheets.** Each fills `label` in one of `annotator-a.csv` or `annotator-b.csv` with `positive`, `neutral` or `negative`, following the guidelines in the README. Before and during labeling they must not open `data/` or `artifacts/evaluation/`, which contain the gold labels.
2. Save the completed copies in `artifacts/annotation/completed/` and run the agreement command in the README.
3. Add percent agreement, Cohen's kappa and the disagreements to [Annotation agreement](#annotation-agreement). Also compare each annotator with the source labels on the 45 UCI rows.
4. Have a Roman Urdu reader review the corpus-derived words in `sentiment/lexicon.py`. An AI assistant picked them.

Optional improvements: tune Spark on a validation split taken from the training data, try character n-grams for spelling variation, fine-tune the multilingual model, and add more spelling aliases. New aliases change duplicate grouping and therefore the test split, so every number would need to be regenerated.

Do not fill the annotation sheets with generated labels and report the result as human agreement. Do not choose lexicon words or settings from the test or challenge examples.

### Verification on 7 December 2026

- All 10 unit tests passed. A fresh Windows benchmark reproduced the saved evaluation JSON byte for byte. The prediction and error exports matched apart from line endings inside two source comments.
- The dashboard API returned live lexicon and XLM-R results for both phrase pairs, and served the 30 reviewed UCI rows. Browser visual verification is pending because the browser connection was unavailable.
- The agreement workflow was checked with temporary test data. The two real sheets still have 75 blank labels each.

## Data

The evaluation used 300 held-out comments from the UCI Roman Urdu Data Set and a separate 30-item challenge set of Urdu–English examples written for this project. Both sets are balanced across three labels. The UCI archive contained 20,229 rows. Cleaning corrected one mistyped label and excluded 167 unusable rows, 532 repeat rows, and 154 rows from groups with contradictory labels. The remaining 19,376 rows yielded 19,076 training records and 300 test records. [UCI Roman Urdu Data Set](https://doi.org/10.24432/C58325)

## Model comparison

| Model | UCI accuracy | UCI macro-F1 | Challenge accuracy | Challenge macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Extended lexicon | 44.7% | 0.387 | 66.7% | 0.651 |
| Spark MLlib TF-IDF + logistic regression | 53.7% | 0.531 | 30.0% | 0.296 |
| Multilingual XLM-R, quantized ONNX | 47.7% | 0.463 | 80.0% | 0.801 |

Macro-F1 gives each label equal weight. A classifier that predicts neutral on every item would reach 33.3% accuracy and 0.167 macro-F1 on either split. Spark performed best on the held-out UCI comments. XLM-R performed best on the authored challenge.

Full results are in `artifacts/evaluation/`.

## Extending the lexicon

The lexicon was built in three steps. The matching rules for negation, intensifiers and contrast stayed the same.

| Vocabulary | UCI accuracy | UCI macro-F1 | Challenge accuracy | Challenge macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| English seed words | 34.7% | 0.201 | 50.0% | 0.446 |
| Plus hand-written Roman Urdu words | 35.7% | 0.231 | 66.7% | 0.654 |
| Plus words picked from the training split | 44.7% | 0.387 | 66.7% | 0.651 |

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

## Live stream check

A local Apache Kafka broker received three messages, once for a lexicon worker and once for an XLM-R worker: “Delivery bht fast thi.”, “Picture quality achi nahi hai.” and “Meeting 3 baje hai.” Both workers returned positive, negative and neutral in that order, and each output kept its original event ID. A malformed message in each run went to the invalid-message topic. The recorded events are in `artifacts/kafka-smoke.json`.

## Annotation agreement

Not yet measured. The 75-item blind sheets (45 UCI rows and 30 challenge examples) are in `artifacts/annotation/round-1/`. No agreement figure is reported until two people have labeled them independently.

## Limitations

- The UCI test set is balanced by design, so accuracy on a natural stream may differ.
- The source labels have not been independently checked.
- The 30 challenge items were written for this project, and their tags and labels were assigned at authoring time.
- Slices with fewer than about 10 items support no general claim.
