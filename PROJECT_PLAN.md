# Roman Urdu Sentiment Lab

## Project charter

Roman Urdu Sentiment Lab is a local application and research project that classifies Roman Urdu and mixed Urdu–English reviews as positive, neutral, or negative. It studies how spelling variation, English code-switching, and context affect sentiment predictions. The project uses a public corpus, a separate mixed-language challenge set, independent human labels, and a reproducible comparison of three models. The classroom demo follows a review from its original wording through prediction and then shows a fresh review going through Kafka.

**Research question.** How do an extended lexicon, a Spark MLlib TF-IDF classifier, and a pretrained multilingual model perform on Roman Urdu corpus comments and mixed-language challenge examples? Which language patterns lead to errors, and where do human readers disagree?

**Deliverables.** A working local dashboard, a reproducible benchmark with raw predictions and error analysis, two completed annotation sheets with an agreement report, and a live Kafka demonstration.

## Assignment requirements and evidence

| Teacher’s requirement | Current evidence | What we will show at submission |
| --- | --- | --- |
| Find Roman Urdu and mixed Urdu–English reviews or posts | The public UCI corpus and 30 project-authored mixed-language challenge examples are available. | Show the corpus citation, example texts, and separate counts for the corpus and challenge set. |
| Clean inconsistent spellings | The pipeline handles Unicode, aliases, duplicate groups, and conflicting source labels. | Show original text, the normalized form, and the specific spelling changes. Document which preprocessing each model uses. |
| Use at least two annotators and report agreement | Two blind sheets exist, with 75 items each and no completed labels. | Two Roman Urdu readers label independently. Report percent agreement, Cohen’s kappa, disagreement counts, and examples. Compare each reader with UCI source labels on the 45 sampled UCI rows. |
| Extend a lexicon | The benchmark includes stages for English seed words, Roman Urdu terms, and training-derived terms. | Show the contribution of each stage and explain a negation example. Have a Roman Urdu reader review the training-derived terms. |
| Compare TF-IDF with MLlib and a pretrained multilingual model alongside the lexicon | Spark MLlib logistic regression and pretrained XLM-R run alongside the lexicon in the benchmark. | Compare all three on the same held-out examples using accuracy and macro-F1. Report UCI and challenge scores separately with sample sizes. |
| Do detailed error analysis | Confusion matrices, error slices, and selected challenge cases are available. | Add a structured review of UCI errors. Show actual rows with source labels, model predictions, and explanations. |
| Process a live stream through Kafka | The worker passed earlier local smoke checks. Browser demo verification is pending. | Publish fresh text in the browser and follow its event ID to a prediction. Demonstrate multiple new messages and retain evidence from the rehearsal. |

See [REPORT.md](REPORT.md) for measurements and [README.md](README.md) for commands.

## Dashboard design

Keep the dashboard name and build on its existing indigo and violet theme. Use deep indigo for page headers, white for reading panels, and violet for controls and selection. Pair green, amber, and rose with written sentiment labels. Give Roman Urdu review text the largest type inside each example so the audience can read it from a projector. At narrow widths, stack the input above the result and keep small tables scrollable within their panels.

| Screen | What the audience can do | What to build on top of the current dashboard |
| --- | --- | --- |
| Playground | Paste a review or choose spelling, negation, and mixed-language examples. | Add a before-and-after spelling trace and a same-text comparison for the two models already served live. For the lexicon, expose matched words and negation only if the trace comes from the scoring rules. Show Spark in saved benchmark cases. |
| Benchmarks | Switch between UCI and challenge sets and compare the three models. | Show sample size, accuracy and macro-F1 together. Add a confusion matrix with actual labels down the rows and predicted labels across the columns. Show dataset preparation and annotation status here. |
| Error analysis within Benchmarks | Filter cases by language pattern and inspect all three predictions beside the reference label. | Add reviewed UCI examples alongside the existing challenge examples. Show a short human explanation and flag suspected source-label issues without changing the benchmark reference. |
| Live Stream | Publish fresh messages and see their returned predictions. | Highlight the newly submitted event by ID. Distinguish broker connectivity, publish acknowledgement, waiting for a prediction, and a returned classification. Keep the latest event readable on a projector. |

### Signature interaction

**Flip a phrase.** Offer a pair such as “Picture quality achi hai” and “Picture quality achi nahi hai.” The viewer switches between the two, sees **nahi** highlighted, and compares the predictions under identical conditions. Include a spelling pair such as “Delivery bht fast thi” and “Delivery bohat fast thi” to contrast a wording change that should preserve sentiment with negation that can reverse it. Show what the models actually return, including disagreements. Use fresh demo fixtures for this interaction and keep the benchmark frozen.

### Data flow

```mermaid
flowchart LR
    A["UCI corpus"] --> B["Clean and split"]
    B --> C["Training data for Spark and lexicon"]
    B --> D["Held-out UCI test"]
    E["Mixed-language challenge"] --> F["Compare three models"]
    C --> F
    D --> F
    F --> G["Metrics and error review"]
    H["Blind sheets from the evaluation sets"] --> I["Two independent readers"]
    I --> J["Agreement report"]
    K["Fresh browser input"] --> L["Kafka input topic"]
    L --> M["Prediction worker"]
    M --> N["Kafka predictions topic"]
    N --> O["Dashboard feed"]
```

## Build order and acceptance checks

1. **Start human annotation now.** Give each reader a separate copy of their assigned sheet and the README guidelines. Have them avoid opening benchmark examples, source labels, or each other’s sheet while labeling. Once both files are returned, check all 75 IDs and allowed labels, run the agreement command, and add the results to the report. Keep the original independent decisions when discussing disagreements.
2. **Finish the evaluation while the readers work.** Keep the current split and model settings for a reproducible baseline. For manual UCI error review, sample up to 30 distinct misclassified rows with a fixed seed, targeting 10 per source class. Read the original and normalized text beside the three predictions. Assign a primary cause per row, record ambiguous cases, and tally spelling, negation, mixed language, implicit tone, mixed sentiment, possible source-label issues, and other causes as applicable. Report the sample selection and denominators. A Roman Urdu reader can review the lexicon words using training examples. If that review changes the lexicon, keep the original benchmark and record a new version.
3. **Build the presentation features into the existing dashboard.** Reuse the Python API, existing HTML/CSS/JavaScript, saved evaluation artifacts, and Kafka worker. Build the phrase switch, benchmark matrix, and event tracking in that order. Keep the two blind annotation files private once they contain labels and expose only aggregate results and approved examples in the demo. Check keyboard access, narrow layouts, and visible loading, empty, and error states.
4. **Verify the normal demo path.** Run the unit tests and the documented container benchmark command. Open the dashboard in a browser and check the Playground, dataset toggle, error filters, and annotation panel. Start Kafka, submit three fresh messages, and match each submitted ID to a returned prediction. Verify the invalid-message topic from the CLI. Stop and restart the worker during rehearsal and check that a replay remains identifiable by event ID. Record which checks passed in the report.

The submission is ready once every row in the assignment table has evidence. Character n-gram and Spark hyperparameter experiments can follow if time remains. Use a training-derived validation split for those experiments.

## Five-minute classroom demo

| Time | Show | Explain |
| --- | --- | --- |
| 0:00–0:55 | Playground spelling and negation pairs | Roman Urdu spelling varies. Cleaning can merge spelling variants, while the word *nahi* changes meaning. |
| 0:55–1:40 | Dataset preparation and agreement | Show the two evaluation sets and how two people labeled the same blind sample. Present the measured agreement once complete. |
| 1:40–2:40 | UCI and challenge benchmarks | The current benchmark puts Spark first on UCI macro-F1 and XLM-R first on the authored challenge. Explain that the challenge has 30 items and that macro-F1 gives each class equal weight. |
| 2:40–3:35 | One reviewed UCI error and one challenge error | Compare reference and predicted labels. Explain why a human reading of the wording can add evidence beyond the score. |
| 3:35–5:00 | Live Kafka feed | Type a new review or use one suggested by the teacher. Publish it, follow its ID to the result, then send another message while the worker is running. |

Before presenting, start the broker, create topics, start the worker and dashboard, and check the browser on the projector. Keep the CLI watcher open and the saved smoke-test artifact available as a clearly labeled record of an earlier run if the live setup fails.
