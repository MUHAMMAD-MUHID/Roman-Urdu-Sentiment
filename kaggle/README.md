# GPU fine-tuning on Kaggle

`finetune_xlmr.py` fine-tunes the multilingual XLM-R sentiment model (`cardiffnlp/twitter-xlm-roberta-base-sentiment`)
on Roman Urdu text, on a free Kaggle T4. Two runs share one UCI dev set (5% of the UCI training rows) that picks the
best epoch. The test sets are never used for training or epoch choice.

| Run | Training data | Epochs |
| --- | --- | --- |
| `gold` | UCI training rows (18,123) | 4 |
| `gold_silver` | UCI plus the silver corpus (100,144) | 2 |

Each run is exported to a dynamically quantized INT8 ONNX file (279 MB) that the dashboard serves.

## Reproduce

Needs the Kaggle CLI signed in (`pip install kaggle`; token in `~/.kaggle/access_token`).

```powershell
python -m sentiment export-training-data                      # writes artifacts/gpu/data (same splits as `evaluate`)
cd artifacts/gpu/data
kaggle datasets create -p .                                   # private dataset: ahmedraza2009/roman-urdu-sentiment-splits
cd ../../../kaggle
kaggle kernels push -p . --accelerator NvidiaTeslaT4          # about 40 minutes
kaggle kernels status ahmedraza2009/roman-urdu-xlm-r-finetune
kaggle kernels output ahmedraza2009/roman-urdu-xlm-r-finetune -p ../artifacts/gpu/kaggle-output
```

Use your own Kaggle username in `kernel-metadata.json` and in the dataset id. Then copy
`gold/{config.json,tokenizer.json,model_quantized.onnx}` to `artifacts/models/xlmr-finetuned/` and the `gold_silver`
files to `artifacts/models/xlmr-finetuned-silver/`, copy `results.json` to `artifacts/gpu/results/`, and rebuild the
benchmark without rerunning Spark:

```powershell
python -m sentiment evaluate --models lexicon finetuned --silver --reuse artifacts/evaluation/predictions.csv --gpu-results artifacts/gpu/results
python -m sentiment stats
```

The ONNX files are not committed (279 MB each). `artifacts/gpu/results/` holds the training log, the Kaggle-side
predictions and `results.json`.

## Second experiment: staged training and XLM-R large

`improve/improve_xlmr.py` asks whether more careful training can beat the first two models. It uses the same CSV
splits and the same 953-row UCI dev set (same seed), so the numbers are comparable. The dev set picks the best epoch
and the winner. The test sets are scored once per run and never used for training or selection.

| Run | Model | Schedule |
| --- | --- | --- |
| `base_staged` | `cardiffnlp/twitter-xlm-roberta-base-sentiment`, batch 32 | silver 1 epoch at 2e-5, then UCI 3 epochs at 1e-5 |
| `large_staged` | `xlm-roberta-large`, batch 16 | silver 1 epoch at 1e-5, then UCI 3 epochs at 1e-5 |

The idea behind "silver first, then UCI" is that the first mixed run is 82% silver text, and the silver corpus labels
neutral differently from UCI. Finishing on UCI alone should match the UCI test set better.

Accuracy before quantization (PyTorch, from `artifacts/gpu/results/improve/results.json`):

| Model | UCI | Silver | Challenge |
| --- | --- | --- | --- |
| First run, UCI only | 65.3% | 69.5% | 73.3% |
| First run, UCI + silver | 66.7% | 82.5% | 86.7% |
| `base_staged` | 65.3% | 75.8% | 76.7% |
| `large_staged` | **72.3%** | 75.7% | 80.0% |
| Average of the two new runs | 71.7% | 77.1% | 80.0% |

What it showed: staging did nothing for the base model on UCI (65.3%, the same as before) and cost accuracy on
silver. The larger model gained about 6 points on UCI, but 80% on UCI was not reached. Quantizing the large model to
INT8 (562 MB) costs a few points, and the benchmark reports the quantized numbers. Only one seed was run.

```powershell
cd kaggle/improve
kaggle kernels push -p . --accelerator NvidiaTeslaT4          # about 1.5 hours
kaggle kernels output ahmedraza2009/roman-urdu-xlm-r-improve -p ../../artifacts/gpu/kaggle-improve
```

The large run leaves about 170 small tensor files next to its ONNX model (leftovers of the float export). Only
`config.json`, `tokenizer.json` and `model_quantized.onnx` are needed; copy them to
`artifacts/models/xlmr-finetuned-large/`. The model is not committed.

## Third experiment: Daraz reviews, more epochs, XLM-R large and MuRIL large

`scale/scale_xlmr.py` adds the Daraz code-mixed product reviews (about 16,100 rows, see `sentiment/daraz.py`), trains
longer, and runs two large models, `xlm-roberta-large` and `google/muril-large-cased`. Stage 1 is one epoch on silver
plus Daraz; stage 2 is four epochs on UCI plus a class-balanced 6,799-row slice of Daraz. The epoch and the winner come
from two dev sets (UCI and Daraz); the four test sets are scored once.

Accuracy before quantization (PyTorch, from `artifacts/gpu/results/scale/results.json`):

| Model | UCI | Silver | Daraz | Challenge |
| --- | --- | --- | --- | --- |
| `xlmr_large` | 71.7% | 76.1% | 86.3% | 83.3% |
| `muril_large` | 71.7% | 76.1% | 88.0% | 80.0% |
| Average of the two | **75.0%** | 76.9% | 87.3% | 83.3% |

What it showed: more data and more epochs did not lift either model above the earlier large model's 72.3% on UCI, and
averaging the two (+2.7 points, p = 0.29) is within the noise of a 300-comment test. The INT8 export of MuRIL collapsed
to predicting almost only neutral, so only its PyTorch scores are valid. Details and limits are in
[REPORT.md](../REPORT.md#third-round-more-data-more-epochs-two-large-models).

```powershell
python -m sentiment export-training-data                      # now also writes the Daraz splits (needs data/raw/daraz.csv)
cd artifacts/gpu/data
kaggle datasets version -p . -m "add Daraz splits"
cd ../../../kaggle/scale
kaggle kernels push -p . --accelerator NvidiaTeslaT4          # two runs of about 75-80 minutes of training each
kaggle kernels output ahmedraza2009/roman-urdu-xlm-r-scale -p ../../artifacts/gpu/kaggle-scale
```

Copy `results.json`, `probs.npz` and the two `predictions_*.csv` files to `artifacts/gpu/results/scale/`. The ONNX files
(about 500 MB each) are not committed. The Daraz file has no stated license, so it stays in `data/raw/`.
