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
