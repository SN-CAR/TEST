
# Sharpening the Noise: A Conflict-Aware Reasoning Framework for Robust User Intent Prediction (SN-CAR)

This repository contains the reference PyTorch implementation used in the SN-CAR experiments.

The codebase is designed to support training, evaluation, and post-hoc analysis of conflict-aware intent prediction models, following the experimental setup described in the paper.

## Running the code

### Training

Model training can be started with:

```bash
python -m src.main_train --config configs/default.json
```

Training artifacts (checkpoints, metrics, and resolved configuration files) will be saved under the directory specified by `out_dir` in the configuration file.

### Evaluation

After training, the model can be evaluated on a specific split (e.g., validation or test) using:

```bash
python -m src.main_eval --config configs/default.json --split valid
```

By default, the best checkpoint saved during training is used for evaluation.

### Analysis and case studies

To export intermediate variables for analysis or qualitative inspection (e.g., predictor weights, support/challenge interactions, or consensus scores), run:

```bash 
python -m src.main_analyze \
  --config configs/default.json \
  --split valid \
  --export_path runs/debug.jsonl \
  --limit 20
```

The output is written in JSONL format, with one entry per sample, and can be directly used for plotting or case study analysis.

## Data format

Datasets are expected to be stored in JSONL format, where each line corresponds to a single interaction sequence.

Each sample should contain the following required fields:

* `id` (string): a unique identifier for the sample
* `tokens` (list of integers): a pre-tokenized input sequence
* `label` (integer): the ground-truth intent label in the range `[0, C-1]`

An optional `meta` field may be included to store auxiliary information.
For Amazon experiments, the boolean flag `meta.is_deceptive` is used to indicate deceptive last-action cases during evaluation.

Example schemas for supported datasets can be found under the `data/` directory.

## Notes

* This codebase assumes that input tokens are already mapped to integer ids. Tokenization and vocabulary construction are handled externally and are not included here.
* Ensure that `dataset.vocab_size` in the configuration file is larger than the maximum token id appearing in the data.
* For stable training behavior, it is recommended to start with frozen predictors when pretrained checkpoints are available.



