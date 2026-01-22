# SN-CAR (Runnable Skeleton)

This package contains a runnable PyTorch implementation of the SN-CAR code framework:
- training: `python -m src.main_train --config configs/default.json`
- evaluation: `python -m src.main_eval --config configs/default.json --split valid`
- analysis export: `python -m src.main_analyze --config configs/default.json --split valid --export_path runs/debug.jsonl --limit 20`

## Data format (JSONL)
Each line is a JSON object with at least:
- `id`: string
- `tokens`: list[int] (pre-tokenized ids)
- `label`: int (0..C-1)
Optional:
- `meta`: dict (for Amazon deceptive evaluation, include `meta.is_deceptive`: bool)

## Notes
- This project assumes tokens are already integer ids. Tokenization scripts are not included.
- Set `dataset.vocab_size` to be >= max token id + 1.
