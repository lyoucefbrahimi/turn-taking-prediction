# Probing — CPC Features / BERT Features 
**Work in progress:** This repository is under active development. The current version is not final, and updates will be added progressively

Extracts turn-taking features from dialogue using a pretrained CPC encoder for audio and a pretrained Bert encoder for text.

## Requirements

- Three CSV files (train / val / test) — same format as VAP ( info here : core/train/README.md), for text probing The input CSV must include an additional aligned_transcript column containing word-level speaker-aligned transcripts.

- A pretrained CPC checkpoint (core/asset/60k_epoch4-d0f474de.pt)
- We use bert-base-uncased, downloaded from Hugging Face, as the text encoder for extracting event-level BERT embeddings: https://huggingface.co/google-bert/bert-base-uncased


```bash
$ pip install -r Requirements.txt
```


## Usage

```bash
python extract_cpc_features.py \
  --data_train_path path/to/train.csv \
  --data_val_path path/to/validation.csv \
  --data_test_path path/to/test.csv \
  --SH_cpc_model_pt path/to/cpc_checkpoint.pt \
  --SH_context_limit_cpc_sec -1 \
  --SH_frame_hz 50 \
  --event_frame_hz 50 \
  --event_pool_context_time 2 \
  --balance_pred_shift_neg 1 \
  --output_dir path/to/output_dir \
  --data_batch_size 8 \
  --data_num_workers 4 \
  --devices 0 \
  --seed 0
```

```bash
python extract_bert_features.py \
    --data_train_path path/to/train.csv \
    --data_val_path path/to/validation.csv \
    --data_test_path path/to/test.csv \
    --event_frame_hz 50 \
    --event_pool_context_time 2 \
    --balance_pred_shift_neg 1 \
    --output_dir path/to/output_dir \
    --data_batch_size 8 \
    --data_num_workers 4 \
    --devices 0 \
    --seed 0
```

## Important Arguments

- `--data_train_path`: CSV used to extract train features.
- `--data_val_path`: CSV used to extract validation features.
- `--data_test_path`: CSV used to extract test features.
- `--SH_cpc_model_pt`: path to the pretrained CPC checkpoint. This should be set explicitly.
- `--event_frame_hz`: frame rate used by the event extractor, usually `50`.
- `--event_pool_context_time`: amount of history before each event used for pooling CPC features, in seconds.
  - Example: `0.5`, `1`, `2`, `3`
- `--balance_pred_shift_neg`:
  - `0`: use natural `pred_hold` negatives.
  - `1`: use balanced `pred_shift_neg` negatives. 


## Outputs

The output directory will contain:

```text
features_train.npz
features_val.npz
features_test.npz
manifest.json
```

Each `features_*.npz` file contains:

- `X`: event-level CPC feature matrix, shape `(num_events, feature_dim)`.
- `y`: event labels, where `1` is positive shift and `0` is negative.
- `start`: event start frame.
- `end`: event end frame.
- `speaker`: event speaker id.
- `sample_index`: row index of the source CSV sample.

`manifest.json` stores the run configuration and split statistics.
