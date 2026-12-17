# VAP turn-taking variants (core + overlays)
**Work in progress:** This repository is under active development. The current version is not final, and updates will be added progressively

This repository contains multiple variants of a Voice Activity Projection (VAP)-style turn-taking model.

## Structure
- `core/`: baseline implementation (Original VAP).
- `variants/`: per-variant overrides. Each variant folder contains only the files that differ from `core/`.

## Running a variant (overlay mechanism)
Run the baseline:
  PYTHONPATH=core python core/train/train.py

Run a variant (example: NOCROSS):
  PYTHONPATH=variants/NOCROSS:core python core/train.py

Available variants:
- NOATT
- NOCROSS
- SAVAD
- VAD
- TEXT_SPEECH 

## Data
No Switchboard/OHIO raw data is included in this repository.

## Acknowledgements

This work is based on the original **Voice Activity Projection (VAP)** model.

- Original paper: *Multilingual Turn-taking Prediction Using Voice Activity Projection*
- Original repository: https://github.com/inokoj/VAP-Realtime/tree/main

The code in this repository reuses and adapts parts of the original implementation.
It has been modified to support multimodal inputs (e.g. text), simplified
architectures, and multiple ablation variants for research purposes.
