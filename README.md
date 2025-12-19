# VAP turn-taking variants (core + overlays)

This repository contains multiple variants of a Voice Activity Projection (VAP)-style turn-taking model.

## Structure
- `core/`: baseline implementation (NOATT).
- `variants/`: per-variant overrides. Each variant folder contains only the files that differ from `core/`.

## Running a variant (overlay mechanism)
Run the baseline:
  PYTHONPATH=core python core/train.py

Run a variant (example: NOCROSS):
  PYTHONPATH=variants/NOCROSS:core python core/train.py

Available variants:
- NOCROSS
- SAVAD
- VAD

## Data
No Switchboard/OHIO raw data is included in this repository. Dataset preparation is handled by scripts in the codebase.
