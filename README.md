# Image framing and footprint pooling for building damage classification

Research code and selected aggregate results for the study of image framing and footprint pooling in post-earthquake building damage classification. This is a private preparation repository.

## Contents

- `code/models`, `code/src`, `code/scripts`: model, training, evaluation and study scripts, derived from the research workspace.
- `code/scripts/grsl_2026`: paired spatial controls and fixed-width retraining experiments.
- `results/`: selected aggregate tables for the manuscript, including fixed-width results and spatial bootstrap summaries.

## Reproduction status

The code is a research snapshot, not yet a self-contained reproducibility package. Some scripts use `/path/to/project` and `/path/to/python` placeholders that must be configured; several depend on historical outputs, data, and checkpoints not included here. The scripts can write to output paths; inspect and configure them before running. No end-to-end reproduction has been verified in this repository.

Imagery, labels, building-level data and trained model weights are not included. Obtain data from the relevant providers under their terms; publication and redistribution of derived datasets and checkpoints remain to be verified.

## Environment

The original experiments used Python 3.11 and a conda environment with PyTorch, rasterio, numpy, pandas, scikit-learn, OpenCV and related dependencies. A portable locked environment has not yet been validated.

## License

No license has yet been selected. All rights reserved until the authors choose a license.
