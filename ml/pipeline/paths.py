"""Locations of the ML project's folders, so no file depends on the working directory.

ml/
  pipeline/    shared code: landmark extraction, evaluation, dataset building
  inference/   prediction used by the server (predict.py, worker.py)
  notebooks/   training and comparison notebooks
  data/        asl_dataset/ images and the CSV files built from them
  models/      trained models and the MediaPipe model asset
  results/     metrics of each model and cached test landmarks
"""
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ML_DIR / "data"
DATASET_DIR = DATA_DIR / "asl_dataset"
MODELS_DIR = ML_DIR / "models"
RESULTS_DIR = ML_DIR / "results"
