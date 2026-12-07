"""Shared command-line arguments for the training scripts.

This module provides the common argument parser used by the training scripts (e.g. rf.py, svm.py).
It defines the options for the data files, the model target file, parallelism, the selection metric,
the shared grid parameters (character n-gram length, class weights), loading parameters from a previous search,
refitting, calibration, caching and reproducibility. The individual scripts extend this parser with their
model-specific options.
"""
import argparse
from __functions__ import (positive_int, class_weight_arg, ngram_max)


def get_train_parser(description: str, mode: str) -> argparse.ArgumentParser:
    """Creates the common argument parser for training a model.

    This function sets up the options shared by all training scripts. The mode is used to derive the default
    model file (models/<mode>_pfwb.joblib) and the default cache directory (cache/<mode>).

    Args:
        description (str): The description of the training script (currently not passed to the parser).
        mode (str): The short name of the model type (e.g. 'rf', 'svm'), used in default paths.

    Returns:
        argparse.ArgumentParser: The argument parser with the common training options.
    """
    p =argparse.ArgumentParser(description=description)
    p.add_argument("--train", default="data/pfwb/data_pfwb_train.txt", help="Training data file")
    p.add_argument("--val", default="data/pfwb/data_pfwb_val.txt", help="Validation data file")
    p.add_argument("--test", default="data/pfwb/data_pfwb_test.txt", help="Test data file")
    p.add_argument("--model", default="models/%s_pfwb.joblib" % mode, help="Target file for the model")
    p.add_argument("--n-jobs", type=int, default=-1, help="Cores for the One-vs-Rest subproblems (-1 = all, -2 = all except one)")
    p.add_argument("--metric", choices=("top1", "top3", "top5", "top10", "f1_macro"), default="f1_macro", help="Selection metric for the search (tie: Top-1)")
    p.add_argument("--char-ngram-max", type=ngram_max, nargs="+", default=[4, 5], help="Grid: maximale Länge der Zeichen-n-Gramme")
    p.add_argument(
        "--class-weight", type=class_weight_arg, nargs="+", default=[None, "balanced"],
        help="Class weights for the search (None = no weighting, balanced = inverse frequency)")
    p.add_argument("--params-from", metavar="DATEI.metrics.json", help="Load best parameters from a previous search (instead of searching)")
    p.add_argument("--refit-train-val", action="store_true", help="Refit model on training + validation data (instead of only training data) for final evaluation on test data")
    p.add_argument("--oof-calibration", action="store_true", help="5-fold OOF calibration (requires --refit-train-val); default: fast validation calibration")
    p.add_argument("--cache-dir", default="cache/%s" % mode, help="Directory for caching preprocessed data")
    p.add_argument("--no-cache", action="store_true", help="Don't use cached values; recalculated everything")
    p.add_argument("--random-state", type=int, default=1984, help="Random seed for reproducibility")
    p.add_argument("--top-k", type=int, choices=(1, 3, 5, 10), default=3, help="Top-K for calibration")

    return p
