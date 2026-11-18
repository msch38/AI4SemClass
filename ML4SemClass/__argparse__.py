import argparse
from __functions__ import (positive_int, class_weight_arg, ngram_max)


def get_train_parser(description: str, mode: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="")
    p.add_argument("--train", default="data/pfwb/data_pfwb_train.txt", help="Training data file")
    p.add_argument("--val", default="data/pfwb/data_pfwb_val.txt", help="Validation data file")
    p.add_argument("--test", default="data/pfwb/data_pfwb_test.txt", help="Test data file")
    p.add_argument("--model", default="models/%s_pfwb.joblib" % mode, help="Target file for the model")
    p.add_argument("--n-jobs", type=int, default=-1, help="Cores for the One-vs-Rest subproblems, only with --scheme ovr (-1 = all, -2 = all except one)")
    p.add_argument("--metric", choices=("top1", "top3", "top5", "top10", "f1_macro"), default="f1_macro", help="Selection metric for the search (tie: Top-1)")
    p.add_argument("--char-ngram-max", type=ngram_max, nargs="+", default=[4, 5], help="Grid: maximale Länge der Zeichen-n-Gramme")
    p.add_argument(
        "--class-weight", type=class_weight_arg, nargs="+", default=[None, "balanced"],
        help="Class weights for the search (None = no weighting, balanced = inverse frequency)")
    p.add_argument("--params-from", metavar="DATEI.metrics.json", help="Load best parameters from a previous search (instead of searching)")
    p.add_argument("--refit-train-val", action="store_true", help="Refit model on training + validation data (instead of only training data) for final evaluation on test data")
    p.add_argument("--cache-dir", default="cache/%s" % mode, help="Directory for caching preprocessed data")
    p.add_argument("--no-cache", action="store_true", help="Don't use cached values; recalculated everything")
    p.add_argument("--random-state", type=int, default=1984, help="Random seed for reproducibility")

    return p

# def get_predict_parser(p, mode: str) -> argparse.ArgumentParser:
#     p.add_argument("--model", type=str, default="", help="Trained model")
#     src = p.add_mutually_exclusive_group()
#     src.add_argument("--text", nargs="+", help="One or more terms")
#     src.add_argument("--input", help="File with one term per line")
#     p.add_argument("--evaluate", action="store_true", help="Check results against second column in --input")
#     p.add_argument("--evaluate-file", type=str, default="", help="Check results against file")
#     p.add_argument("--top-k", type=positive_int, default=5, help="Number of suggestions")
#     p.add_argument("--output", help="Save suggestions as CSV (separator ';')")
#
#     return p
