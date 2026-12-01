"""Shared helper functions for all methods (RF, XGBoost, SVM, LogReg, NN).
This module provides the common building blocks used by the training and inference scripts: argparse value checks,
logging setup, reading of training and inference data, TF-IDF feature construction, evaluation metrics (top-k accuracy,
macro F1), temperature and isotonic calibration (on validation data or out-of-fold), calibration and threshold reports,
saving and loading of models, top-k prediction and output, and model-independent evaluation with confusion matrices.
"""
from __future__ import annotations

import csv
import json
import logging
import re
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from argparse import ArgumentTypeError
from pathlib import Path
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay, classification_report
from sklearn.pipeline import FeatureUnion
from sklearn.isotonic import IsotonicRegression

log = logging.getLogger(__name__)
VALID_MODES, CURRENT_MODE = ["lr", "nn", "svm", "rf", "xgb"], None
TOP_K = (1, 3, 5, 10)
SEPARATORS = " \t;"
# Meaning, at least one separator, subject group number as the last number of the line
LINE_RE = re.compile(r"^(?P<text>.*?)[\s;,|]+(?P<label>\d+)[\s;,|]*$")
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
FEATURE_DEFAULTS = {
    "char_ngram_min": 2,
    "word_ngram_max": 2,
    "min_df": 2,
    "analyzer": "char_wb"
}


def set_mode(mode: str) -> None:
    """Sets the current mode for the application, validating against a list of valid modes.
    
    Args:
        mode (str): The mode to set, which must be one of the valid modes.

    Raises:
        ValueError: If the mode is not one of VALID_MODES.
    """
    global CURRENT_MODE
    if mode in VALID_MODES:
        CURRENT_MODE = mode
    else:
        raise ValueError(f"Mode '{mode}' is invalid. Valid modes are: {VALID_MODES}")


def positive_int(value: str) -> int:
    """Check that the value is a positive integer
    
    Args:
        value (str): the value to check
    Returns:
        int: the checked value
    Raises:
        ArgumentTypeError: if the value is not a positive integer
    """
    n = int(value)
    if n < 1:
        raise ArgumentTypeError("muss >= 1 sein")
    return n


def positive_float(value: str) -> float:
    """Check that the value is a positive float
    
    Args:
        value (str): the value to check
    Returns:
        float: the checked value
    Raises:
        ArgumentTypeError: if the value is not a positive float
    """
    x = float(value)
    if x <= 0:
        raise ArgumentTypeError("muss > 0 sein")
    return x


def ngram_max(value: str) -> int:
    """Check that the value is an integer >= 2
    
    Args:
        value (str): the value to check
    Returns:
        int: the checked value
    Raises:
        ArgumentTypeError: if the value is not an integer >= 2
    """
    n = int(value)
    if n < 2:
        raise ArgumentTypeError("muss >= 2 sein")
    return n


def class_weight_arg(value: str) -> str | None:
    """Check that the value is a valid class weight argument for the current mode
    
    Args:
        value (str): the value to check
    Returns:
        str | None: the checked value, or None if the value is "none" 
    Raises:
        ArgumentTypeError: if the value is not a valid class weight argument
    """
    value = value.lower()
    if value == "none":
        return None
    if (CURRENT_MODE != "rf" and value == "balanced") or (CURRENT_MODE == "rf" and value in ('balanced', 'balanced_subsample')):
        return value
    error_msg = "valid class weight argument(s): none, balanced"
    raise ArgumentTypeError(error_msg if CURRENT_MODE != "rf" else error_msg + ", balanced_subsample")


def setup_logging(level: int = logging.INFO) -> None:
    """Sets up logging configuration with the specified logging level and format.
    
    Args:
        level (int): The logging level to set. Default is logging.INFO.
    """
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")


def resolve_n_jobs(n_jobs: int) -> int:
    """Resolve the number of jobs to use for parallel processing.

    Args:
        n_jobs (int): The number of jobs to use. If n_jobs is 0, a ValueError is raised. If n_jobs is negative, it will be interpreted as the number of CPUs to leave free.

    Returns:
        int: The resolved number of jobs to use for parallel processing.

    Raises:
        ValueError: If n_jobs is 0.
    """

    if n_jobs == 0:
        raise ValueError("n_jobs darf nicht 0 sein.")
    return n_jobs if n_jobs > 0 else max(1, joblib.cpu_count() + 1 + n_jobs)


def read_data(path: str | Path) -> tuple[list[str], list[str], dict[str, str]]:
    """Reads a data file and returns texts, labels, and a mapping of labels to names.

    Args:   
        path (str | Path): The path to the data file.   

    Returns:
        tuple[list[str], list[str], dict[str, str]]: A tuple containing a list of texts, a list of labels, and a dictionary mapping labels to names.

    Raises:
        ValueError: If no valid entries are found in the data file.   
    """
    texts, labels, names = [], [], {}
    # utf-8-sig: UTF-8, a possible BOM at the start of the file is removed
    with open(path, encoding="utf-8-sig") as f:
        for no, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            m = LINE_RE.match(line)
            text = m.group("text").strip(SEPARATORS) if m else ""
            if not text:
                log.warning("%s, line %d invalid, skipped: %r", path, no, line)
                continue
            label = m.group("label")
            texts.append(text)
            labels.append(label)
            names.setdefault(label, text)
    if not texts:
        raise ValueError(f"No valid entries in {path}")
    log.info("%s: %d entries, %d label groups", path, len(texts), len(names))
    return texts, labels, names


def warn_unseen_labels(train_labels: list[str], labels: list[str], split: str) -> None:
    """Warns if label groups from validation/test are missing in the training data.

    Args:
        train_labels (list[str]): The list of labels from the training data.    
        labels (list[str]): The list of labels from the validation/test data.
        split (str): The name of the data split (e.g., "validation" or "test") for logging purposes.
    """
    known = set(train_labels)
    unseen = [lab for lab in labels if lab not in known]
    if unseen:
        log.warning(
            "%s: %d of %d examples (%d label groups) missing in training – "
            "maximal achievable Accuracy: %.2f %%", split, len(unseen), len(labels),
            len(set(unseen)), 100 * (1 - len(unseen) / len(labels))
        )


def read_input_lines(path: str | Path, delimiter: str | None = "\t", return_column_no: int = 0) -> list[str]:
    """Reads an input file for inference, returning a list of non-empty lines.

    Args:
        path (str | Path): The path to the input file.
        delimiter (str, optional): The delimiter to use when reading the input file. Defaults to "\t".
        return_column_no (int, optional): The column number to return. Defaults to 0.
    Returns:
        list[str]: A list of non-empty lines from the input file.
    """
    with open(path, encoding="utf-8-sig") as f:
        if delimiter is not None:
            return [line.strip().split(delimiter)[return_column_no].strip() for line in f if line.strip()]
        else:
            return [line.strip() for line in f if line.strip()]


def parent_label(label: str) -> str | None:
    """ Returns the parent label of a given label by replacing the last non-zero digit with zero. If the resulting parent label is empty after stripping zeros, None is returned.

    Args:
        label (str): The input label for which to find the parent label.
    
    Returns:
        str | None: The parent label if it exists, otherwise None.
    """
    digits = list(label)
    for i in range(len(digits) - 1, -1, -1):
        if digits[i] != "0":
            digits[i] = "0"
            parent = "".join(digits)
            return parent if parent.strip("0") else None
    return None


#
# def hierarchy_path(label: str) -> str:
#
#     """Path of subject group numbers, e.g. '4000 > 4200 > 4240'."""
#     chain = []
#     node = label
#     while node:
#         chain.append(node)
#         node = parent_label(node)
#     return " > ".join(reversed(chain))


def build_features(char_ngram_max: int, char_ngram_min: int = 2, word_ngram_max: int = 2, min_df: int = 2, analyzer: str = "char_wb") -> FeatureUnion:
    """Builds a feature union of TF-IDF vectorizers for character n-grams and word n-grams.
    
    Args:
        char_ngram_max (int): The maximum length of character n-grams to consider.
        char_ngram_min (int): The minimum length of character n-grams to consider. Default is 2.
        word_ngram_max (int): The maximum length of word n-grams to consider. Default is 2.
        min_df (int): The minimum document frequency for character n-grams. Default is 2.
        analyzer (str): The analyzer to use for character n-grams. Default is "char_wb".

    Returns:
        FeatureUnion: A feature union of TF-IDF vectorizers for character n-grams and word n-grams.
    """

    return FeatureUnion([
        ("char", TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=(char_ngram_min, char_ngram_max),
            min_df=min_df,
            lowercase=True,
            sublinear_tf=True)
         ),
        ("word", TfidfVectorizer(
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, word_ngram_max),
            lowercase=True,
            sublinear_tf=True)
         ),
    ])


def canonical_csr(X):
    """Canonicalizes a sparse matrix by converting it to Compressed Sparse Row format and summing duplicate entries.

    Args:
        X (scipy.sparse.spmatrix): The input sparse matrix to canonicalize.

    Returns:
        scipy.sparse.spmatrix: The canonicalized sparse matrix.
    """

    X = X.tocsr()
    X.sum_duplicates()
    return X


def feature_params(params: dict) -> dict:
    """Returns a dictionary of feature parameters, using defaults for any missing keys.
    
    Args:
        params (dict): A dictionary of parameters, which may include 'char_ngram_max', 'char_ngram_min', 'word_ngram_max', 'min_df', and 'analyzer'.    

    Returns:
        dict: A dictionary containing the feature parameters, with defaults applied for any missing keys.
    """

    return {
        "char_ngram_max": params["char_ngram_max"],
        **{k: params.get(k, v) for k, v in FEATURE_DEFAULTS.items()}
    }


def _classes(model, classes=None) -> np.ndarray:
    """Returns the classes of a model as a NumPy array, using the model's classes_ attribute if no classes are provided.
    
    Args:
        model: The model from which to retrieve the classes.
        classes (optional): An optional array of classes. If provided, this will be used instead of the model's classes_ attribute.
        
    Returns:
        np.ndarray: The classes of the model as a NumPy array.
    """
    return np.asarray(model.classes_ if classes is None else classes)


def _scores(model, X) -> tuple[np.ndarray, bool]:
    """Returns the scores of a model for the given input data X, along with a boolean indicating whether the scores are probabilities.

    Args:
        model: The model from which to retrieve the scores.
        X: The input data for which to retrieve the scores.
    Returns:
        tuple[np.ndarray, bool]: A tuple containing the scores as a NumPy array and a boolean indicating whether the scores are probabilities (True) or decision function values (False).
    """

    if hasattr(model, "predict_proba"):
        return model.predict_proba(X), True
    s = np.asarray(model.decision_function(X), dtype=float)
    if s.ndim == 1:
        s = np.column_stack([np.zeros_like(s), s])
    return s, False


def _logits(model, X) -> np.ndarray:
    """Returns the logits of a model for the given input data X, applying log to probabilities if necessary.

    Args:
        model: The model from which to retrieve the logits.
        X: The input data for which to retrieve the logits.
    Returns:
        np.ndarray: The logits of the model as a NumPy array.
    """
    s, is_proba = _scores(model, X)
    return np.log(np.clip(s, 1e-12, None)) if is_proba else s


def compute_metrics(model, X, y, classes=None) -> dict:
    """Computes evaluation metrics for a model on the given input data X and true labels y.
    
    Args:
        model: The model to evaluate.
        X: The input data for which to compute metrics.
        y: The true labels for the input data.
        classes (optional): An optional array of classes. If provided, this will be used instead of the model's classes_ attribute.
    Returns:
        dict: A dictionary containing the computed metrics, including the number of samples, top-k accuracy for k in TOP_K, and macro F1 score.
    """
    scores, _ = _scores(model, X)
    classes = _classes(model, classes)
    y = np.asarray(y)
    top = np.argsort(-scores, axis=1)[:, :max(TOP_K)]
    hits = classes[top] == y[:, None]
    metrics = {"n": int(len(y))}
    for k in TOP_K:
        metrics[f"top{k}"] = float(hits[:, :k].any(axis=1).mean())
    metrics["f1_macro"] = float(f1_score(y, classes[top[:, 0]], labels=np.unique(y), average="macro", zero_division=0))
    return metrics


def format_metrics(results: dict[str, dict]) -> str:
    """Formats the computed metrics into a human-readable string representation.
    
    Args:
        results (dict[str, dict]): A dictionary containing the computed metrics for each dataset, where the keys are dataset names and the values are dictionaries of metrics.
    Returns:
        str: A formatted string representation of the computed metrics, including the dataset name, number of samples, top-k accuracy for k in TOP_K, and macro F1 score.
    """
    header = (
        f"{'Datensatz':<36}{'N':>8}{'Top-1':>9}{'Top-3':>9}"
        f"{'Top-5':>9}{'Top-10':>9}{'F1-Macro':>10}"
    )
    lines = [header, "-" * len(header)]
    for name, m in results.items():
        lines.append(
            f"{name:<36}{m['n']:>8}{m['top1']:>9.4f}{m['top3']:>9.4f}"
            f"{m['top5']:>9.4f}{m['top10']:>9.4f}{m['f1_macro']:>10.4f}"
        )
    return "\n".join(lines)


def fit_temperature(model, X, y, classes=None) -> float:
    """Fits a temperature scaling parameter to calibrate the model's output probabilities.
    
    Args:
        model: The model for which to fit the temperature scaling parameter.
        X: The input data for which to compute logits.
        y: The true labels for the input data.
        classes (optional): An optional array of classes. If provided, this will be used instead of the model's classes_ attribute.
    Returns:
        float: The fitted temperature scaling parameter.
    """
    classes = _classes(model, classes)
    index = {c: i for i, c in enumerate(classes)}
    y = np.asarray(y)
    mask = np.array([lab in index for lab in y])
    if not mask.any():
        log.warning("No validation examples with known label groups – T = 1.0")
        return 1.0
    logits = _logits(model, X)[mask]
    target = np.array([index[lab] for lab in y[mask]])
    rows = np.arange(len(target))

    def nll(log_t: float) -> float:
        """Computes the mean negative log-likelihood of the true classes for a given log temperature.

        Args:
            log_t (float): The natural logarithm of the temperature.

        Returns:
            float: The mean negative log-likelihood.
        """
        return -log_softmax(logits / np.exp(log_t), axis=1)[rows, target].mean()

    res = minimize_scalar(nll, bounds=(np.log(1e-3), np.log(1e3)), method="bounded")

    return float(np.exp(res.x))


def fit_temperature_oof(fit_fold, texts, labels, seed: int, n_splits: int = 5):
    """Fit a common temperature using out-of-fold predictions on training + validation (never test).

    The examples are split into n_splits stratified folds (per class, shuffled with the given seed). Classes with
    only one example (singletons) are not assigned to any fold, so they remain in every training fold and are excluded
    from calibration. For each fold a model is trained via fit_fold on the remaining examples and its logits on the
    held-out fold are collected. The temperature is then found by minimizing the negative log-likelihood over all
    out-of-fold logits.

    Args:
        fit_fold: A callable fit_fold(texts, labels, seed, what) that trains and returns a model for one fold.
        texts: The input texts (indexable by position).
        labels: The labels of the input texts.
        seed (int): The random seed for fold assignment; seed + fold number is passed to fit_fold.
        n_splits (int): The number of folds. Default is 5.

    Returns:
        tuple: A tuple (temperature, n_calibration, n_excluded, logits, targets) with the fitted temperature (float),
            the number of out-of-fold examples used, the number of excluded singleton examples, the stacked
            out-of-fold logits (np.ndarray) and the corresponding target class indices (np.ndarray).

    Raises:
        ValueError: If there are fewer than two classes or folds, if a fold is empty, if a fold model is missing
            classes, or if the out-of-fold scores are invalid.
        RuntimeError: If the temperature optimization fails.
    """
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2 or n_splits < 2:
        raise ValueError("OOF calibration requires at least two classes and two folds.")
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_splits)]
    excluded = 0
    for cls, count in zip(classes, counts):
        indices = np.flatnonzero(labels == cls)
        if count == 1:
            excluded += 1  # Singletons remain in every training fold so no class is missing.
            continue
        rng.shuffle(indices)
        start = min(range(n_splits), key=lambda i: len(folds[i]))
        for i, index in enumerate(indices):
            folds[(start + i) % n_splits].append(int(index))
    if any(not fold for fold in folds):
        raise ValueError(f"Not enough examples of repeated classes for {n_splits}-fold calibration.")
    if excluded:
        log.warning("OOF calibration: %d singleton examples excluded from calibration (kept in training).", excluded)

    class_index = {cls: i for i, cls in enumerate(classes)}
    logits_by_fold, targets_by_fold = [], []
    for fold_number, heldout in enumerate(folds, 1):
        heldout = np.asarray(heldout, dtype=int)
        mask = np.ones(len(labels), dtype=bool)
        mask[heldout] = False
        train_idx = np.flatnonzero(mask)
        fold_model = fit_fold([texts[i] for i in train_idx], labels[train_idx].tolist(), seed + fold_number,
                              f"OOF fold {fold_number}/{n_splits}")
        if not np.array_equal(_classes(fold_model), classes):
            raise ValueError("A calibration fold is missing classes; class probabilities cannot be aligned.")
        logits = np.asarray(_logits(fold_model, [texts[i] for i in heldout]), dtype=np.float64)
        if logits.shape != (len(heldout), len(classes)) or not np.isfinite(logits).all():
            raise ValueError("Invalid out-of-fold class scores.")
        logits_by_fold.append(logits)
        targets_by_fold.append(np.array([class_index[label] for label in labels[heldout]], dtype=int))
        log.info("OOF calibration fold %d/%d: %d training, %d held-out", fold_number, n_splits,
                 len(train_idx), len(heldout))
        del fold_model

    logits = np.vstack(logits_by_fold)
    targets = np.concatenate(targets_by_fold)
    def nll(log_t: float) -> float:
        """Computes the mean negative log-likelihood of the out-of-fold targets for a given log temperature.

        Args:
            log_t (float): The natural logarithm of the temperature.

        Returns:
            float: The mean negative log-likelihood.
        """
        return -log_softmax(logits / np.exp(log_t), axis=1)[np.arange(len(targets)), targets].mean()

    result = minimize_scalar(nll, bounds=(np.log(1e-3), np.log(1e3)), method="bounded")
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError("OOF temperature optimization failed.")
    temperature = float(np.exp(result.x))
    log.info("OOF temperature T=%.6f from %d examples (%d singletons excluded)",
             temperature, len(targets), excluded)
    return temperature, len(targets), excluded, logits, targets


def fit_multiclass_isotonic(logits, targets, temperature: float, seed: int = 1984) -> IsotonicRegression:
    """Fit one shared monotone map to the class probabilities; normalization happens at inference.

    The logits are temperature-scaled and converted to probabilities. Every (example, class) probability is used as
    an input with target 1 for the true class and 0 otherwise. If the probability matrix has more than 2,000,000
    entries, the true-class probability plus a random sample of negative classes per row is used instead, with
    sample weights that preserve the total weight of all negative classes.

    Args:
        logits: The logits of the calibration examples (n_samples x n_classes).
        targets: The true class indices of the calibration examples.
        temperature (float): The temperature scaling parameter to apply to the logits.
        seed (int): The random seed for sampling negative classes. Default is 1984.

    Returns:
        IsotonicRegression: The fitted isotonic regression.

    Raises:
        ValueError: If the number of targets does not match the number of examples or a target index is out of range.
    """
    probs = softmax(np.asarray(logits, dtype=np.float64) / temperature, axis=1)
    targets = np.asarray(targets, dtype=int)
    n_samples, n_classes = probs.shape
    if len(targets) != n_samples or np.any((targets < 0) | (targets >= n_classes)):
        raise ValueError("Invalid labels for multiclass calibration.")
    isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    if probs.size <= 2_000_000:
        correct = np.zeros(probs.shape, dtype=np.float32)
        correct[np.arange(n_samples), targets] = 1.0
        return isotonic.fit(probs.ravel(), correct.ravel())

    # Preserve the weight of all negative classes when sampling large probability matrices.
    negatives_per_row = max(1, min(n_classes - 1, 2_000_000 // n_samples - 1))
    rng = np.random.default_rng(seed)
    negative_idx = rng.integers(0, n_classes - 1, size=(n_samples, negatives_per_row))
    negative_idx += negative_idx >= targets[:, None]
    x = np.concatenate([probs[np.arange(n_samples), targets],
                        probs[np.arange(n_samples)[:, None], negative_idx].ravel()])
    y = np.concatenate([np.ones(n_samples), np.zeros(n_samples * negatives_per_row)])
    weights = np.concatenate([np.ones(n_samples), np.full(n_samples * negatives_per_row,
                                                           (n_classes - 1) / negatives_per_row)])
    return isotonic.fit(x, y, sample_weight=weights)


def multiclass_probabilities(model, X, temperature: float, isotonic=None) -> np.ndarray:
    """Use one normalized probability distribution for class confidence and every top-k confidence.

    The logits are temperature-scaled and converted to probabilities via softmax. If an isotonic calibrator is
    given, it is applied to every class probability and each row is renormalized to sum to 1.

    Args:
        model: The model from which to retrieve the logits.
        X: The input data.
        temperature (float): The temperature scaling parameter to apply to the logits.
        isotonic (optional): A shared multiclass IsotonicRegression calibrator, or None.

    Returns:
        np.ndarray: The (calibrated) class probabilities, one row per input.

    Raises:
        ValueError: If isotonic is a dict (old per-top-k calibrators), which is incompatible.
    """
    probs = softmax(_logits(model, X) / temperature, axis=1)
    if isotonic is None:
        return probs
    if isinstance(isotonic, dict):
        raise ValueError("Old top-k isotonic calibrators are incompatible with shared multiclass calibration.")
    adjusted = isotonic.predict(probs.ravel()).reshape(probs.shape) + 1e-12 * probs
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def fit_isotonic(model, X, y, temperature: float, classes=None, top_k: int = 1) -> IsotonicRegression:
    """Calibrates the hit probability for the top-k event on data not used for training.

    The summed temperature-scaled probability of the top-k classes is used as confidence, and the target is whether
    the true label is among the top-k classes.

    Args:
        model: The model for which to fit the calibrator.
        X: The input data.
        y: The true labels for the input data.
        temperature (float): The temperature scaling parameter to apply to the logits.
        classes (optional): An optional array of classes. If provided, this will be used instead of the model's classes_ attribute.
        top_k (int): The number of top classes that form the top-k event. Default is 1.

    Returns:
        IsotonicRegression: The fitted isotonic regression mapping top-k confidence to hit probability.
    """
    classes = _classes(model, classes)
    probs = softmax(_logits(model, X) / temperature, axis=1)
    top = np.argsort(-probs, axis=1)[:, :top_k]
    confidence = np.take_along_axis(probs, top, axis=1).sum(axis=1)
    correct = (classes[top] == np.asarray(y)[:, None]).any(axis=1).astype(float)
    return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(confidence, correct)

def calibration_report(model, X, y, temperature: float, classes=None, isotonic=None, top_k:int = 1) -> dict:
    """Computes a calibration report for a model, including expected calibration error (ECE) and confidence bins. 
    
    Args:
        model: The model for which to compute the calibration report.
        X: The input data for which to compute logits.
        y: The true labels for the input data.
        temperature (float): The temperature scaling parameter to apply to the logits.
        classes (optional): An optional array of classes. If provided, this will be used instead of the model's classes_ attribute.
        isotonic (optional): An optional shared multiclass isotonic calibrator applied after temperature scaling.
        top_k (int): The number of top classes whose summed probability is used as confidence. Default is 1.
    Returns:
        dict: A dictionary containing the calibration report, including the temperature, whether isotonic calibration was used, number of samples, expected calibration error (ECE), and confidence bins.
    """
    classes = _classes(model, classes)
    probs = multiclass_probabilities(model, X, temperature, isotonic)
    if top_k == 1:
        top = probs.argmax(axis=1)
        conf = probs[np.arange(len(top)), top]
        correct = classes[top] == np.asarray(y)
    else:
        top = np.argsort(-probs, axis=1)[:, :top_k]
        conf = np.take_along_axis(probs, top, axis=1).sum(axis=1)
        correct = (classes[top] == np.asarray(y)[:, None]).any(axis=1)
    bins = np.minimum((conf * 10).astype(int), 9)
    rows, ece = [], 0.0
    for b in range(10):
        m = bins == b
        n = int(m.sum())
        avg_conf = float(conf[m].mean()) if n else None
        acc = float(correct[m].mean()) if n else None
        if n:
            ece += n / len(conf) * abs(acc - avg_conf)
        rows.append({"area": f"{b * 10}-{(b + 1) * 10} %", "count": n, "confidence": avg_conf, "accuracy": acc})

    return {
        "temperature": float(temperature),
        "isotonic": isotonic is not None,
        "n": int(len(conf)),
        "ece": float(ece),
        "bins": rows
    }


def format_calibration(report: dict) -> str:
    """Formats the calibration report into a human-readable string representation.
    
    Args:
        report (dict): A dictionary containing the calibration report, including the temperature, number of samples, expected calibration error (ECE), and confidence bins.
    Returns:
        str: A formatted string representation of the calibration report.
    """

    def pct(v):
        """Formats a fraction as a percentage with two decimals.

        Args:
            v (float | None): The fraction to format.

        Returns:
            str: The formatted percentage, or "-" if v is None.
        """
        return "-" if v is None else f"{100 * v:.2f} %"

    method = "T + isoton" if report.get("isotonic") else "only T"
    lines = [
        f"Calibration  {method} (T = {report['temperature']:.4f}, N = {report['n']}, "
        f"ECE = {report['ece']:.4f})",
        f"{'Area':<12}{'Count':>8}{'Avg Confidence':>18}{'Accuracy':>14}"
    ]

    lines.append("-" * len(lines[1]))
    for r in report["bins"]:
        lines.append(
            f"{r['area']:<12}{r['count']:>8}{pct(r['confidence']):>18}"
            f"{pct(r['accuracy']):>14}"
        )
    return "\n".join(lines)


def threshold_table(model, X, y, temperature: float, classes=None, isotonic=None) -> dict:
    """Computes a threshold table for a model, including confidence and margin thresholds.
    
    Args:
        model: The model for which to compute the threshold table.
        X: The input data.
        y: The true labels.
        temperature: The temperature for scaling the logits.
        classes: The class labels.
        isotonic (optional): An optional shared multiclass isotonic calibrator applied after temperature scaling.

    Returns:
        dict: A dictionary containing the threshold table with confidence and margin thresholds.
    """
    classes = _classes(model, classes)
    probs = multiclass_probabilities(model, X, temperature, isotonic)
    top2 = np.partition(probs, [-2, -1], axis=1)[:, -2:]
    conf, margin = top2[:, 1], top2[:, 1] - top2[:, 0]
    correct = classes[probs.argmax(axis=1)] == np.asarray(y)

    def rows(values):
        """Computes the share of accepted examples and their accuracy for every threshold in THRESHOLDS.

        Args:
            values (np.ndarray): The per-example values (confidence or margin) to compare against the thresholds.

        Returns:
            list[dict]: One dictionary per threshold with the threshold, number accepted, accepted share and accuracy.
        """
        out = []
        for t in THRESHOLDS:
            accepted = values >= t
            n = int(accepted.sum())
            out.append({
                "threshold": t,
                "accepted": n,
                "part": n / len(values),
                "accuracy": float(correct[accepted].mean()) if n else None
            })
        return out

    return {
        "temperature": float(temperature), "n": int(len(conf)),
        "accuracy_overall": float(correct.mean()),
        "confidence": rows(conf), "margin": rows(margin)
    }


def format_thresholds(report: dict, title: str) -> str:
    """Formats the threshold report into a human-readable string representation.
    
    Args:
        report (dict): A dictionary containing the threshold report, including the temperature, number of samples, overall accuracy, and confidence and margin thresholds.
        title (str): The title to display at the top of the formatted report.
    Returns:
        str: A formatted string representation of the threshold report.
    """

    def pct(v):
        """Formats a fraction as a percentage with one decimal.

        Args:
            v (float | None): The fraction to format.

        Returns:
            str: The formatted percentage, or "-" if v is None.
        """
        return "-" if v is None else f"{100 * v:.1f} %"

    lines = [
        f"{title} (N = {report['n']}, Accuracy without threshold: "
        f"{pct(report['accuracy_overall'])})",
        f"{'':>10}{'Top-1 Confidence >= Threshold':^36}{'Margin Place 1-2 >= Threshold':^36}",
        f"{'Threshold':>10}{'Accepted':>18}{'of which correct':>18}"
        f"{'Accepted':>18}{'of which correct':>18}"
    ]

    lines.append("-" * len(lines[2]))
    for c, a in zip(report["confidence"], report["margin"]):
        lines.append(
            f"{c['threshold']:>10.2f}{pct(c['part']):>18}{pct(c['accuracy']):>18}"
            f"{pct(a['part']):>18}{pct(a['accuracy']):>18}"
        )
    return "\n".join(lines)


def _json_default(obj):
    """Default JSON serializer for objects not serializable by default json code.
    
    Args:
        obj: The object to serialize.
    Returns:
        The serialized object.
    """
    if isinstance(obj, np.generic):
        return obj.item()
    return str(obj)


def save_model(path: str | Path, model, classes, group_names: dict, temperature: float, metadata: dict, isotonic=None) -> Path:
    """Saves the model, classes, group names, temperature, and metadata to a file using joblib and JSON.
    
    Args:
        path (str | Path): The path to save the model file.
        model: The trained model to save.
        classes: The classes associated with the model.
        group_names (dict): A dictionary mapping group IDs to group names.
        temperature (float): The temperature parameter for the model.
        metadata (dict): Additional metadata to save.
        isotonic (optional): An optional isotonic calibrator to save with the model.
    Returns:
        Path: The path to the saved metrics file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "classes": list(classes),
        "group_names": group_names,
        "temperature": float(temperature),
        "isotonic": isotonic,
        "metadata": metadata
    }, path, compress=3)

    json_path = path.with_suffix(".metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False, default=_json_default)
    log.info("Modell gespeichert: %s (Metadaten: %s)", path, json_path)
    return json_path


def load_model(path: str | Path) -> dict:
    """Loads a model, classes, group names, temperature, and metadata from a file using joblib.
    
    Args:
        path (str | Path): The path to the model file.
    Returns:
        dict: A dictionary containing the loaded model and associated data.
    """
    bundle = joblib.load(path)
    bundle.setdefault("temperature", 1.0)  # older models without calibration
    bundle.setdefault("isotonic", None)  # older models without isotonic calibration
    return bundle


def load_best_params(json_path: str | Path) -> dict:
    """Loads the best parameters from a JSON file.
    
    Args:
        json_path (str | Path): The path to the JSON file.
    Returns:
        dict: A dictionary containing the best parameters.
    """
    with open(json_path, encoding="utf-8") as f:
        return json.load(f)["best_params"]


def predict_top_k(model, texts: list[str], top_k: int = 5, classes=None, temperature: float = 1.0,
                  return_cols: bool = False, isotonic=None) -> list[list[tuple[str, float]]]:
    """Predicts the top-k classes for a list of input texts using the provided model, applying temperature scaling to the logits.
    
    Args:
        model: The trained model to use for predictions.
        texts (list[str]): The input texts for which to make predictions.
        top_k (int): The number of top classes to return for each text.
        classes: The classes associated with the model.
        temperature (float): The temperature parameter for the model.
        return_cols (bool): Not used by this function. Default is False.
        isotonic (optional): An optional shared multiclass isotonic calibrator applied after temperature scaling.
    Returns:
        list[list[tuple[str, float]]]: A list of lists containing the top-k predicted classes and their probabilities.
    """
    classes = _classes(model, classes)
    probs = multiclass_probabilities(model, texts, temperature, isotonic)
    order = np.argsort(-probs, axis=1)[:, :min(top_k, probs.shape[1])]
    return [[(str(classes[i]), float(p[i])) for i in row] for p, row in zip(probs, order)]


def output_predictions(texts: list[str], results, path: str = None, aggregate_top_k: int | None = None) -> None:
    """Prints the predicted top-k classes and their probabilities for a list of input texts.

    Args:
        texts (list[str]): The input texts for which to make predictions.
        results: The predicted results.
        path: if set, the output will be saved to this path instead of printed
        aggregate_top_k: Aggregate top-k predictions across all in one column.

    Raises:
        ValueError: If aggregate_top_k is larger than the number of available predictions.
    """

    top_k = max((len(preds) for preds in results), default=0)
    if aggregate_top_k is not None and top_k < aggregate_top_k:
        raise ValueError(f"Mindestens {aggregate_top_k} Vorhersagen für die Aggregation erforderlich.")
    header = ["text"]
    for rank in range(1, top_k + 1):
        header.extend([f"top{rank}", f"confidence{rank}"])
    if aggregate_top_k is not None:
        header.extend([f"top{aggregate_top_k}_all", f"confidence{aggregate_top_k}_total"])

    rows = []
    for text, preds in zip(texts, results):
        row = [text]
        for label, probability in preds:
            row.extend([str(label), f"{probability:.6f}"])
        if aggregate_top_k is not None:
            labels = ";".join(str(label) for label, _ in preds[:aggregate_top_k])
            confidence = sum(probability for _, probability in preds[:aggregate_top_k])
            row.extend([labels, f"{confidence:.6f}"])
        rows.append(row)

    if path is not None:
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for row in rows:
                writer.writerow(row)
    else:
        print("\t".join(header))
        for row in rows:
            print("\t".join(row))


def evaluate_predictions(y_true, y_pred, labels, group_names, model_name, output_dir, ):
    """Model-independent evaluation.

    - Precision, recall, F1 and support per class
    - Confusion matrix (absolute and normalized)
    - Export as CSV and PNG

    Writes per_class_metrics.csv, confusion_matrix.csv, confusion_matrix_normalized.csv and confusion_matrix.png
    to output_dir and prints the per-class metrics.

    Args:
        y_true: The true labels.
        y_pred: The predicted labels.
        labels: All labels to include in the evaluation.
        group_names (dict): A mapping of labels to group names used for display.
        model_name (str): The name of the model for the output.
        output_dir (str | Path): The directory for the CSV and PNG files; created if missing.

    Returns:
        pd.DataFrame: The per-class metrics (label, name, precision, recall, f1, support).

    Raises:
        ValueError: If y_true contains labels that are not in labels.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = list(labels)
    class_names = [str(group_names.get(str(label), label)) for label in labels]

    # Prevent unknown test classes
    # from silently disappearing from the evaluation.
    unseen = set(y_true) - set(labels)
    if unseen:
        raise ValueError(f"Unbekannte Testklassen: {sorted(map(str, unseen))}")

    # 1. Per-class metrics
    precision, recall, f1, support = (precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0))

    per_class = pd.DataFrame({
        "label": labels,
        "name": class_names,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    })

    per_class.to_csv(output_dir / "per_class_metrics.csv", index=False, )

    print(f"\n=== Per-Class Evaluation: {model_name} ===")
    print(per_class.round(4).to_string(index=False))

    # 2. Confusion matrix (absolute values)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(output_dir / "confusion_matrix.csv")

    # 3. Normalized confusion matrix
    cm_norm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")

    pd.DataFrame(cm_norm, index=labels, columns=labels).to_csv(output_dir / "confusion_matrix_normalized.csv")

    # 4. Visualization
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(8, min(24, n * 0.7)), max(6, min(24, n * 0.7))))

    disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=class_names, )
    disp.plot(
        ax=ax,
        cmap="Blues",
        values_format=".2f",
        xticks_rotation=90,
        include_values=(n <= 20),
    )

    ax.set_title(f"Confusion Matrix – {model_name}")
    fig.tight_layout()

    fig.savefig(output_dir / "confusion_matrix.png", dpi=300, bbox_inches="tight", )
    plt.close(fig)

    return per_class


def evaluate_inference(y_true, predictions, classes=None, group_names=None, model_name="Modell", output_dir=None) -> dict:
    """Model-independent evaluation of already computed predictions.

    Computes top-k accuracy (k = 1, 3, 5, 10; None if not enough predictions per row), macro and weighted
    precision/recall/F1, prints them together with a classification report and, if output_dir is set, writes
    per-class metrics and confusion matrices via evaluate_predictions().

    Args:
        y_true: Actual subject groups (column 2 of the test file).
        predictions: Top-k predictions in the format of predict_top_k(), e.g.
            [
                [("7900", 0.85), ("7800", 0.10), ...],
                [("4200", 0.72), ("4300", 0.15), ...],
            ]
        classes (optional): All subject groups of the trained model.
        group_names (dict, optional): Optional mapping subject group -> name.
        model_name (str): Name of the model for the output. Default is "Modell".
        output_dir (str | Path, optional): Optional directory for CSV files and confusion matrix.

    Returns:
        dict: Dictionary with accuracy, top-k, precision, recall and F1.

    Raises:
        ValueError: If there is no test data, the number of labels and predictions differs, or a prediction is empty.
    """

    y_true = [str(label) for label in y_true]

    if not y_true:
        raise ValueError("Keine Testdaten vorhanden.")

    if len(y_true) != len(predictions):
        raise ValueError("Anzahl der Labels und Vorhersagen stimmt nicht überein.")

    if any(not row for row in predictions):
        raise ValueError("Mindestens eine Vorhersage ist leer.")

    # ------------------------------------------------ Top-1
    y_pred = [str(row[0][0]) for row in predictions]

    metrics = {"n": len(y_true)}

    # ------------------------------------------------ Top-k Accuracy
    n_classes = len(classes) if classes is not None else None

    for k in (1, 3, 5, 10):
        required = min(k, n_classes) if n_classes else k

        if all(len(row) >= required for row in predictions):
            correct = sum(true_label in [str(label) for label, _ in row[:k]] for true_label, row in zip(y_true, predictions))
            metrics[f"top{k}"] = correct / len(y_true)
        else:
            metrics[f"top{k}"] = None

    metrics["accuracy"] = metrics["top1"]

    # ------------------------------------------------ Precision / Recall / F1
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)

    metrics["precision_macro"] = float(precision)
    metrics["recall_macro"] = float(recall)
    metrics["f1_macro"] = float(f1)

    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    metrics["precision_weighted"] = float(precision)
    metrics["recall_weighted"] = float(recall)
    metrics["f1_weighted"] = float(f1)

    # ------------------------------------------------ Console output
    print(f"\n=== Evaluation: {model_name} ===")
    print(f"Anzahl Testdaten: {metrics['n']}")
    print(f"Accuracy:         {metrics['accuracy']:.4f}")

    for k in (3, 5, 10):
        value = metrics[f"top{k}"]
        formatted = f"{value:.4f}" if value is not None else "n/a"
        print(f"Top-{k} Accuracy:   {formatted}")

    print(f"\nPrecision Macro:  {metrics['precision_macro']:.4f}")
    print(f"Recall Macro:     {metrics['recall_macro']:.4f}")
    print(f"F1 Macro:         {metrics['f1_macro']:.4f}")

    print(f"\nPrecision Weighted: {metrics['precision_weighted']:.4f}")
    print(f"Recall Weighted:    {metrics['recall_weighted']:.4f}")
    print(f"F1 Weighted:        {metrics['f1_weighted']:.4f}")

    # ------------------------------------------------ Classification Report
    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred, digits=4, zero_division=0))

    # ------------------------------------------------ Confusion Matrix / CSV
    if output_dir is not None:
        all_labels = list(dict.fromkeys(([str(c) for c in classes] if classes is not None else []) + y_true + y_pred))

        evaluate_predictions(
            y_true=y_true,
            y_pred=y_pred,
            labels=all_labels,
            group_names=group_names or {},
            model_name=model_name,
            output_dir=output_dir,
        )

    return metrics

