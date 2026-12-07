"""XGBoost (GPU automatically, otherwise CPU): assign terms to subject groups (Sachgruppen) – training and inference.
This script implements a command-line interface for training a gradient-boosted tree model (XGBoost) that assigns terms
to subject groups. The pipeline consists of a TF-IDF feature extractor followed by an XGBClassifier with a softmax objective.
The script detects automatically whether training can run on an NVIDIA GPU and falls back to the CPU otherwise.
It provides functionality for hyperparameter grid search with early stopping (with on-disk caching), temperature
calibration on the validation data, evaluation and saving of the final model.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import time
import ctypes
import numpy as np
import sklearn
import xgboost as xgb

from datetime import datetime
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from __functions__ import (
    build_features, calibration_report, compute_metrics, fit_temperature,
    format_calibration, format_metrics, format_thresholds, load_best_params,
    read_data, resolve_n_jobs, save_model, setup_logging, threshold_table, warn_unseen_labels,
    positive_int, positive_float, set_mode,
)
from __argparse__ import *

log = logging.getLogger("xgb")
# METRICS = ("top1", "top3", "top5", "top10", "f1_macro")
PARAM_KEYS = {"max_depth", "learning_rate", "colsample", "min_child_weight", "class_weight", "char_ngram_max", "n_estimators"}
LEGACY_PARAMS = {"subsample": 1.0, "reg_lambda": 1.0, "reg_alpha": 0.0}
set_mode("xgb")


# ---------------------------------------------------------------- Device / model construction
def cuda_device_count() -> int:
    """Number of NVIDIA GPUs according to the driver (0 if no driver or no GPU is present).

    This function tries to load the CUDA driver library (Linux or Windows) via ctypes, initialises it and
    queries the number of devices. Any failure to load or initialise the driver results in 0.

    Returns:
        int: The number of CUDA devices reported by the driver, or 0.
    """
    for name in ("libcuda.so.1", "libcuda.so", "nvcuda.dll"):
        try:
            cuda = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        return 0
    count = ctypes.c_int()
    if cuda.cuInit(0) != 0 or cuda.cuDeviceGetCount(ctypes.byref(count)) != 0:
        return 0
    return count.value


def detect_device() -> str:
    """'cuda' only if an NVIDIA GPU is present and XGBoost actually trains on it.

    This function checks whether XGBoost was built with CUDA support and a GPU is available, then trains a
    tiny test model with device="cuda" and reads back the device actually used from the booster configuration.

    Returns:
        str: "cuda" if training on the GPU works, otherwise "cpu".
    """
    if not xgb.build_info().get("USE_CUDA") or cuda_device_count() == 0:
        return "cpu"
    try:
        bst = xgb.train({"device": "cuda", "tree_method": "hist", "verbosity": 0},
                        xgb.DMatrix(np.array([[0.0], [1.0]]), label=[0, 1]),
                        num_boost_round=1)
    except xgb.core.XGBoostError:
        return "cpu"
    # Without a usable GPU, XGBoost sometimes silently falls back to the CPU -> check the actual device
    device = json.loads(bst.save_config())["learner"]["generic_param"].get("device", "cpu")
    return "cuda" if device.startswith("cuda") else "cpu"


def make_xgb(params: dict, n_estimators: int, device: str, n_jobs: int, random_state: int, early_stopping: int | None = None) -> xgb.XGBClassifier:
    """Creates an XGBoost classifier based on the provided parameters.

    The classifier uses the multi:softprob objective, mlogloss as evaluation metric and the hist tree method.

    Args:
        params (dict): The hyperparameters (max_depth, learning_rate, colsample, min_child_weight,
            subsample, reg_lambda, reg_alpha).
        n_estimators (int): The (maximum) number of boosting rounds.
        device (str): The device to train on ("cuda" or "cpu").
        n_jobs (int): The number of parallel jobs.
        random_state (int): The random seed for reproducibility.
        early_stopping (int | None): The number of rounds without improvement before stopping, or None to disable.

    Returns:
        xgb.XGBClassifier: The unfitted XGBoost classifier.
    """
    return xgb.XGBClassifier(
        n_estimators=n_estimators, max_depth=params["max_depth"],
        learning_rate=params["learning_rate"], objective="multi:softprob",
        colsample_bytree=params["colsample"], min_child_weight=params["min_child_weight"],
        subsample=params["subsample"], reg_lambda=params["reg_lambda"], reg_alpha=params["reg_alpha"],
        eval_metric="mlogloss", tree_method="hist", device=device,
        early_stopping_rounds=early_stopping, n_jobs=n_jobs, random_state=random_state
    )


def encode(classes: np.ndarray, labels) -> np.ndarray:
    """Subject groups -> 0..K-1 (XGBoost requires consecutive class numbers).

    Args:
        classes (np.ndarray): The sorted array of known subject groups.
        labels: The subject group labels to encode.

    Returns:
        np.ndarray: The index of each label in classes.
    """
    return np.searchsorted(classes, np.asarray(labels))


def sample_weights(params: dict, labels):
    """class_weight='balanced' as sample_weight (XGBoost has no class_weight).

    Args:
        params (dict): The hyperparameters (class_weight).
        labels: The labels of the training data.

    Returns:
        np.ndarray | None: The balanced sample weights, or None if class_weight is not "balanced".
    """
    if params["class_weight"] != "balanced":
        return None
    return compute_sample_weight("balanced", list(labels))


def fit_pipeline(params: dict, texts, labels, device: str, n_jobs: int, random_state: int,
                 what: str) -> tuple[Pipeline, np.ndarray]:
    """Fixed number of trees (from the search); returns the model and the subject groups in column order.

    This function builds the pipeline of TF-IDF features and XGBoost, trains it with params["n_estimators"]
    rounds on the encoded labels, switches the classifier to the CPU for prediction and logs the training time.

    Args:
        params (dict): The hyperparameters for features and XGBoost, including n_estimators.
        texts: The input texts.
        labels: The labels of the input texts.
        device (str): The device to train on ("cuda" or "cpu").
        n_jobs (int): The number of parallel jobs.
        random_state (int): The random seed for reproducibility.
        what (str): A description of the training data for the log output.

    Returns:
        tuple[Pipeline, np.ndarray]: The fitted pipeline and the subject groups in column order.
    """
    start = time.perf_counter()
    classes = np.unique(labels)
    model = Pipeline([("features", build_features(params["char_ngram_max"])),
                      ("xgb", make_xgb(params, params["n_estimators"], device, n_jobs,
                                       random_state))])
    model.fit(texts, encode(classes, labels), xgb__sample_weight=sample_weights(params, labels))
    model.set_params(xgb__device="cpu")  # prediction on the CPU, where the data resides
    log.info("Training auf %s: %d Runden, %.1f s", what, params["n_estimators"],
             time.perf_counter() - start)
    return model, classes


def score(metrics: dict, metric: str) -> tuple[float, float]:
    """Selection metric; in case of a tie, Top-1 decides.

    Returns the sort key for comparing configurations.

    Args:
        metrics (dict): The evaluation metrics of a configuration.
        metric (str): The name of the selection metric.

    Returns:
        tuple[float, float]: The selection metric and the Top-1 accuracy.
    """
    return metrics[metric], metrics["top1"]


# ---------------------------------------------------------------- Search
def data_fingerprint(*paths) -> str:
    """Computes a short fingerprint of the content of the given files.

    The fingerprint is used as the name of the cache directory, so that cached results are tied to the data version.

    Args:
        *paths: The paths of the data files.

    Returns:
        str: The first 12 characters of the SHA-1 hash over all file contents.
    """
    h = hashlib.sha1()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:12]


def evaluate_config(params, X_train, y_train, X_val, y_val, classes, device, n_jobs,
                    args) -> dict:
    """Trains one configuration with early stopping and evaluates it on the validation data.
    Additionally: mlogloss per round on a training sample and on the validation data (learning curve).

    The training sample has the size of the validation set (at most the training set size); early stopping
    uses only validation examples whose subject group occurs in the training data.

    Args:
        params (dict): The hyperparameters of the configuration.
        X_train: The training feature matrix.
        y_train: The training labels.
        X_val: The validation feature matrix.
        y_val (np.ndarray): The validation labels.
        classes (np.ndarray): The subject groups of the training data.
        device (str): The device to train on ("cuda" or "cpu").
        n_jobs (int): The number of parallel jobs.
        args: The parsed command-line arguments (random_state, max_rounds, early_stopping).

    Returns:
        dict: The parameters (with n_estimators set to the best round), the validation metrics,
            the mlogloss history per round and the elapsed time in seconds.
    """
    start = time.perf_counter()
    known = np.isin(y_val, classes)  # early stopping only with known subject groups
    rng = np.random.default_rng(args.random_state)
    sample = rng.choice(X_train.shape[0], min(X_train.shape[0], X_val.shape[0]), replace=False)
    y_train_enc = encode(classes, y_train)
    clf = make_xgb(params, args.max_rounds, device, n_jobs, args.random_state,
                   early_stopping=args.early_stopping)
    # Order matters: early stopping uses the LAST entry (validation)
    clf.fit(X_train, y_train_enc, sample_weight=sample_weights(params, y_train),
            eval_set=[(X_train[sample], y_train_enc[sample]),
                      (X_val[known], encode(classes, y_val[known]))], verbose=False)
    curves = clf.evals_result()
    clf.set_params(device="cpu")
    metrics = compute_metrics(clf, X_val, y_val, classes)  # uses the best round
    return {"params": {**params, "n_estimators": clf.best_iteration + 1}, "val": metrics,
            "rounds_history": {"train": curves["validation_0"]["mlogloss"],
                               "val": curves["validation_1"]["mlogloss"]},
            "seconds": round(time.perf_counter() - start, 1)}


def log_result(i: int, total: int, result: dict, metric: str) -> None:
    """Logs the result of a single configuration of the hyperparameter search.

    Args:
        i (int): The number of the current configuration.
        total (int): The total number of configurations.
        result (dict): The evaluation result of the configuration.
        metric (str): The name of the selection metric.
    """
    p, m = result["params"], result["val"]
    log.info("[%d/%d] c=%d depth=%d lr=%g cs=%g ss=%g mcw=%g l2=%g l1=%g cw=%s n=%d | "
             "%s=%.4f top1=%.4f top3=%.4f top5=%.4f | %.1f s%s",
             i, total, p["char_ngram_max"], p["max_depth"], p["learning_rate"], p["colsample"],
             p["subsample"], p["min_child_weight"], p["reg_lambda"], p["reg_alpha"],
             p["class_weight"], p["n_estimators"], metric, m[metric], m["top1"], m["top3"],
             m["top5"], result["seconds"], " (Cache)" if result.get("cached") else "")

def cache_params(params: dict) -> dict:
    """Leave values that correspond to the old behaviour out of the key (see LEGACY_PARAMS).

    This keeps cache keys of older results valid after new parameters were added.

    Args:
        params (dict): The hyperparameters of a configuration.

    Returns:
        dict: The parameters without entries equal to their LEGACY_PARAMS value.
    """
    return {k: v for k, v in params.items() if k not in LEGACY_PARAMS or v != LEGACY_PARAMS[k]}

def grid_search(args, train, val, device: str, n_jobs: int) -> tuple[dict, list[dict]]:
    """Performs a grid search over the XGBoost hyperparameters.

    This function evaluates all combinations of the grid values with early stopping on the validation data.
    Results are cached on disk per data fingerprint and configuration, so that interrupted or repeated searches
    reuse earlier results. The best configuration is selected by the selection metric (Top-1 on ties).

    Args:
        args: The parsed command-line arguments containing the grid values and search options.
        train: The training data (texts, labels, group names).
        val: The validation data (texts, labels, group names).
        device (str): The device to train on ("cuda" or "cpu").
        n_jobs (int): The number of parallel jobs.

    Returns:
        tuple[dict, list[dict]]: The best parameters and the list of all evaluation results, sorted best first.
    """
    # char_ngram_max as the outer loop: TF-IDF is computed exactly once per value
    grid = {
        "char_ngram_max": args.char_ngram_max,  # outer loop: TF-IDF only once per value
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
        "colsample": args.colsample,
        "subsample": args.subsample,
        "min_child_weight": args.min_child_weight,
        "reg_lambda": args.reg_lambda,
        "reg_alpha": args.reg_alpha,
        "class_weight": args.class_weight,
    }
    configs = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]

    cache = Path(args.cache_dir) / data_fingerprint(args.train, args.val)
    cache.mkdir(parents=True, exist_ok=True)
    classes, y_val = np.unique(train[1]), np.asarray(val[1])
    log.info("Hyperparameter-Suche: %d Konfigurationen", len(configs))

    results, features = [], {}
    for i, params in enumerate(configs, 1):
        key = json.dumps({"params": cache_params(params), "max_rounds": args.max_rounds,
                          "early_stopping": args.early_stopping, "seed": args.random_state},
                         sort_keys=True)
        result_file = cache / f"result_{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"
        if result_file.exists():
            cached = json.loads(result_file.read_text(encoding="utf-8"))
            # old results do not know the new parameters -> add the values of the configuration
            result = {**cached, "params": {**params, **cached["params"]}, "cached": True}
        else:
            c = params["char_ngram_max"]
            if c not in features:  # keep only the features of the current c value in memory
                start = time.perf_counter()
                vec = build_features(c)
                # float32/CSR: this is how XGBoost processes the data internally
                features = {c: (vec.fit_transform(train[0]).astype(np.float32).tocsr(),
                                vec.transform(val[0]).astype(np.float32).tocsr())}
                log.info("TF-IDF (char_ngram_max=%d): %d Merkmale, %.1f s", c,
                         features[c][0].shape[1], time.perf_counter() - start)
            X_train, X_val = features[c]
            result = evaluate_config(params, X_train, train[1], X_val, y_val, classes, device,
                                     n_jobs, args)
            tmp = result_file.with_name(result_file.name + ".tmp")
            tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            tmp.replace(result_file)  # atomic: no partial result after an interruption
        results.append(result)
        log_result(i, len(configs), result, args.metric)

    results.sort(key=lambda r: score(r["val"], args.metric), reverse=True)
    best = results[0]
    log.info("Beste Konfiguration: %s (%s=%.4f, top1=%.4f)", best["params"], args.metric,
             best["val"][args.metric], best["val"]["top1"])
    return best["params"], results


# ---------------------------------------------------------------- Subcommands
def cmd_train(args) -> None:
    """Trains, calibrates, evaluates and saves the XGBoost model.

    This function detects the device, reads the data, determines the hyperparameters (via grid search or from
    a previous run, filling missing legacy parameters from the command-line arguments), trains the model on the
    training data and fits the temperature on the validation data. Optionally, the model is retrained on training
    and validation data; finally it is evaluated on the test data and saved with its metadata.

    Args:
        args: The parsed command-line arguments.

    Raises:
        SystemExit: If parameters are missing in --params-from.
    """
    n_jobs = resolve_n_jobs(args.n_jobs)
    device = detect_device()
    log.info("XGBoost %s, Gerät: %s", xgb.__version__, device)
    train, val, test = (read_data(p) for p in (args.train, args.val, args.test))

    # Group names for display only (first occurrence, training data first)
    group_names: dict[str, str] = {}
    for data in (train, val, test):
        for label, name in data[2].items():
            group_names.setdefault(label, name)
    warn_unseen_labels(train[1], val[1], "Validierung")
    warn_unseen_labels(train[1], test[1], "Test")

    if args.params_from:
        params = load_best_params(args.params_from)
        missing = PARAM_KEYS - params.keys()
        if missing:
            raise SystemExit(f"In {args.params_from} fehlen Parameter: {sorted(missing)}")
        for key in LEGACY_PARAMS:  # older files: missing values taken from the command-line arguments
            if key not in params:
                params[key] = getattr(args, key)[0]
                log.info("%s fehlt in %s – nehme Aufrufparameter: %s", key, args.params_from, params[key])
        log.info("Parameter aus %s (ohne Suche): %s", args.params_from, params)
        search_results = []
    else:
        params, search_results = grid_search(args, train, val, device, n_jobs)

    # Model trained on training data only: provides T and the validation metrics
    model, classes = fit_pipeline(params, train[0], train[1], device, n_jobs, args.random_state, "Training")
    train_metrics = compute_metrics(model, train[0], train[1], classes)
    temperature = fit_temperature(model, val[0], val[1], classes)
    val_metrics = compute_metrics(model, val[0], val[1], classes)
    thresholds_val = threshold_table(model, val[0], val[1], temperature, classes)
    log.info("Temperatur T = %.4f (auf Validierung, Modell nur Training)", temperature)
    if args.refit_train_val:
        model, classes = fit_pipeline(params, train[0] + val[0], train[1] + val[1], device,
                                      n_jobs, args.random_state, "Training + Validierung")

    # Test data: used only once, exclusively for the final model
    test_metrics = compute_metrics(model, test[0], test[1], classes)
    calibration = calibration_report(model, test[0], test[1], temperature, classes)
    thresholds_test = threshold_table(model, test[0], test[1], temperature, classes)

    val_name = "Validierung (Modell nur Training)" if args.refit_train_val else "Validierung"
    print("\n" + format_metrics({"Training": train_metrics, val_name: val_metrics, "Test": test_metrics}))
    print("\n" + format_calibration(calibration) + "\n")
    print(format_thresholds(thresholds_val, "Schwellenwerte Validierung (zur Auswahl)") + "\n")
    print(format_thresholds(thresholds_test, "Schwellenwerte Test (zur Bestätigung)") + "\n")

    metadata = {
        "algorithm": "xgboost",
        "created": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgb.__version__,
        "device": device,
        "data": {
            "train": args.train,
            "val": args.val,
            "test": args.test,
            "n_train": len(train[0]),
            "n_val": len(val[0]),
            "n_test": len(test[0])
        },
        "n_classes": len(classes),
        "best_params": params,
        "selection_metric": args.metric,
        "params_from": args.params_from,
        "refit_train_val": args.refit_train_val,
        "random_state": args.random_state,
        "max_rounds": args.max_rounds,
        "early_stopping": args.early_stopping,
        "temperature": temperature,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "calibration_test": calibration,
        "thresholds_val": thresholds_val,
        "thresholds_test": thresholds_test,
        "search_results": search_results,
    }
    save_model(args.model, model, classes, group_names, temperature, metadata)

def fraction(value: str) -> float:
    """Argparse type for a fraction in the interval (0, 1].

    Args:
        value (str): The command-line value.

    Returns:
        float: The parsed value.

    Raises:
        argparse.ArgumentTypeError: If the value is not in (0, 1].
    """
    x = float(value)
    if not 0 < x <= 1:
        raise argparse.ArgumentTypeError("muss in (0, 1] liegen")
    return x

def non_negative_float(value: str) -> float:
    """Argparse type for a non-negative float.

    Args:
        value (str): The command-line value.

    Returns:
        float: The parsed value.

    Raises:
        argparse.ArgumentTypeError: If the value is negative.
    """
    x = float(value)
    if x < 0:
        raise argparse.ArgumentTypeError("muss >= 0 sein")
    return x

def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser for the command-line interface.

    This function extends the common training parser with the XGBoost-specific grid and early stopping options.

    Returns:
        argparse.ArgumentParser: The configured argument parser.
    """
    p = get_train_parser("Train a XGBoost on the GPU", "xgb")
    p.add_argument("--max-depth", type=positive_int, nargs="+", default=[4, 6], help="Grid: maximale Baumtiefe")
    p.add_argument("--learning-rate", type=positive_float, nargs="+", default=[0.1, 0.3], help="Grid: Lernrate")
    p.add_argument("--colsample", type=fraction, nargs="+", default=[1.0], help="Grid: Anteil der Merkmale je Baum (colsample_bytree)")
    p.add_argument("--subsample", type=fraction, nargs="+", default=[1.0], help="Grid: Anteil der Trainingsbeispiele je Baum")
    p.add_argument("--reg-lambda", type=non_negative_float, nargs="+", default=[1.0], help="Grid: L2-Regularisierung der Blattwerte")
    p.add_argument("--reg-alpha", type=non_negative_float, nargs="+", default=[0.0], help="Grid: L1-Regularisierung der Blattwerte")
    p.add_argument("--min-child-weight", type=positive_float, nargs="+", default=[1.0], help="Grid: minimales Gewicht je Blatt")
    p.add_argument("--max-rounds", type=positive_int, default=500, help="Höchstzahl Boosting-Runden je Konfiguration")
    p.add_argument("--early-stopping", type=positive_int, default=20, help="Runden ohne Verbesserung (mlogloss auf Validierung) bis zum Abbruch")
    p.set_defaults(func=cmd_train)

    return p


def main() -> None:
    """Entry point: sets up logging, parses the arguments and runs the selected command."""
    setup_logging()
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
