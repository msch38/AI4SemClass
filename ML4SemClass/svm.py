"""Linear SVM (One-vs-Rest): assign terms to subject groups (Sachgruppen) – training and inference.
This script implements a command-line interface for training a linear Support Vector Machine that assigns terms to subject groups.
The pipeline consists of a TF-IDF feature extractor (character and word n-grams) followed by a One-vs-Rest LinearSVC.
The script provides functionality for hyperparameter grid search (with on-disk caching), temperature and isotonic calibration
(on the validation data or out-of-fold), evaluation and saving of the final model.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import sklearn
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from __functions__ import (
    build_features, calibration_report, compute_metrics, fit_temperature,
    format_calibration, format_metrics, format_thresholds, load_best_params,
    read_data, resolve_n_jobs,
    save_model, setup_logging, threshold_table, warn_unseen_labels,
    positive_int, positive_float, set_mode,
    FEATURE_DEFAULTS, feature_params, fit_temperature_oof, fit_multiclass_isotonic, _logits
)
from __argparse__ import get_train_parser

log = logging.getLogger("svm")
METRICS = ("top1", "top3", "top5", "top10", "f1_macro")
PARAM_KEYS = {"C", "class_weight", "char_ngram_max"}
MAX_ITER = 5000  # liblinear default (1000) is often not enough for large C
set_mode("svm")


# ---------------------------------------------------------------- Model construction
def make_svm(params: dict, n_jobs: int, random_state: int) -> OneVsRestClassifier:
    """Creates a One-vs-Rest linear SVM based on the provided parameters.

    This function trains one binary sub-problem per subject group, in parallel on n_jobs cores.
    class_weight applies per sub-problem ("subject group vs. rest").

    Args:
        params (dict): The hyperparameters (C, class_weight).
        n_jobs (int): The number of parallel jobs.
        random_state (int): The random seed for reproducibility.

    Returns:
        OneVsRestClassifier: The unfitted One-vs-Rest classifier with LinearSVC estimators.
    """
    return OneVsRestClassifier(
        LinearSVC(
            C=params["C"], class_weight=params["class_weight"], dual="auto",
            max_iter=MAX_ITER, random_state=random_state
        ), n_jobs=n_jobs)


def fit_pipeline(params: dict, texts, labels, n_jobs: int, random_state: int, what: str) -> Pipeline:
    """Builds and trains the complete pipeline of TF-IDF features and linear SVM.

    This function creates the feature extractor and the SVM from the given parameters, fits both on the texts
    and logs the training time.

    Args:
        params (dict): The hyperparameters for features and SVM.
        texts: The input texts.
        labels: The labels of the input texts.
        n_jobs (int): The number of parallel jobs.
        random_state (int): The random seed for reproducibility.
        what (str): A description of the training data for the log output.

    Returns:
        Pipeline: The fitted pipeline.
    """
    start = time.perf_counter()
    model = Pipeline([
        ("features", build_features(**feature_params(params))),
        ("svm", make_svm(params, n_jobs, random_state))
    ])
    model.fit(texts, labels)
    log.info("Training auf %s: %.1f s", what, time.perf_counter() - start)
    return model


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


def evaluate_config(params, X_train, y_train, X_val, y_val, n_jobs, random_state) -> dict:
    """Train a configuration on the training data and evaluate it on the validation data.

    The model itself is discarded; only the parameters, validation metrics and runtime are returned.

    Args:
        params (dict): The hyperparameters of the configuration.
        X_train: The TF-IDF features of the training data.
        y_train: The labels of the training data.
        X_val: The TF-IDF features of the validation data.
        y_val: The labels of the validation data.
        n_jobs (int): The number of parallel jobs.
        random_state (int): The random seed for reproducibility.

    Returns:
        dict: The result with the parameters, validation metrics and runtime in seconds.
    """
    start = time.perf_counter()
    clf = make_svm(params, n_jobs, random_state).fit(X_train, y_train)
    return {
        "params": params,
        "val": compute_metrics(clf, X_val, y_val),
        "seconds": round(time.perf_counter() - start, 1)
    }


def describe_features(params: dict) -> str:
    """Creates a compact description of the feature parameters for log output.

    Args:
        params (dict): The hyperparameters; missing feature parameters are filled with their defaults.

    Returns:
        str: The description, e.g. "c=2-5 w=1-2 df=2 char_wb".
    """
    p = feature_params(params)
    return (f"c={p['char_ngram_min']}-{p['char_ngram_max']} w=1-{p['word_ngram_max']} "
            f"df={p['min_df']} {p['analyzer']}")


def cache_params(params: dict) -> dict:
    """Omit feature default values: results of earlier runs remain valid in the cache.

    Parameters that equal their entry in FEATURE_DEFAULTS are removed, so that the cache key matches the key
    of earlier runs that did not know these parameters yet.

    Args:
        params (dict): The hyperparameters of the configuration.

    Returns:
        dict: The hyperparameters without feature parameters set to their default values.
    """
    return {k: v for k, v in params.items() if not (k in FEATURE_DEFAULTS and v == FEATURE_DEFAULTS[k])}


def log_result(i: int, total: int, result: dict, metric: str) -> None:
    """Logs the parameters and validation metrics of a configuration.

    Args:
        i (int): The position of the configuration.
        total (int): The total number of configurations.
        result (dict): The result of the configuration.
        metric (str): The name of the selection metric.
    """
    p, m = result["params"], result["val"]
    log.info("[%d/%d] %s C=%g cw=%s | %s=%.4f top1=%.4f top3=%.4f top5=%.4f | %.1f s%s", i, total,
             describe_features(p), p["C"], p["class_weight"], metric, m[metric], m["top1"], m["top3"], m["top5"],
             result["seconds"], " (Cache)" if result.get("cached") else "")


def grid_search(args, train, val, n_jobs: int) -> tuple[dict, list[dict]]:
    """Performs a grid search over the hyperparameters and selects the best configuration.

    This function builds all combinations of the grid parameters (skipping those with char_ngram_min > char_ngram_max),
    reuses cached results from earlier runs (unless --no-cache is set) and evaluates the remaining configurations
    on the validation data. Each new result is written atomically to the cache directory.

    Args:
        args: The parsed command-line arguments.
        train: The training data (texts, labels, group names).
        val: The validation data (texts, labels, group names).
        n_jobs (int): The number of parallel jobs.

    Returns:
        tuple[dict, list[dict]]: The parameters of the best configuration and all results, sorted by score.
    """
    # Feature parameters as outer loops: TF-IDF is computed exactly once per combination
    configs = [
        {
            "char_ngram_max": c,
            "char_ngram_min": cmin,
            "word_ngram_max": w, "min_df": df,
            "analyzer": an,
            "C": C, "class_weight": cw
        } for c, cmin, w, df, an, C, cw in itertools.product(
            args.char_ngram_max, args.char_ngram_min, args.word_ngram_max, args.min_df,
            args.analyzer, args.C, args.class_weight
        ) if cmin <= c
    ]
    cache = Path(args.cache_dir) / data_fingerprint(args.train, args.val)
    cache.mkdir(parents=True, exist_ok=True)
    log.info("Hyperparameter-Suche: %d Konfigurationen, %d Kerne", len(configs), n_jobs)

    results, features = [], {}
    for i, params in enumerate(configs, 1):
        key = json.dumps({
            "params": cache_params(params),
            "seed": args.random_state
        }, sort_keys=True)

        result_file = cache / f"result_{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"
        if result_file.exists() and args.no_cache is False:
            result = {**json.loads(result_file.read_text(encoding="utf-8")), "cached": True}
            result["params"] = {**result["params"], **feature_params(result["params"])}
        else:
            fkey = json.dumps(feature_params(params), sort_keys=True)
            if fkey not in features:  # keep only the features of the current combination in memory
                start = time.perf_counter()
                vec = build_features(**feature_params(params))
                features = {fkey: (vec.fit_transform(train[0]), vec.transform(val[0]))}
                log.info("TF-IDF (%s): %d Merkmale, %.1f s", describe_features(params), features[fkey][0].shape[1], time.perf_counter() - start)
            X_train, X_val = features[fkey]
            result = evaluate_config(params, X_train, train[1], X_val, val[1], n_jobs, args.random_state)
            tmp = result_file.with_name(result_file.name + ".tmp")
            tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            tmp.replace(result_file)  # atomic: no partial result after an interruption
        results.append(result)
        log_result(i, len(configs), result, args.metric)

    results.sort(key=lambda r: score(r["val"], args.metric), reverse=True)
    best = results[0]
    log.info("Beste Konfiguration: %s (%s=%.4f, top1=%.4f)", best["params"], args.metric, best["val"][args.metric], best["val"]["top1"])
    return best["params"], results


def cmd_train(args) -> None:
    """Trains, calibrates, evaluates and saves the linear SVM model.

    This function reads the data, determines the hyperparameters (via grid search or from a previous run),
    trains the model on the training data and calibrates temperature and isotonic regression either on the
    validation data or out-of-fold on training and validation data (--oof-calibration). Optionally, the model
    is retrained on training and validation data; finally it is evaluated on the test data and saved with its metadata.

    Args:
        args: The parsed command-line arguments.

    Raises:
        SystemExit: If --oof-calibration is used without --refit-train-val or parameters are missing in --params-from.
    """
    if args.oof_calibration and not args.refit_train_val:
        raise SystemExit("--oof-calibration erfordert --refit-train-val.")

    n_jobs = resolve_n_jobs(args.n_jobs)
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
        params = {**params, **feature_params(params)}  # older files without feature parameters
        missing = PARAM_KEYS - params.keys()
        if missing:
            raise SystemExit(f"In {args.params_from} fehlen Parameter: {sorted(missing)}")
        log.info("Parameter aus %s (ohne Suche): %s", args.params_from, params)
        search_results = []
    else:
        params, search_results = grid_search(args, train, val, n_jobs)

    # Model trained on training data only: yields T and the validation metrics
    model = fit_pipeline(params, train[0], train[1], n_jobs, args.random_state, "Training")
    train_metrics = compute_metrics(model, train[0], train[1])
    val_metrics = compute_metrics(model, val[0], val[1])
    if args.oof_calibration:
        temperature, calibration_n, excluded_singletons, oof_logits, oof_targets = fit_temperature_oof(
            lambda texts, labels, seed, what: fit_pipeline(params, texts, labels, n_jobs, seed, what),
            train[0] + val[0], train[1] + val[1], args.random_state)
        isotonic = fit_multiclass_isotonic(oof_logits, oof_targets, temperature, args.random_state)
        del oof_logits, oof_targets
        calibration_method = "oof_temperature_5fold+shared_multiclass_isotonic"
    else:
        temperature = fit_temperature(model, val[0], val[1])
        class_index = {label: i for i, label in enumerate(model.classes_)}
        known = [i for i, label in enumerate(val[1]) if label in class_index]
        isotonic = fit_multiclass_isotonic(_logits(model, [val[0][i] for i in known]),
                                          [class_index[val[1][i]] for i in known], temperature, args.random_state)
        calibration_n, excluded_singletons = len(known), len(val[1]) - len(known)
        calibration_method = "holdout_validation+shared_multiclass_isotonic"
    thresholds_val = threshold_table(model, val[0], val[1], temperature, isotonic=isotonic)
    log.info("Temperatur T = %.4f (%s)", temperature, calibration_method)
    if args.refit_train_val:
        model = fit_pipeline(params, train[0] + val[0], train[1] + val[1], n_jobs, args.random_state, "Training + Validierung")

    # Test data: used only once, exclusively for the final model
    test_metrics = compute_metrics(model, test[0], test[1])
    calibration_t = calibration_report(model, test[0], test[1], temperature)
    calibration = calibration_report(model, test[0], test[1], temperature, isotonic=isotonic)
    calibration_top_n = calibration_report(model, test[0], test[1], temperature, isotonic=isotonic, top_k=args.top_k)
    thresholds_test = threshold_table(model, test[0], test[1], temperature, isotonic=isotonic)

    val_name = "Validierung (Modell nur Training)" if args.refit_train_val else "Validierung"
    print("\n" + format_metrics({"Training": train_metrics, val_name: val_metrics, "Test": test_metrics}))
    print("\n" + format_calibration(calibration) + "\n")
    print(f"Top-{args.top_k} Calibration:\n" + format_calibration(calibration_top_n) + "\n")
    print(format_thresholds(thresholds_val, "Schwellenwerte Validierung (zur Auswahl)") + "\n")
    print(format_thresholds(thresholds_test, "Schwellenwerte Test (zur Bestätigung)") + "\n")

    metadata = {
        "algorithm": "linear_svm",
        "created": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "data": {
            "train": args.train,
            "val": args.val,
            "test": args.test,
            "n_train": len(train[0]),
            "n_val": len(val[0]),
            "n_test": len(test[0])
        },
        "n_classes": len(model.classes_),
        "best_params": params,
        "selection_metric": args.metric,
        "params_from": args.params_from,
        "refit_train_val": args.refit_train_val,
        "random_state": args.random_state,
        "max_iter": MAX_ITER,
        "temperature": temperature,
        "calibration_method": calibration_method,
        "calibration_folds": 5 if args.oof_calibration else 0,
        "calibration_samples": calibration_n,
        "calibration_excluded_singletons": excluded_singletons,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "calibration_test": calibration,
        "calibration_test_temperature_only": calibration_t,
        "top-k": args.top_k,
        f"calibration_top{args.top_k}_test": calibration_top_n,
        "thresholds_val": thresholds_val,
        "thresholds_test": thresholds_test,
        "search_results": search_results,
    }
    save_model(args.model, model, model.classes_, group_names, temperature, metadata, isotonic=isotonic)


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser for training the linear SVM.

    Extends the common training parser with the SVM specific grid options.

    Returns:
        argparse.ArgumentParser: The configured argument parser.
    """
    p = get_train_parser("Train a Support Vector Machine", "svm")
    p.add_argument("--C", type=positive_float, nargs="+", default=[0.1, 0.3, 1, 3, 10], help="Grid: Regularisierung C (logarithmisch wählen)")
    p.add_argument("--char-ngram-min", type=positive_int, nargs="+", default=[2], help="Grid: minimale Länge der Zeichen-n-Gramme")
    p.add_argument("--word-ngram-max", type=positive_int, nargs="+", default=[2], help="Grid: maximale Länge der Wort-n-Gramme (1 = nur Einzelwörter)")
    p.add_argument("--min-df", type=positive_int, nargs="+", default=[2], help="Grid: Zeichen-n-Gramme müssen in mindestens so vielen Beispielen vorkommen")
    p.add_argument(
        "--analyzer", choices=["char_wb", "char"], nargs="+", default=["char_wb"],
        help="Grid: Zeichen-n-Gramme innerhalb von Wörtern (char_wb) oder auch über Wortgrenzen (char)"
    )
    p.set_defaults(func=cmd_train)

    return p


def main() -> None:
    """Entry point: sets up logging, parses the arguments and runs the selected command."""
    setup_logging()
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
