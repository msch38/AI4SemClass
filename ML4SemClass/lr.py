"""Logistic Regression: One vs Rest (parallel) and multinomial (single core) 

This script implements a command-line interface for training with logistic regression models.
It provides functionality for hyperparameter search, model training, and evaluation of classes for input texts.
The script supports both One-vs-Rest and multinomial schemes for logistic regression,
allowing users to choose the appropriate scheme based on their requirements.
The script also includes features for handling class weights, feature extraction, and model calibration.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import time
import sklearn

from datetime import datetime
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.preprocessing import FunctionTransformer
from __functions__ import (
    build_features, calibration_report, compute_metrics, fit_temperature,
    format_calibration, format_metrics, format_thresholds, load_best_params,
    read_data, resolve_n_jobs, save_model, setup_logging, threshold_table, warn_unseen_labels,
    positive_int, positive_float, set_mode,
    canonical_csr, FEATURE_DEFAULTS, feature_params, fit_temperature_oof, fit_multiclass_isotonic, _logits
)
from __argparse__ import *

log = logging.getLogger("logreg")
PARAM_KEYS = {"C", "class_weight", "scheme", "char_ngram_max"}
MAX_ITER = 1000  # Default (100) is usually not enough for large C
set_mode("lr")


def make_model(params: dict, n_jobs: int, random_state: int):
    """Creates a logistic regression model based on the provided parameters.
    
    This function checks the scheme specified in the parameters and creates either 
    a One-vs-Rest classifier (for parallel execution) or a multinomial logistic regression model (for single-core execution).

    Args:
        params (dict): The parameters for the logistic regression model.
        n_jobs (int): The number of jobs to run in parallel.
        random_state (int): The random state for reproducibility.
    
    Returns:
        sklearn.base.BaseEstimator: The created logistic regression model.
    """
    if params["scheme"] == "ovr":
        # One-vs-Rest (parallel): separate problem for each class, runs on multiple cores
        return OneVsRestClassifier(
            LogisticRegression(
                C=params["C"],
                class_weight=params["class_weight"],
                solver="liblinear",
                max_iter=MAX_ITER,
                random_state=random_state
            ), n_jobs=n_jobs)
    # multinomial (softmax over all classes): a single problem, runs on one core
    return LogisticRegression(C=params["C"], solver="lbfgs", max_iter=MAX_ITER)


def weight_kwargs(params: dict, labels, prefix: str = "") -> dict:
    """Returns a dictionary of keyword arguments for sample weights based on the provided parameters and labels.
    
    This function checks if the scheme is "multinomial" and the class weight is "balanced". 
    If so, it computes the sample weights using the `compute_sample_weight` function from scikit-learn and 
    returns a dictionary with the appropriate key for sample weights. Otherwise, it returns an empty dictionary.
    
    Args:
        params (dict): The parameters for the logistic regression model.
        labels: The labels for the training data.
        prefix (str): The prefix for the keyword argument keys.
    
    Returns:
        dict: A dictionary of keyword arguments for sample weights.
    """
    if params["scheme"] == "multinomial" and params["class_weight"] == "balanced":
        return {prefix + "sample_weight": compute_sample_weight("balanced", list(labels))}
    return {}


def fit_pipeline(params: dict, texts, labels, n_jobs: int, random_state: int, what: str) -> Pipeline:
    """Fits a logistic regression pipeline based on the provided parameters, texts, and labels.
    
    This function creates a pipeline that includes feature extraction, transformation, and the logistic regression model.
    It fits the pipeline to the provided texts and labels, and logs the time taken for training.

    Args:
        params (dict): The parameters for the logistic regression model.
        texts: The text data for training.
        labels: The labels for the training data.
        n_jobs (int): The number of jobs to run in parallel.
        random_state (int): The random state for reproducibility.
        what (str): A description of the data being trained on.
    
    Returns:
        sklearn.pipeline.Pipeline: The fitted logistic regression pipeline.
    """
    start = time.perf_counter()
    model = Pipeline([
        ("features", build_features(**feature_params(params))),
        ("csr", FunctionTransformer(canonical_csr)),
        ("clf", make_model(params, n_jobs, random_state))
    ])
    model.fit(texts, labels, **weight_kwargs(params, labels, "clf__"))
    log.info("Training auf %s: %.1f s", what, time.perf_counter() - start)
    return model


def score(metrics: dict, metric: str) -> tuple[float, float]:
    """Returns a tuple of the specified metric and the top-1 metric for comparison.

    Args:
        metrics (dict): A dictionary containing various metrics.
        metric (str): The specific metric to retrieve from the metrics dictionary.

    Returns:
        tuple[float, float]: A tuple containing the specified metric and the top-1 metric
    """
    return metrics[metric], metrics["top1"]


def data_fingerprint(*paths) -> str:
    """Generates a SHA-1 fingerprint for the contents of the specified files.
    
    Args:
        *paths: Variable length argument list of file paths to include in the fingerprint.

    Returns:
        str: The SHA-1 fingerprint.
    """
    h = hashlib.sha1()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:12]


def evaluate_config(params, X_train, y_train, X_val, y_val, n_jobs, random_state) -> dict:
    """Evaluates a logistic regression configuration by fitting the model and computing validation metrics.
    
    This function fits a logistic regression model based on the provided parameters and training data, 
    computes validation metrics on the validation data, and returns a dictionary containing the parameters, validation metrics, 
    and evaluation time in seconds.

    Args:
        params (dict): The parameters for the logistic regression model.
        X_train: The training feature data.
        y_train: The training labels.
        X_val: The validation feature data.
        y_val: The validation labels.
        n_jobs (int): The number of jobs to run in parallel.
        random_state (int): The random state for reproducibility.

    Returns:
        dict: A dictionary containing the parameters, validation metrics, and evaluation time in seconds.
    """
    start = time.perf_counter()
    clf = make_model(params, n_jobs, random_state)
    clf.fit(X_train, y_train, **weight_kwargs(params, y_train))
    return {"params": params, "val": compute_metrics(clf, X_val, y_val),
            "seconds": round(time.perf_counter() - start, 1)}


def describe_features(params: dict) -> str:
    """Returns a string description of the feature parameters for logging purposes.
    
    Args:
        params (dict): The parameters for the logistic regression model.

    Returns:
        str: A string description of the feature parameters.
    """
    p = feature_params(params)
    return (f"c={p['char_ngram_min']}-{p['char_ngram_max']} w=1-{p['word_ngram_max']} "
            f"df={p['min_df']} {p['analyzer']}")


def cache_params(params: dict) -> dict:
    """Returns a dictionary of parameters with default feature values removed for caching purposes.
    
    Args:
        params (dict): The parameters for the logistic regression model.

    Returns:
        dict: A dictionary of parameters with default feature values removed.
    """
    return {k: v for k, v in params.items()
            if not (k in FEATURE_DEFAULTS and v == FEATURE_DEFAULTS[k])}


def log_result(i: int, total: int, result: dict, metric: str) -> None:
    """Logs the result of a single evaluation during hyperparameter search.
    
    Args:
        i (int): The current iteration number.
        total (int): The total number of iterations.
        result (dict): The result of the evaluation.
        metric (str): The metric to log.
    """
    p, m = result["params"], result["val"]
    log.info("[%d/%d] %s %s C=%g cw=%s | %s=%.4f top1=%.4f top3=%.4f top5=%.4f | %.1f s%s", i, total,
             describe_features(p), p["scheme"], p["C"], p["class_weight"], metric, m[metric],
             m["top1"], m["top3"], m["top5"], result["seconds"],
             " (Cache)" if result.get("cached") else "")


def grid_search(args, train, val, n_jobs: int) -> tuple[dict, list[dict]]:
    """Performs a grid search over hyperparameter configurations for logistic regression.

    This function generates all combinations of hyperparameter configurations, evaluates each configuration by fitting a logistic regression model,
    and computes validation metrics. The best configuration is selected based on the specified metric.
    
    Args:
        args: The command-line arguments containing hyperparameter options.
        train: The training data (features and labels).
        val: The validation data (features and labels).
        n_jobs (int): The number of jobs to run in parallel.

    Returns:
        tuple[dict, list[dict]]: A tuple containing the best parameters and a list of all evaluation results.
    """
    # TF-IDF feature parameters are treated as outer loops: each combination is computed exactly once
    configs = []
    for c, cmin, w, df, an, sch, C, cw in itertools.product(
            args.char_ngram_max, args.char_ngram_min, args.word_ngram_max,
            args.min_df, args.analyzer, args.scheme, args.C, args.class_weight
    ):
        if cmin <= c:
            configs.append({
                "char_ngram_max": c,
                "char_ngram_min": cmin,
                "word_ngram_max": w,
                "min_df": df,
                "analyzer": an,
                "scheme": sch,
                "C": C,
                "class_weight": cw
            })

    cache = Path(args.cache_dir) / data_fingerprint(args.train, args.val)
    cache.mkdir(parents=True, exist_ok=True)
    log.info("Hyperparameter-Suche: %d Konfigurationen, %d Kerne (nur für ovr)", len(configs), n_jobs)

    results, features = [], {}
    for i, params in enumerate(configs, 1):
        key = json.dumps({"params": cache_params(params), "seed": args.random_state}, sort_keys=True)
        result_file = cache / f"result_{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"
        if result_file.exists():
            result = {**json.loads(result_file.read_text(encoding="utf-8")), "cached": True}
            result["params"] = {**result["params"], **feature_params(result["params"])}
        else:
            fkey = json.dumps(feature_params(params), sort_keys=True)
            if fkey not in features:  # keep only the features of the current combination in memory
                start = time.perf_counter()
                vec = build_features(**feature_params(params))
                features = {fkey: (canonical_csr(vec.fit_transform(train[0])), vec.transform(val[0]))}
                log.info("TF-IDF (%s): %d Merkmale, %.1f s", describe_features(params),
                         features[fkey][0].shape[1], time.perf_counter() - start)
            X_train, X_val = features[fkey]
            result = evaluate_config(params, X_train, train[1], X_val, val[1], n_jobs,
                                     args.random_state)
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


def cmd_train(args) -> None:
    """Trains, calibrates, evaluates and saves the logistic regression model.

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

    # Group names only for display (first occurrence, training first)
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
        params = {**params, **feature_params(params)}
        log.info("Parameter aus %s (ohne Suche): %s", args.params_from, params)
        search_results = []
    else:
        params, search_results = grid_search(args, train, val, n_jobs)

    # Model only on training: provides T and validation metrics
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

    # Test data: only used for final model evaluation
    test_metrics = compute_metrics(model, test[0], test[1])
    calibration_t = calibration_report(model, test[0], test[1], temperature)
    calibration = calibration_report(model, test[0], test[1], temperature, isotonic=isotonic)
    calibration_top_n = calibration_report(model, test[0], test[1], temperature, isotonic=isotonic, top_k=args.top_k)
    thresholds_test = threshold_table(model, test[0], test[1], temperature, isotonic=isotonic)

    val_name = "Validierung (Modell nur Training)" if args.refit_train_val else "Validierung"
    print("\n" + format_metrics({"Training": train_metrics, val_name: val_metrics, "Test": test_metrics}))
    print("\n" + format_calibration(calibration_t) + "\n")
    print(f"Top-{args.top_k} Calibration:\n" + format_calibration(calibration_top_n) + "\n")
    print(format_calibration(calibration) + "\n")
    print(format_thresholds(thresholds_val, "Schwellenwerte Validierung (zur Auswahl)") + "\n")
    print(format_thresholds(thresholds_test, "Schwellenwerte Test (zur Bestätigung)") + "\n")

    metadata = {
        "algorithm": "logistic_regression",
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
    """Builds the argument parser for the command-line interface.
    
    This function sets up the argument parser with subcommands for training,
    along with their respective options and help messages.
    
    Returns:
        argparse.ArgumentParser: The configured argument parser.
    """
    p = get_train_parser("Train a Logistic Regression", "lr")
    p.add_argument("--scheme", choices=["ovr", "multinomial"], nargs="+", default=["ovr", "multinomial"], help="Grid: One-vs-Rest (parallel) und/oder multinomial (ein Kern)")
    p.add_argument("--C", type=positive_float, nargs="+", default=[1, 3, 10, 30, 100], help="Grid: Regularisierung C (logarithmisch wählen)")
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
