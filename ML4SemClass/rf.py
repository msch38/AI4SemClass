"""Random Forest: TF-IDF (character n-grams)

This script implements a command-line interface for training a Random Forest model that assigns terms to subject groups (Sachgruppen).
The pipeline consists of a TF-IDF feature extractor on character n-grams followed by a scikit-learn RandomForestClassifier.
The script provides functionality for hyperparameter grid search (with on-disk caching), optional automatic determination of the
number of trees via warm_start, temperature calibration, evaluation and saving of the final model.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import logging
import time
import warnings
import joblib
import numpy as np
import sklearn

from datetime import datetime
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight, compute_class_weight
from __functions__ import (
    build_features, calibration_report, compute_metrics, fit_temperature,
    format_calibration, format_metrics, format_thresholds, load_best_params,
    read_data, resolve_n_jobs, save_model, setup_logging, threshold_table, warn_unseen_labels,
    positive_int, set_mode
)
from __argparse__ import *

log = logging.getLogger("rf")
PARAM_KEYS = {"n_estimators", "max_depth", "min_samples_leaf", "class_weight", "char_ngram_max"}
set_mode("rf")


def make_forest(params: dict, n_jobs: int, random_state: int, warm_start: bool = False) -> RandomForestClassifier:
    """Creates a RandomForestClassifier based on the provided parameters.

    This function maps the hyperparameters to a RandomForestClassifier. The class_weight preset 'balanced' is not passed
    to the forest, because it is applied as sample_weight instead (see balanced_weights).

    Args:
        params (dict): The hyperparameters (n_estimators, max_depth, min_samples_leaf, max_features, class_weight).
        n_jobs (int): The number of parallel jobs.
        random_state (int): The random seed for reproducibility.
        warm_start (bool): Whether to reuse the existing trees and add new ones on subsequent fit calls.

    Returns:
        RandomForestClassifier: The unfitted Random Forest.
    """
    return RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        class_weight=None if params["class_weight"] == "balanced" else params["class_weight"],
        n_jobs=n_jobs, random_state=random_state, warm_start=warm_start
    )


def balanced_weights(params: dict, y):
    """Computes balanced sample weights if the class_weight preset 'balanced' is selected.

    In sklearn 1.9.1, class_weight='balanced' fails with string labels. As an equivalent replacement,
    the same weights are passed to fit as sample_weight.

    Args:
        params (dict): The hyperparameters, including class_weight.
        y: The labels of the training examples.

    Returns:
        np.ndarray | None: The sample weights, or None if class_weight is not 'balanced'.
    """
    if params["class_weight"] != "balanced":
        return None
    return compute_sample_weight("balanced", list(y))


def fit_pipeline(params: dict, texts, labels, n_jobs: int, random_state: int, what: str) -> Pipeline:
    """Builds and trains the complete pipeline of TF-IDF features and Random Forest.

    This function creates the feature extractor and the forest from the given parameters, fits both on the texts
    and logs the training time.

    Args:
        params (dict): The hyperparameters for features and forest.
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
        ("features", build_features(params["char_ngram_max"], min_df=params["min_df"])),
        ("rf", make_forest(params, n_jobs, random_state))
    ])
    model.fit(texts, labels, rf__sample_weight=balanced_weights(params, labels))
    log.info("Training auf %s: %.1f s", what, time.perf_counter() - start)
    return model


def score(metrics: dict, metric: str) -> tuple[float, float]:
    """Returns the sort key for comparing configurations.

    The selection metric is compared first; in case of a tie, Top-1 accuracy decides.

    Args:
        metrics (dict): The evaluation metrics of a configuration.
        metric (str): The name of the selection metric.

    Returns:
        tuple[float, float]: The selection metric and the Top-1 accuracy.
    """
    return metrics[metric], metrics["top1"]


def explicit_class_weight(class_weight, y):
    """Converts the class_weight preset 'balanced' into an explicit dictionary.

    The weights are computed on the full training data and are identical to the preset,
    but avoid sklearn's special handling of presets in combination with warm_start.

    Args:
        class_weight: The class_weight setting (e.g. 'balanced', None or a dict).
        y: The labels of the training examples.

    Returns:
        dict | None: A mapping from class to weight, or the unchanged class_weight if it is not 'balanced'.
    """
    if class_weight != "balanced":
        return class_weight
    classes = np.unique(np.asarray(y))
    weights = compute_class_weight("balanced", classes=classes, y=np.asarray(y))

    return dict(zip(classes.tolist(), weights.tolist()))


# ---------------------------------------------------------------- Search (worker)
def grow_forest(params, X_train, y_train, X_val, y_val, n_jobs, random_state, step, max_trees, patience, metric):
    """Grows the forest step by step via warm_start until the validation score stagnates.

    In each step, `step` trees are added and the forest is evaluated on the validation data. The search stops
    after `patience` steps without improvement or when `max_trees` is reached.

    Args:
        params (dict): The hyperparameters of the forest.
        X_train: The TF-IDF features of the training data.
        y_train: The labels of the training data.
        X_val: The TF-IDF features of the validation data.
        y_val: The labels of the validation data.
        n_jobs (int): The number of parallel jobs.
        random_state (int): The random seed for reproducibility.
        step (int): The number of trees added per step.
        max_trees (int): The maximum number of trees.
        patience (int): The number of steps without improvement before stopping.
        metric (str): The name of the selection metric.

    Returns:
        tuple: The best number of trees, the metrics for this number and the history as a list of [n_trees, score].
    """
    rf = make_forest({**params, "n_estimators": step}, n_jobs, random_state, warm_start=True)
    best_n, best_metrics, bad, history = 0, None, 0, []
    for n in range(step, max_trees + 1, step):
        rf.set_params(n_estimators=n)
        rf.fit(X_train, y_train, sample_weight=balanced_weights(params, y_train))
        metrics = compute_metrics(rf, X_val, y_val)
        history.append([n, metrics[metric]])
        if best_metrics is None or score(metrics, metric) > score(best_metrics, metric):
            best_n, best_metrics, bad = n, metrics, 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best_n, best_metrics, history


def evaluate_config(params, feature_file, y_train, y_val, n_jobs, random_state, auto, metric, result_file):
    """Trains and evaluates a single hyperparameter configuration.

    This function loads the cached features, trains the forest (either with a fixed number of trees or via grow_forest),
    evaluates it on the validation data and writes the result atomically to disk. The model itself is discarded;
    only the metrics are returned.

    Args:
        params (dict): The hyperparameters of the configuration.
        feature_file (str): The path to the cached TF-IDF features (X_train, X_val).
        y_train: The labels of the training data.
        y_val: The labels of the validation data.
        n_jobs (int): The number of parallel jobs.
        random_state (int): The random seed for reproducibility.
        auto (tuple | None): (step, max_trees, patience) for automatic tree count, or None for a fixed n_estimators.
        metric (str): The name of the selection metric.
        result_file (str): The path of the JSON file the result is written to.

    Returns:
        dict: The result with the parameters, validation metrics, runtime and optionally the tree history.
    """
    X_train, X_val = joblib.load(feature_file)
    start = time.perf_counter()
    history = None
    with warnings.catch_warnings():
        # class_weight presets + warm_start: known sklearn warning, harmless here
        warnings.filterwarnings("ignore", message="class_weight presets", category=UserWarning)
        if auto:
            n_trees, metrics, history = grow_forest(params, X_train, y_train, X_val, y_val, n_jobs, random_state, *auto, metric)
        else:
            rf = make_forest(params, n_jobs, random_state).fit(X_train, y_train, sample_weight=balanced_weights(params, y_train))
            n_trees, metrics = params["n_estimators"], compute_metrics(rf, X_val, y_val)
            del rf
    result = {
        "params": {**params, "n_estimators": n_trees},
        "val": metrics,
        "seconds": round(time.perf_counter() - start, 1)
    }

    if history:
        result["trees_history"] = history
    tmp = Path(result_file + ".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    tmp.replace(result_file)  # atomic: no partial result after an abort
    return result


# ---------------------------------------------------------------- Search (control)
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


def cached_features(c: int, min_df: int, train_texts, val_texts, cache: Path) -> Path:
    """Computes the TF-IDF features once per (char_ngram_max, min_df) and stores them on disk.

    If the features already exist in the cache, only the path is returned. Otherwise, the training features are
    stored as float32/CSC (for training) and the validation features as float32/CSR (for prediction).

    Args:
        c (int): The maximum length of the character n-grams.
        min_df (int): The minimum number of examples an n-gram must occur in.
        train_texts: The texts of the training data.
        val_texts: The texts of the validation data.
        cache (Path): The cache directory.

    Returns:
        Path: The path to the cached features.
    """
    path = cache / f"tfidf_c{c}_mdf{min_df}.joblib"
    if path.exists():
        log.info("TF-IDF (char_ngram_max=%d, min_df=%d) aus Cache: %s", c, min_df, path)
        return path
    start = time.perf_counter()
    features = build_features(c, min_df=min_df)
    # float32/CSC for training, float32/CSR for prediction: the way the forest needs them internally
    X_train = features.fit_transform(train_texts).astype(np.float32).tocsc()
    X_val = features.transform(val_texts).astype(np.float32).tocsr()
    tmp = path.with_name(path.name + ".tmp")
    joblib.dump((X_train, X_val), tmp)
    tmp.replace(path)
    log.info("TF-IDF (char_ngram_max=%d, min_df=%d): %d Merkmale, %.1f s", c, min_df, X_train.shape[1], time.perf_counter() - start)
    return path


def log_result(i: int, total: int, result: dict, metric: str) -> None:
    """Logs the parameters and validation metrics of a configuration.

    Args:
        i (int): The position of the configuration.
        total (int): The total number of configurations.
        result (dict): The result of the configuration.
        metric (str): The name of the selection metric.
    """
    p, m = result["params"], result["val"]
    log.info(
        "[%d/%d] c=%d mdf=%d n=%d depth=%s leaf=%d mf=%s cw=%s | %s=%.4f top1=%.4f top3=%.4f top5=%.4f | %.1f s%s",
        i, total, p["char_ngram_max"], p["min_df"], p["n_estimators"], p["max_depth"],
        p["min_samples_leaf"], p["max_features"], p["class_weight"], metric, m[metric], m["top1"], m["top3"], m["top5"],
        result["seconds"], " (Cache)" if result.get("cached") else ""
    )


def grid_search(args, train, val, n_jobs: int) -> tuple[dict, list[dict]]:
    """Performs a grid search over the hyperparameters and selects the best configuration.

    This function builds all combinations of the grid parameters, computes the TF-IDF features per
    (char_ngram_max, min_df) once, reuses cached results from earlier runs and evaluates the remaining
    configurations on the validation data.

    Args:
        args: The parsed command-line arguments.
        train: The training data (texts, labels, group names).
        val: The validation data (texts, labels, group names).
        n_jobs (int): The number of parallel jobs.

    Returns:
        tuple[dict, list[dict]]: The parameters of the best configuration and all results, sorted by score.
    """
    grid = {
        "char_ngram_max": args.char_ngram_max,
        "min_df": args.min_df,
        "max_depth": args.max_depth,
        "min_samples_leaf": args.min_samples_leaf,
        "max_features": args.max_features,
        "class_weight": args.class_weight
    }
    if not args.auto_trees:
        grid["n_estimators"] = args.n_estimators
    configs = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    auto = (args.tree_step, args.max_trees, args.patience) if args.auto_trees else None

    # Cache per data version: features and every single result are stored on disk
    cache = Path(args.cache_dir) / data_fingerprint(args.train, args.val)
    cache.mkdir(parents=True, exist_ok=True)
    feature_files = {(c, m): cached_features(c, m, train[0], val[0], cache) for c in args.char_ngram_max for m in args.min_df}

    results, todo = [], []
    for params in configs:
        key_data = {"params": params, "auto": auto, "seed": args.random_state}
        if auto:  # metric controls stopping and tree count -> belongs in the key
            key_data["metric"] = args.metric
        key = json.dumps(key_data, sort_keys=True)
        result_file = cache / f"result_{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"
        if result_file.exists():
            results.append({**json.loads(result_file.read_text(encoding="utf-8")), "cached": True})
        else:
            todo.append((params, str(result_file)))

    total = len(configs)
    log.info("Hyperparameter-Suche: %d Konfigurationen (%d aus Cache), %d Kerne", total, len(results), n_jobs)
    for i, r in enumerate(results, 1):
        log_result(i, total, r, args.metric)

    y_train, y_val = list(train[1]), list(val[1])
    for p, f in todo:
        result = evaluate_config(
            p, str(feature_files[(p["char_ngram_max"], p["min_df"])]),
            y_train, y_val, n_jobs, args.random_state,
            auto, args.metric, f
        )
        results.append(result)
        log_result(len(results), total, result, args.metric)

    results.sort(key=lambda r: score(r["val"], args.metric), reverse=True)
    best = results[0]
    log.info("Beste Konfiguration: %s (%s=%.4f, top1=%.4f)", best["params"], args.metric, best["val"][args.metric], best["val"]["top1"])
    return best["params"], results


# ---------------------------------------------------------------- Subcommands
def cmd_train(args) -> None:
    """Trains, evaluates and saves the Random Forest model.

    This function reads the data, determines the hyperparameters (via grid search or from a previous run),
    trains the model on the training data, calibrates the temperature on the validation data, optionally
    retrains on training and validation data, evaluates on the test data and saves the model with its metadata.

    Args:
        args: The parsed command-line arguments.

    Raises:
        SystemExit: If --max-trees is smaller than --tree-step or parameters are missing in --params-from.
    """
    if args.auto_trees and args.max_trees < args.tree_step:
        raise SystemExit("--max-trees muss >= --tree-step sein.")
    n_jobs = resolve_n_jobs(args.n_jobs)
    train, val, test = (read_data(p) for p in (args.train, args.val, args.test))

    # Group names for display only (first occurrence, training first)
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
        if args.auto_trees:
            log.warning("--auto-trees wird mit --params-from ignoriert (n_estimators=%d).", params["n_estimators"])
        log.info("Parameter aus %s (ohne Suche): %s", args.params_from, params)
        search_results = []
    else:
        params, search_results = grid_search(args, train, val, n_jobs)

    # Model on training data only: provides T and the validation metrics
    model = fit_pipeline(params, train[0], train[1], n_jobs, args.random_state, "Training")
    train_metrics = compute_metrics(model, train[0], train[1])
    temperature = fit_temperature(model, val[0], val[1])
    val_metrics = compute_metrics(model, val[0], val[1])
    thresholds_val = threshold_table(model, val[0], val[1], temperature)
    log.info("Temperatur T = %.4f (auf Validierung, Modell nur Training)", temperature)
    if args.refit_train_val:
        del model  # free memory before the final model is built
        model = fit_pipeline(params, train[0] + val[0], train[1] + val[1], n_jobs, args.random_state, "Training + Validierung")

    # Test data: used only once, exclusively for the final model
    test_metrics = compute_metrics(model, test[0], test[1])
    calibration = calibration_report(model, test[0], test[1], temperature)
    thresholds_test = threshold_table(model, test[0], test[1], temperature)

    val_name = "Validierung (Modell nur Training)" if args.refit_train_val else "Validierung"
    print("\n" + format_metrics({"Training": train_metrics, val_name: val_metrics, "Test": test_metrics}))
    print("\n" + format_calibration(calibration) + "\n")
    print(format_thresholds(thresholds_val, "Schwellenwerte Validierung (zur Auswahl)") + "\n")
    print(format_thresholds(thresholds_test, "Schwellenwerte Test (zur Bestätigung)") + "\n")

    metadata = {
        "algorithm": "random_forest",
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
        "auto_trees": args.auto_trees and not args.params_from,
        "refit_train_val": args.refit_train_val,
        "random_state": args.random_state,
        "temperature": temperature,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "calibration_test": calibration,
        "thresholds_val": thresholds_val,
        "thresholds_test": thresholds_test,
        "search_results": search_results,
    }
    save_model(args.model, model, model.classes_, group_names, temperature, metadata)


def max_features_arg(value: str) -> str | int | float | None:
    """Parses a value for --max-features.

    Accepted are 'sqrt', 'log2', 'none', a positive integer (absolute number of features)
    or a float in (0, 1] (fraction of features).

    Args:
        value (str): The command-line value.

    Returns:
        str | int | float | None: The parsed value.

    Raises:
        argparse.ArgumentTypeError: If the fraction is not in the range (0, 1].
    """
    v = value.lower()
    if v in ("sqrt", "log2"):
        return v
    if v == "none":
        return None
    try:
        return positive_int(v)
    except ValueError:
        x = float(v)
        if not 0 < x <= 1:
            raise argparse.ArgumentTypeError("Anteil muss in (0, 1] liegen")
        return x


def none_or_int(value: str) -> int | None:
    """Parses a positive integer or 'none'.

    Args:
        value (str): The command-line value.

    Returns:
        int | None: The parsed integer, or None for 'none'.
    """
    return None if value.lower() == "none" else positive_int(value)


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser for training the Random Forest.

    Extends the common training parser with the Random Forest specific grid and auto-trees options.

    Returns:
        argparse.ArgumentParser: The configured argument parser.
    """
    p = get_train_parser("Train a Random Forest", "rf")
    p.add_argument("--n-estimators", type=positive_int, nargs="+", default=[200, 500], help="Grid: Anzahl Bäume (entfällt mit --auto-trees)")
    p.add_argument("--auto-trees", action="store_true", help="Baumanzahl per warm_start bestimmen statt aus dem Grid")
    p.add_argument("--max-trees", type=positive_int, default=1000, help="Höchstzahl Bäume bei --auto-trees")
    p.add_argument("--min-df", type=positive_int, nargs="+", default=[2], help="Grid: Zeichen-n-Gramme müssen in mindestens so vielen Beispielen vorkommen")
    p.add_argument("--max-depth", type=none_or_int, nargs="+", default=[None, 60], help="Grid: maximale Baumtiefe ('none' = unbegrenzt)")
    p.add_argument("--max-features", type=max_features_arg, nargs="+", default=["sqrt"], help="Grid: Merkmale pro Split ('sqrt', 'log2', 'none' = alle, Ganzzahl = Anzahl, Kommazahl in (0, 1] = Anteil)")
    p.add_argument("--min-samples-leaf", type=positive_int, nargs="+", default=[1, 2], help="Grid: minimale Beispiele pro Blatt")
    p.add_argument("--tree-step", type=positive_int, default=100, help="Bäume pro Schritt bei --auto-trees")
    p.add_argument("--patience", type=positive_int, default=2, help="Schritte ohne Verbesserung bis zum Abbruch bei --auto-trees")
    p.set_defaults(func=cmd_train)

    return p


def main() -> None:
    """Entry point: sets up logging, parses the arguments and runs the selected command."""
    setup_logging()
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
