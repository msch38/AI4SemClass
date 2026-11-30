"""Lineare SVM (One-vs-Rest): Begriffe Sachgruppen zuordnen – Training und Inferenz."""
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
MAX_ITER = 5000  # liblinear-Standard (1000) reicht bei großem C oft nicht
set_mode("svm")


# ---------------------------------------------------------------- Modellbau
def make_svm(params: dict, n_jobs: int, random_state: int) -> OneVsRestClassifier:
    # Ein binäres Teilproblem je Sachgruppe, parallel auf n_jobs Kernen.
    # class_weight wirkt je Teilproblem ("Sachgruppe gegen Rest").
    return OneVsRestClassifier(
        LinearSVC(
            C=params["C"], class_weight=params["class_weight"], dual="auto",
            max_iter=MAX_ITER, random_state=random_state
        ), n_jobs=n_jobs)


def fit_pipeline(params: dict, texts, labels, n_jobs: int, random_state: int, what: str) -> Pipeline:
    start = time.perf_counter()
    model = Pipeline([
        ("features", build_features(**feature_params(params))),
        ("svm", make_svm(params, n_jobs, random_state))
    ])
    model.fit(texts, labels)
    log.info("Training auf %s: %.1f s", what, time.perf_counter() - start)
    return model


def score(metrics: dict, metric: str) -> tuple[float, float]:
    """Auswahlmetrik, bei Gleichstand entscheidet Top-1."""
    return metrics[metric], metrics["top1"]


# ---------------------------------------------------------------- Suche
def data_fingerprint(*paths) -> str:
    h = hashlib.sha1()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:12]


def evaluate_config(params, X_train, y_train, X_val, y_val, n_jobs, random_state) -> dict:
    """Eine Konfiguration auf Training trainieren und auf Validierung bewerten."""
    start = time.perf_counter()
    clf = make_svm(params, n_jobs, random_state).fit(X_train, y_train)
    return {
        "params": params,
        "val": compute_metrics(clf, X_val, y_val),
        "seconds": round(time.perf_counter() - start, 1)
    }


def describe_features(params: dict) -> str:
    p = feature_params(params)
    return (f"c={p['char_ngram_min']}-{p['char_ngram_max']} w=1-{p['word_ngram_max']} "
            f"df={p['min_df']} {p['analyzer']}")


def cache_params(params: dict) -> dict:
    """Standardwerte der Merkmale weglassen: Ergebnisse früherer Läufe bleiben im Cache gültig."""
    return {k: v for k, v in params.items() if not (k in FEATURE_DEFAULTS and v == FEATURE_DEFAULTS[k])}


def log_result(i: int, total: int, result: dict, metric: str) -> None:
    p, m = result["params"], result["val"]
    log.info("[%d/%d] %s C=%g cw=%s | %s=%.4f top1=%.4f top3=%.4f top5=%.4f | %.1f s%s", i, total,
             describe_features(p), p["C"], p["class_weight"], metric, m[metric], m["top1"], m["top3"], m["top5"],
             result["seconds"], " (Cache)" if result.get("cached") else "")


def grid_search(args, train, val, n_jobs: int) -> tuple[dict, list[dict]]:
    # Merkmals-Parameter als äußere Schleifen: TF-IDF wird pro Kombination genau einmal berechnet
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
            if fkey not in features:  # nur die Merkmale der aktuellen Kombination im Speicher
                start = time.perf_counter()
                vec = build_features(**feature_params(params))
                features = {fkey: (vec.fit_transform(train[0]), vec.transform(val[0]))}
                log.info("TF-IDF (%s): %d Merkmale, %.1f s", describe_features(params), features[fkey][0].shape[1], time.perf_counter() - start)
            X_train, X_val = features[fkey]
            result = evaluate_config(params, X_train, train[1], X_val, val[1], n_jobs, args.random_state)
            tmp = result_file.with_name(result_file.name + ".tmp")
            tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            tmp.replace(result_file)  # atomar: kein halbes Ergebnis nach einem Abbruch
        results.append(result)
        log_result(i, len(configs), result, args.metric)

    results.sort(key=lambda r: score(r["val"], args.metric), reverse=True)
    best = results[0]
    log.info("Beste Konfiguration: %s (%s=%.4f, top1=%.4f)", best["params"], args.metric, best["val"][args.metric], best["val"]["top1"])
    return best["params"], results


def cmd_train(args) -> None:
    if args.oof_calibration and not args.refit_train_val:
        raise SystemExit("--oof-calibration erfordert --refit-train-val.")

    n_jobs = resolve_n_jobs(args.n_jobs)
    train, val, test = (read_data(p) for p in (args.train, args.val, args.test))

    # Gruppennamen nur für die Anzeige (erstes Vorkommen, Training zuerst)
    group_names: dict[str, str] = {}
    for data in (train, val, test):
        for label, name in data[2].items():
            group_names.setdefault(label, name)
    warn_unseen_labels(train[1], val[1], "Validierung")
    warn_unseen_labels(train[1], test[1], "Test")

    if args.params_from:
        params = load_best_params(args.params_from)
        params = {**params, **feature_params(params)}  # ältere Dateien ohne Merkmals-Parameter
        missing = PARAM_KEYS - params.keys()
        if missing:
            raise SystemExit(f"In {args.params_from} fehlen Parameter: {sorted(missing)}")
        log.info("Parameter aus %s (ohne Suche): %s", args.params_from, params)
        search_results = []
    else:
        params, search_results = grid_search(args, train, val, n_jobs)

    # Modell nur auf Training: liefert T und die Validierungsmetriken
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

    # Testdaten: einziger Einsatz, ausschließlich für das finale Modell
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
    setup_logging()
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
