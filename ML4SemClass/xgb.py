"""XGBoost (automatisch GPU, sonst CPU): Begriffe Sachgruppen zuordnen."""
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
    format_calibration, format_metrics, format_thresholds, load_best_params, load_model,
    predict_top_k, print_predictions, read_data, read_input_lines, resolve_n_jobs,
    save_model, save_predictions_csv, setup_logging, threshold_table, warn_unseen_labels,
    positive_int, positive_float, ngram_max, class_weight_arg, set_mode,
)
from __argparse__ import *

log = logging.getLogger("xgb")
# METRICS = ("top1", "top3", "top5", "top10", "f1_macro")
PARAM_KEYS = {"max_depth", "learning_rate", "colsample", "min_child_weight", "class_weight", "char_ngram_max", "n_estimators"}
LEGACY_PARAMS = {"subsample": 1.0, "reg_lambda": 1.0, "reg_alpha": 0.0}
set_mode("xgb")


# ---------------------------------------------------------------- Gerät / Modellbau
def cuda_device_count() -> int:
    """Anzahl NVIDIA-GPUs laut Treiber (0, wenn kein Treiber oder keine GPU vorhanden)."""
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
    """'cuda' nur, wenn eine NVIDIA-GPU vorhanden ist und XGBoost dort tatsächlich trainiert."""
    if not xgb.build_info().get("USE_CUDA") or cuda_device_count() == 0:
        return "cpu"
    try:
        bst = xgb.train({"device": "cuda", "tree_method": "hist", "verbosity": 0},
                        xgb.DMatrix(np.array([[0.0], [1.0]]), label=[0, 1]),
                        num_boost_round=1)
    except xgb.core.XGBoostError:
        return "cpu"
    # XGBoost weicht ohne nutzbare GPU teils still auf die CPU aus -> tatsächliches Gerät prüfen
    device = json.loads(bst.save_config())["learner"]["generic_param"].get("device", "cpu")
    return "cuda" if device.startswith("cuda") else "cpu"


def make_xgb(params: dict, n_estimators: int, device: str, n_jobs: int, random_state: int, early_stopping: int | None = None) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        n_estimators=n_estimators, max_depth=params["max_depth"],
        learning_rate=params["learning_rate"], objective="multi:softprob",
        colsample_bytree=params["colsample"], min_child_weight=params["min_child_weight"],
        subsample=params["subsample"], reg_lambda=params["reg_lambda"], reg_alpha=params["reg_alpha"],
        eval_metric="mlogloss", tree_method="hist", device=device,
        early_stopping_rounds=early_stopping, n_jobs=n_jobs, random_state=random_state
    )


def encode(classes: np.ndarray, labels) -> np.ndarray:
    """Sachgruppen -> 0..K-1 (XGBoost verlangt fortlaufende Klassennummern)."""
    return np.searchsorted(classes, np.asarray(labels))


def sample_weights(params: dict, labels):
    """class_weight='balanced' als sample_weight (XGBoost kennt kein class_weight)."""
    if params["class_weight"] != "balanced":
        return None
    return compute_sample_weight("balanced", list(labels))


def fit_pipeline(params: dict, texts, labels, device: str, n_jobs: int, random_state: int,
                 what: str) -> tuple[Pipeline, np.ndarray]:
    """Feste Baumanzahl (aus der Suche); liefert Modell und Sachgruppen in Spaltenreihenfolge."""
    start = time.perf_counter()
    classes = np.unique(labels)
    model = Pipeline([("features", build_features(params["char_ngram_max"])),
                      ("xgb", make_xgb(params, params["n_estimators"], device, n_jobs,
                                       random_state))])
    model.fit(texts, encode(classes, labels), xgb__sample_weight=sample_weights(params, labels))
    model.set_params(xgb__device="cpu")  # Vorhersage auf der CPU, wo die Daten liegen
    log.info("Training auf %s: %d Runden, %.1f s", what, params["n_estimators"],
             time.perf_counter() - start)
    return model, classes


def score(metrics: dict, metric: str) -> tuple[float, float]:
    """Auswahlmetrik, bei Gleichstand entscheidet Top-1."""
    return metrics[metric], metrics["top1"]


# ---------------------------------------------------------------- Suche
def data_fingerprint(*paths) -> str:
    h = hashlib.sha1()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:12]


def evaluate_config(params, X_train, y_train, X_val, y_val, classes, device, n_jobs,
                    args) -> dict:
    """Eine Konfiguration mit Early Stopping trainieren und auf Validierung bewerten.
    Zusätzlich: mlogloss je Runde auf Trainingsstichprobe und Validierung (Lernkurve)."""
    start = time.perf_counter()
    known = np.isin(y_val, classes)  # Early Stopping nur mit bekannten Sachgruppen
    rng = np.random.default_rng(args.random_state)
    sample = rng.choice(X_train.shape[0], min(X_train.shape[0], X_val.shape[0]), replace=False)
    y_train_enc = encode(classes, y_train)
    clf = make_xgb(params, args.max_rounds, device, n_jobs, args.random_state,
                   early_stopping=args.early_stopping)
    # Reihenfolge wichtig: Early Stopping nutzt den LETZTEN Eintrag (Validierung)
    clf.fit(X_train, y_train_enc, sample_weight=sample_weights(params, y_train),
            eval_set=[(X_train[sample], y_train_enc[sample]),
                      (X_val[known], encode(classes, y_val[known]))], verbose=False)
    curves = clf.evals_result()
    clf.set_params(device="cpu")
    metrics = compute_metrics(clf, X_val, y_val, classes)  # nutzt die beste Runde
    return {"params": {**params, "n_estimators": clf.best_iteration + 1}, "val": metrics,
            "rounds_history": {"train": curves["validation_0"]["mlogloss"],
                               "val": curves["validation_1"]["mlogloss"]},
            "seconds": round(time.perf_counter() - start, 1)}


def log_result(i: int, total: int, result: dict, metric: str) -> None:
    p, m = result["params"], result["val"]
    log.info("[%d/%d] c=%d depth=%d lr=%g cs=%g ss=%g mcw=%g l2=%g l1=%g cw=%s n=%d | "
             "%s=%.4f top1=%.4f top3=%.4f top5=%.4f | %.1f s%s",
             i, total, p["char_ngram_max"], p["max_depth"], p["learning_rate"], p["colsample"],
             p["subsample"], p["min_child_weight"], p["reg_lambda"], p["reg_alpha"],
             p["class_weight"], p["n_estimators"], metric, m[metric], m["top1"], m["top3"],
             m["top5"], result["seconds"], " (Cache)" if result.get("cached") else "")

def cache_params(params: dict) -> dict:
    """Werte, die dem alten Verhalten entsprechen, aus dem Schlüssel lassen (siehe LEGACY_PARAMS)."""
    return {k: v for k, v in params.items() if k not in LEGACY_PARAMS or v != LEGACY_PARAMS[k]}

def grid_search(args, train, val, device: str, n_jobs: int) -> tuple[dict, list[dict]]:
    # char_ngram_max als äußere Schleife: TF-IDF wird pro Wert genau einmal berechnet
    grid = {
        "char_ngram_max": args.char_ngram_max,  # äußere Schleife: TF-IDF pro Wert nur einmal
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
            # alte Ergebnisse kennen die neuen Parameter nicht -> Werte der Konfiguration ergänzen
            result = {**cached, "params": {**params, **cached["params"]}, "cached": True}
        else:
            c = params["char_ngram_max"]
            if c not in features:  # nur die Merkmale des aktuellen c-Werts im Speicher
                start = time.perf_counter()
                vec = build_features(c)
                # float32/CSR: so verarbeitet XGBoost die Daten intern
                features = {c: (vec.fit_transform(train[0]).astype(np.float32).tocsr(),
                                vec.transform(val[0]).astype(np.float32).tocsr())}
                log.info("TF-IDF (char_ngram_max=%d): %d Merkmale, %.1f s", c,
                         features[c][0].shape[1], time.perf_counter() - start)
            X_train, X_val = features[c]
            result = evaluate_config(params, X_train, train[1], X_val, y_val, classes, device,
                                     n_jobs, args)
            tmp = result_file.with_name(result_file.name + ".tmp")
            tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            tmp.replace(result_file)  # atomar: kein halbes Ergebnis nach einem Abbruch
        results.append(result)
        log_result(i, len(configs), result, args.metric)

    results.sort(key=lambda r: score(r["val"], args.metric), reverse=True)
    best = results[0]
    log.info("Beste Konfiguration: %s (%s=%.4f, top1=%.4f)", best["params"], args.metric,
             best["val"][args.metric], best["val"]["top1"])
    return best["params"], results


# ---------------------------------------------------------------- Unterbefehle
def cmd_train(args) -> None:
    n_jobs = resolve_n_jobs(args.n_jobs)
    device = detect_device()
    log.info("XGBoost %s, Gerät: %s", xgb.__version__, device)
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
        missing = PARAM_KEYS - params.keys()
        if missing:
            raise SystemExit(f"In {args.params_from} fehlen Parameter: {sorted(missing)}")
        for key in LEGACY_PARAMS:  # ältere Dateien: fehlende Werte aus den Aufrufparametern
            if key not in params:
                params[key] = getattr(args, key)[0]
                log.info("%s fehlt in %s – nehme Aufrufparameter: %s", key, args.params_from, params[key])
        log.info("Parameter aus %s (ohne Suche): %s", args.params_from, params)
        search_results = []
    else:
        params, search_results = grid_search(args, train, val, device, n_jobs)

    # Modell nur auf Training: liefert T und die Validierungsmetriken
    model, classes = fit_pipeline(params, train[0], train[1], device, n_jobs, args.random_state, "Training")
    train_metrics = compute_metrics(model, train[0], train[1], classes)
    temperature = fit_temperature(model, val[0], val[1], classes)
    val_metrics = compute_metrics(model, val[0], val[1], classes)
    thresholds_val = threshold_table(model, val[0], val[1], temperature, classes)
    log.info("Temperatur T = %.4f (auf Validierung, Modell nur Training)", temperature)
    if args.refit_train_val:
        model, classes = fit_pipeline(params, train[0] + val[0], train[1] + val[1], device,
                                      n_jobs, args.random_state, "Training + Validierung")

    # Testdaten: einziger Einsatz, ausschließlich für das finale Modell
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


def cmd_predict(args) -> None:
    bundle = load_model(args.model)
    model, names = bundle["model"], bundle["group_names"]
    classes, temperature = bundle["classes"], bundle["temperature"]
    log.info("Modell %s geladen (%d Sachgruppen, T = %.4f)", args.model, len(classes),
             temperature)

    def run(texts):
        return predict_top_k(model, texts, args.top_k, classes, temperature)

    if args.text or args.input:
        texts = args.text or read_input_lines(args.input)
        results = run(texts)
        if args.output:
            save_predictions_csv(args.output, texts, results, names)
        else:
            print_predictions(texts, results, names)
        return

    if args.output:
        log.warning("--output gilt nur mit --text/--input; interaktiv wird nur angezeigt.")
    print("Interaktiver Modus – leere Eingabe beendet.")
    while True:
        try:
            text = input("\nBegriff: ").strip()
        except EOFError:
            break
        if not text:
            break
        print_predictions([text], run([text]), names)


# ---------------------------------------------------------------- Kommandozeile


def fraction(value: str) -> float:
    x = float(value)
    if not 0 < x <= 1:
        raise argparse.ArgumentTypeError("muss in (0, 1] liegen")
    return x

def non_negative_float(value: str) -> float:
    x = float(value)
    if x < 0:
        raise argparse.ArgumentTypeError("muss >= 0 sein")
    return x

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="")
    sub = parser.add_subparsers(dest="command", required=True)

    t = get_train_parser(sub, "xgb")
    t.add_argument("--max-depth", type=positive_int, nargs="+", default=[4, 6], help="Grid: maximale Baumtiefe")
    t.add_argument("--learning-rate", type=positive_float, nargs="+", default=[0.1, 0.3], help="Grid: Lernrate")
    t.add_argument("--colsample", type=fraction, nargs="+", default=[1.0], help="Grid: Anteil der Merkmale je Baum (colsample_bytree)")
    t.add_argument("--subsample", type=fraction, nargs="+", default=[1.0], help="Grid: Anteil der Trainingsbeispiele je Baum")
    t.add_argument("--reg-lambda", type=non_negative_float, nargs="+", default=[1.0], help="Grid: L2-Regularisierung der Blattwerte")
    t.add_argument("--reg-alpha", type=non_negative_float, nargs="+", default=[0.0], help="Grid: L1-Regularisierung der Blattwerte")
    t.add_argument("--min-child-weight", type=positive_float, nargs="+", default=[1.0], help="Grid: minimales Gewicht je Blatt")
    t.add_argument("--max-rounds", type=positive_int, default=500, help="Höchstzahl Boosting-Runden je Konfiguration")
    t.add_argument("--early-stopping", type=positive_int, default=20, help="Runden ohne Verbesserung (mlogloss auf Validierung) bis zum Abbruch")
    t.set_defaults(func=cmd_train)

    p = get_predict_parser(sub, "xgb")
    p.set_defaults(func=cmd_predict)
    return parser


def main() -> None:
    setup_logging()
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
