"""Random Forest: Begriffe Sachgruppen zuordnen – Training und Inferenz."""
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
    format_calibration, format_metrics, format_thresholds, load_best_params, load_model,
    predict_top_k, print_predictions, read_data, read_input_lines, resolve_n_jobs,
    save_model, save_predictions_csv, setup_logging, threshold_table, warn_unseen_labels,
    positive_int, ngram_max, class_weight_arg, set_mode,
)
from __argparse__ import *

log = logging.getLogger("rf")
PARAM_KEYS = {"n_estimators", "max_depth", "min_samples_leaf", "class_weight", "char_ngram_max"}
set_mode("rf")


# ---------------------------------------------------------------- Modellbau
def make_forest(params: dict, n_jobs: int, random_state: int, warm_start: bool = False) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        min_samples_leaf=params["min_samples_leaf"],
        max_features=params["max_features"],
        class_weight=None if params["class_weight"] == "balanced" else params["class_weight"],
        n_jobs=n_jobs, random_state=random_state, warm_start=warm_start
    )


def balanced_weights(params: dict, y):
    """sklearn 1.9.1: class_weight='balanced' scheitert bei String-Labels.
    Gleichwertiger Ersatz: dieselben Gewichte als sample_weight."""
    if params["class_weight"] != "balanced":
        return None
    return compute_sample_weight("balanced", list(y))


def fit_pipeline(params: dict, texts, labels, n_jobs: int, random_state: int, what: str) -> Pipeline:
    start = time.perf_counter()
    model = Pipeline([
        ("features", build_features(params["char_ngram_max"], min_df=params["min_df"])),
        ("rf", make_forest(params, n_jobs, random_state))
    ])
    model.fit(texts, labels, rf__sample_weight=balanced_weights(params, labels))
    log.info("Training auf %s: %.1f s", what, time.perf_counter() - start)
    return model


def score(metrics: dict, metric: str) -> tuple[float, float]:
    """Auswahlmetrik, bei Gleichstand entscheidet Top-1."""
    return metrics[metric], metrics["top1"]


def explicit_class_weight(class_weight, y):
    """'balanced' als festes Dict auf den vollen Trainingsdaten – identisch zum Preset,
    vermeidet aber den warm_start-Sonderweg von sklearn."""
    if class_weight != "balanced":
        return class_weight
    classes = np.unique(np.asarray(y))
    weights = compute_class_weight("balanced", classes=classes, y=np.asarray(y))

    return dict(zip(classes.tolist(), weights.tolist()))


# ---------------------------------------------------------------- Suche (Worker)
def grow_forest(params, X_train, y_train, X_val, y_val, n_jobs, random_state, step, max_trees, patience, metric):
    """Bäume per warm_start schrittweise ergänzen, bis die Validierung stagniert."""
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
    """Eine Konfiguration: trainieren, auf Validierung bewerten, Ergebnis auf Platte schreiben.
    Das Modell wird verworfen – zurück gehen nur die Metriken."""
    X_train, X_val = joblib.load(feature_file)
    start = time.perf_counter()
    history = None
    with warnings.catch_warnings():
        # class_weight-Presets + warm_start: bekannte, hier unkritische sklearn-Warnung
        warnings.filterwarnings("ignore", message="class_weight presets", category=UserWarning)
        if auto:
            n_trees, metrics, history = grow_forest(params, X_train, y_train, X_val, y_val,
                                                    n_jobs, random_state, *auto, metric)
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
    tmp.replace(result_file)  # atomar: kein halbes Ergebnis nach einem Abbruch
    return result


# ---------------------------------------------------------------- Suche (Steuerung)
def data_fingerprint(*paths) -> str:
    h = hashlib.sha1()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:12]


def cached_features(c: int, min_df: int, train_texts, val_texts, cache: Path) -> Path:
    """TF-IDF einmal pro (char_ngram_max, min_df) berechnen und auf Platte ablegen."""
    path = cache / f"tfidf_c{c}_mdf{min_df}.joblib"
    if path.exists():
        log.info("TF-IDF (char_ngram_max=%d, min_df=%d) aus Cache: %s", c, min_df, path)
        return path
    start = time.perf_counter()
    features = build_features(c, min_df=min_df)
    # float32/CSC fürs Training, float32/CSR für die Vorhersage: so wie der Forest sie intern braucht
    X_train = features.fit_transform(train_texts).astype(np.float32).tocsc()
    X_val = features.transform(val_texts).astype(np.float32).tocsr()
    tmp = path.with_name(path.name + ".tmp")
    joblib.dump((X_train, X_val), tmp)
    tmp.replace(path)
    log.info("TF-IDF (char_ngram_max=%d, min_df=%d): %d Merkmale, %.1f s", c, min_df, X_train.shape[1], time.perf_counter() - start)
    return path


def log_result(i: int, total: int, result: dict, metric: str) -> None:
    p, m = result["params"], result["val"]
    log.info(
        "[%d/%d] c=%d mdf=%d n=%d depth=%s leaf=%d mf=%s cw=%s | %s=%.4f top1=%.4f top3=%.4f top5=%.4f | %.1f s%s",
        i, total, p["char_ngram_max"], p["min_df"], p["n_estimators"], p["max_depth"],
        p["min_samples_leaf"], p["max_features"], p["class_weight"], metric, m[metric], m["top1"], m["top3"], m["top5"],
        result["seconds"], " (Cache)" if result.get("cached") else ""
    )


def grid_search(args, train, val, n_jobs: int) -> tuple[dict, list[dict]]:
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

    # Cache je Datenstand: Merkmale und jedes Einzelergebnis liegen auf der Platte
    cache = Path(args.cache_dir) / data_fingerprint(args.train, args.val)
    cache.mkdir(parents=True, exist_ok=True)
    feature_files = {(c, m): cached_features(c, m, train[0], val[0], cache) for c in args.char_ngram_max for m in args.min_df}

    results, todo = [], []
    for params in configs:
        key_data = {"params": params, "auto": auto, "seed": args.random_state}
        if auto:  # Metrik steuert Abbruch und Baumanzahl -> gehört in den Schlüssel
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


# ---------------------------------------------------------------- Unterbefehle
def cmd_train(args) -> None:
    if args.auto_trees and args.max_trees < args.tree_step:
        raise SystemExit("--max-trees muss >= --tree-step sein.")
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
        missing = PARAM_KEYS - params.keys()
        if missing:
            raise SystemExit(f"In {args.params_from} fehlen Parameter: {sorted(missing)}")
        if args.auto_trees:
            log.warning("--auto-trees wird mit --params-from ignoriert (n_estimators=%d).", params["n_estimators"])
        log.info("Parameter aus %s (ohne Suche): %s", args.params_from, params)
        search_results = []
    else:
        params, search_results = grid_search(args, train, val, n_jobs)

    # Modell nur auf Training: liefert T und die Validierungsmetriken
        # Modell nur auf Training: liefert T und die Validierungsmetriken
    model = fit_pipeline(params, train[0], train[1], n_jobs, args.random_state, "Training")
    train_metrics = compute_metrics(model, train[0], train[1])
    temperature = fit_temperature(model, val[0], val[1])
    val_metrics = compute_metrics(model, val[0], val[1])
    thresholds_val = threshold_table(model, val[0], val[1], temperature)
    log.info("Temperatur T = %.4f (auf Validierung, Modell nur Training)", temperature)
    if args.refit_train_val:
        del model  # Speicher freigeben, bevor das finale Modell entsteht
        model = fit_pipeline(params, train[0] + val[0], train[1] + val[1], n_jobs, args.random_state, "Training + Validierung")

    # Testdaten: einziger Einsatz, ausschließlich für das finale Modell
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

def cmd_predict(args) -> None:
    bundle = load_model(args.model)
    model = bundle["model"]
    model.set_params(rf__n_jobs=resolve_n_jobs(args.n_jobs))
    names, classes, temperature = bundle["group_names"], bundle["classes"], bundle["temperature"]
    log.info("Modell %s geladen (%d Sachgruppen, T = %.4f)", args.model, len(classes), temperature)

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

def max_features_arg(value: str) -> str | int | float | None:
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
    return None if value.lower() == "none" else positive_int(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="")

    sub = parser.add_subparsers(dest="command", required=True)
    t = get_train_parser(sub, "rf")
    t.add_argument("--n-estimators", type=positive_int, nargs="+", default=[200, 500], help="Grid: Anzahl Bäume (entfällt mit --auto-trees)")
    t.add_argument("--auto-trees", action="store_true", help="Baumanzahl per warm_start bestimmen statt aus dem Grid")
    t.add_argument("--max-trees", type=positive_int, default=1000, help="Höchstzahl Bäume bei --auto-trees")
    t.add_argument("--min-df", type=positive_int, nargs="+", default=[2], help="Grid: Zeichen-n-Gramme müssen in mindestens so vielen Beispielen vorkommen")
    t.add_argument("--max-depth", type=none_or_int, nargs="+", default=[None, 60], help="Grid: maximale Baumtiefe ('none' = unbegrenzt)")
    t.add_argument("--max-features", type=max_features_arg, nargs="+", default=["sqrt"], help="Grid: maximale Baumtiefe ('none' = unbegrenzt)")
    t.add_argument("--min-samples-leaf", type=positive_int, nargs="+", default=[1, 2], help="Grid: minimale Beispiele pro Blatt")
    t.add_argument("--tree-step", type=positive_int, default=100, help="Bäume pro Schritt bei --auto-trees")
    t.add_argument("--patience", type=positive_int, default=2, help="Schritte ohne Verbesserung bis zum Abbruch bei --auto-trees")
    t.set_defaults(func=cmd_train)

    p = get_predict_parser(sub, "nn")
    p.set_defaults(func=cmd_predict)
    return parser


def main() -> None:
    setup_logging()
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
