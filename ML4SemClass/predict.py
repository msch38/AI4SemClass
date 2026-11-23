import argparse
import logging
from pathlib import Path
from nn import TextMLP, MLP
from __functions__ import (
    setup_logging, positive_int, load_model, predict_top_k, read_data,
    output_predictions, evaluate_inference,
)

log = logging.getLogger(__name__)


def cmd_predict(args) -> None:
    bundle = load_model(args.model)
    model, names = bundle["model"], bundle["group_names"]
    classes, temperature = bundle["classes"], bundle["temperature"]
    isotonic = bundle.get("isotonic")
    log.info("Modell %s geladen (%d Sachgruppen, T = %.4f)", args.model, len(classes), temperature)
    method = bundle.get("metadata", {}).get("calibration_method", "")
    if isotonic is not None and (isinstance(isotonic, dict) or "shared_multiclass_isotonic" not in method):
        log.warning("Alte isotone Kalibrierung erkannt: verwende nur die gespeicherte Temperatur.")
        isotonic = None

    def run(texts):
        return predict_top_k(model, texts, args.top_k, classes, temperature, isotonic=isotonic)

    if args.text or args.input:
        texts, y_true, _ = None, None, None
        if args.text:
            texts = args.text
        else:
            texts, y_true, _ = read_data(args.input)

        results = run(texts)

        output_predictions(texts, results, args.output, aggregate_top_k=args.top_k)

        if args.evaluate:
            evaluate_inference(
                y_true=y_true,
                predictions=results,
                classes=classes,
                group_names=names,
                model_name=args.model,
                output_dir=(Path(args.model).parent / f"{Path(args.model).stem}_evaluation"),
            )


def main():
    setup_logging()
    p = argparse.ArgumentParser(description="Predict the group(s) for the given meaning(s)")
    p.add_argument("--model", type=str, default="", help="Trained model")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--text", nargs="+", help="One or more terms")
    src.add_argument("--input", help="File with one term per line")
    p.add_argument("--evaluate", action="store_true", help="Check results against second column in --input")
    p.add_argument("--evaluate-file", type=str, default="", help="Check results against file")
    p.add_argument("--top-k", type=positive_int, choices=(1, 3, 5, 10), default=3, help="Number of suggestions")
    p.add_argument("--output", help="Save suggestions as CSV (separator ';')")
    p.set_defaults(func=cmd_predict)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
