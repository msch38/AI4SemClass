"""Learning curves for overfitting control from a <model>.metrics.json (NN).

This script provides a command-line tool that reads the metrics file written during training and plots
training vs. validation curves as a PNG. For XGBoost models it plots the mlogloss over the boosting rounds;
for neural network models it plots Top-1, Top-3, Top-5, F1-Macro and (if available) the loss over the epochs,
marking the selected round or epoch.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no screen, console only
import matplotlib.pyplot as plt


def main() -> None:
    """Main function to parse command-line arguments and generate learning curves from a metrics JSON file.

    This function sets up an argument parser to accept a metrics JSON file and an optional output file for the generated plot.
    It reads the metrics from the specified JSON file, extracts the training and validation loss or accuracy over epochs, and generates a plot showing the learning curves. The plot is saved to the specified output file or a default location based on the input file name.

    Raises:
        SystemExit: If no valid epoch histories are found.
    """
    ap = argparse.ArgumentParser(description="Lernkurven Training vs. Validierung über die Epochen.")
    ap.add_argument("metrics_json", help="<modell>.metrics.json")
    ap.add_argument("--output", help="PNG-Datei (Standard: <modell>.overfitting.png)")
    args = ap.parse_args()

    meta = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
    out = Path(args.output or args.metrics_json.replace(".metrics.json", ".overfitting.png"))

    results = meta.get("search_results") or []
    if results and "rounds_history" in results[0]:  # XGBoost: loss over the boosting rounds
        best, curves = results[0], results[0]["rounds_history"]
        rounds = range(1, len(curves["val"]) + 1)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(rounds, curves["train"], label="Training (Stichprobe)")
        ax.plot(rounds, curves["val"], label="Validierung")
        ax.axvline(best["params"]["n_estimators"], color="grey", linestyle="--",
                   label=f"gewählte Runde ({best['params']['n_estimators']})")
        ax.set(title="XGBoost – mlogloss über die Boosting-Runden", xlabel="Runde", ylabel="mlogloss")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out, dpi=120)
        print(f"Grafik gespeichert: {out}")
        return

    history = results[0].get("epochs_history") if results else None
    if not history or not isinstance(history[0], dict):
        raise SystemExit("Keine Epochenverläufe mit Trainingswerten – Suche mit geänderter nn.py rechnen.")

    best = results[0]
    p, chosen = best["params"], best["params"]["epochs"]
    epochs = [h["epoch"] for h in history]

    fig, axes = plt.subplots(2, 3, figsize=(17, 8), sharex=True)
    if "loss" in history[0]["val"]:
        ax = axes.flat[4]
        ax.plot(epochs, [h["train"]["loss"] for h in history], "o-", label="Training (Stichprobe)")
        ax.plot(epochs, [h["val"]["loss"] for h in history], "o-", label="Validierung")
        ax.plot(epochs, [h["objective"] for h in history], "--", label="Optimierungsziel")
        ax.axvline(chosen, color="grey", linestyle="--")
        ax.set(title="Loss", xlabel="Epoche")
        ax.grid(alpha=0.3)
        ax.legend()
    else:
        axes.flat[4].axis("off")
    axes.flat[5].axis("off")
    for ax, (key, title) in zip(axes.flat, [("top1", "Top-1"), ("top3", "Top-3"), ("top5", "Top-5"), ("f1_macro", "F1-Macro")]):
        ax.plot(epochs, [h["train"][key] for h in history], "o-", label="Training (Stichprobe)")
        ax.plot(epochs, [h["val"][key] for h in history], "o-", label="Validierung")
        ax.axvline(chosen, color="grey", linestyle="--", label=f"gewählte Epoche ({chosen})")
        ax.set(title=title, xlabel="Epoche")
        ax.grid(alpha=0.3)
    axes.flat[0].legend()

    fig.suptitle(
        f"Lernkurven – hidden={p['hidden']}, dropout={p['dropout']}, "
        f"lr={p['learning_rate']}, c={p['char_ngram_max']}"
    )
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"Grafik gespeichert: {out}")


if __name__ == "__main__":
    main()
