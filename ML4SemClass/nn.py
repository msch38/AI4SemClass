"""Neural Network: TF-IDF -> hidden layer (ReLU, Dropout) -> classes
This script implements a command-line interface for training and predicting with a neural network model using PyTorch.
The neural network architecture consists of a hidden layer with ReLU activation and dropout regularization, followed by an output layer for class predictions.
The script provides functionality for hyperparameter search, model training, evaluation, and prediction of classes for input texts.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import time
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import sklearn
import torch
from scipy.special import softmax
from sklearn.utils.class_weight import compute_class_weight

from __functions__ import (
    build_features, calibration_report, compute_metrics, fit_temperature,
    format_calibration, format_metrics, format_thresholds, load_best_params,
    read_data, resolve_n_jobs, save_model, setup_logging, threshold_table, warn_unseen_labels,
    positive_int, positive_float, set_mode, fit_temperature_oof, fit_multiclass_isotonic, _logits
)
from __argparse__ import *

log = logging.getLogger("nn")
PARAM_KEYS = {"hidden", "dropout", "learning_rate", "char_ngram_max", "epochs"}
LEGACY_PARAMS = {
    "batch_size": 512,
    "weight_decay": 0.0,
    "label_smoothing": 0.0,
    "class_weight": None,
    "warmup_epochs": 0.0
}
PREDICT_BATCH = 4096
set_mode("nn")


class MLP(torch.nn.Module):
    """Multi-Layer Perceptron (MLP) for text classification using TF-IDF features.
    
    This class defines a neural network architecture that takes TF-IDF features as input, 
    applies a hidden layer with ReLU activation and dropout regularization, and outputs class predictions.
    
    Attributes:
        hidden: An EmbeddingBag layer that computes the weighted sum of TF-IDF features.
        bias: A learnable bias parameter for the hidden layer.
        extra: A list of additional linear layers for deeper architectures (optional).
        dropout: A dropout layer for regularization.
        out: A linear layer that outputs class logits.
    """

    def __init__(self, n_features: int, hidden, n_classes: int, dropout: float):
        """Initializes the MLP model with the specified number of input features, hidden units, output classes, and dropout rate.
        
        This method sets up the layers of the MLP model, including the EmbeddingBag layer for TF-IDF features, 
        the hidden layer with ReLU activation, optional additional hidden layers, dropout regularization, and the output layer for class predictions.

        Args:
            n_features (int): The number of input features (TF-IDF dimensions).
            hidden: The number of hidden units or a list of hidden layer sizes.
            n_classes (int): The number of output classes.
            dropout (float): The dropout rate for regularization.
        """
        super().__init__()
        sizes = [hidden] if isinstance(hidden, int) else list(hidden)
        # EmbeddingBag with TF-IDF values as weights = sparse vector × weight matrix,
        # parallel on CPU cores or GPU (instead of single-core scipy multiplication).
        self.hidden = torch.nn.EmbeddingBag(n_features, sizes[0], mode="sum")
        torch.nn.init.xavier_uniform_(self.hidden.weight)  # small initial values like sklearn (Glorot)
        self.bias = torch.nn.Parameter(torch.zeros(sizes[0]))
        # other hidden layers; if only one layer, empty -> behaves as before
        self.extra = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        self.dropout = torch.nn.Dropout(dropout)
        self.out = torch.nn.Linear(sizes[-1], n_classes)

    def forward(self, indices, offsets, weights):
        """Performs a forward pass through the MLP model.
        
        This method computes the output logits for the input features by applying the hidden layer, ReLU activation, dropout regularization, and the output layer.
        
        Args:
            indices: The indices of the non-zero elements in the sparse input matrix.
            offsets: The offsets for the EmbeddingBag layer.
            weights: The weights (TF-IDF values) for the non-zero elements in the sparse input matrix.

        Returns:
            torch.Tensor: The output logits, one row per sample and one column per class.
        """
        h = torch.relu(self.hidden(indices, offsets, per_sample_weights=weights) + self.bias)
        for layer in getattr(self, "extra", ()):  # older saved models do not have any
            h = torch.relu(layer(self.dropout(h)))
        return self.out(self.dropout(h))


def to_tensors(X, device):
    """Converts a sparse matrix to PyTorch tensors for use with EmbeddingBag.
    
    This function takes a sparse matrix (e.g., TF-IDF representation) and converts it into three PyTorch tensors: indices, offsets, and weights.

    Args:
        X: The sparse matrix.
        device (str): The device to move the tensors to.
    
    Returns:
        tuple: The indices, offsets, and weights tensors.
    """
    return (
        torch.from_numpy(X.indices.astype(np.int64)).to(device),
        torch.from_numpy(X.indptr[:-1].astype(np.int64)).to(device),
        torch.from_numpy(X.data.astype(np.float32)).to(device)
    )


def encode(classes: np.ndarray, labels) -> np.ndarray:
    """Encodes labels as integer indices based on the provided classes.
    
    This function maps each label to its corresponding index in the classes array using np.searchsorted. 

    Args:
        classes (np.ndarray): The array of unique classes.
        labels: The labels to encode.
    
    Returns:
        np.ndarray: The encoded labels.
    """
    return np.searchsorted(classes, np.asarray(labels))


def new_net(params: dict, n_features: int, n_classes: int, device: str, seed: int):
    """Creates a new MLP model and optimizer based on the provided parameters.
    
    This function initializes a new MLP model with the specified number of input features, hidden units, output classes, and dropout rate.

    Args:
        params (dict): The parameters for the model and optimizer.
        n_features (int): The number of input features.
        n_classes (int): The number of output classes.
        device (str): The device to move the model to.
        seed (int): The random seed for reproducibility.

    Returns:
        tuple: The created model and optimizer.
    """
    torch.manual_seed(seed)
    net = MLP(n_features, params["hidden"], n_classes, params["dropout"]).to(device)
    if params["weight_decay"] > 0:
        opt = torch.optim.AdamW(net.parameters(), lr=params["learning_rate"],
                                weight_decay=params["weight_decay"])
    else:
        opt = torch.optim.Adam(net.parameters(), lr=params["learning_rate"])
    return net, opt


def make_loss(params: dict, classes: np.ndarray, labels, device: str):
    """Creates a loss function for the MLP model based on the provided parameters, classes, and labels.
    
    This function creates a loss function that computes the cross-entropy loss with optional class weights and label smoothing. 
    
    Args:
        params (dict): The parameters for the loss function.
        classes (np.ndarray): The array of unique classes.
        labels: The labels for the loss function.
        device (str): The device to move the tensors to.

    Returns:
        function: The created loss function.
    """
    weight = None
    if params["class_weight"] == "balanced":
        w = compute_class_weight("balanced", classes=classes, y=np.asarray(labels))
        weight = torch.tensor(w, dtype=torch.float32, device=device)
    smoothing = params["label_smoothing"]

    def loss_fn(logits, target):
        """Computes the cross-entropy loss with the configured class weights and label smoothing.

        Args:
            logits: The predicted logits.
            target: The target class indices.

        Returns:
            torch.Tensor: The scalar cross-entropy loss.
        """
        return torch.nn.functional.cross_entropy(logits, target, weight=weight,
                                                 label_smoothing=smoothing)

    return loss_fn


def make_scheduler(opt, params: dict, n_samples: int):
    """Creates a learning rate scheduler for the optimizer based on the provided parameters and number of samples.
    
    This function implements a linear warmup schedule for the learning rate over a specified number of warmup epochs, followed by a constant learning rate.
    
    Args:
        opt: The optimizer for which to create the scheduler.
        params (dict): The parameters for the scheduler.
        n_samples (int): The number of samples in the dataset.

    Returns:
        torch.optim.lr_scheduler.LambdaLR | None: The created learning rate scheduler, or None if no warmup is configured.
    """
    steps_per_epoch = math.ceil(n_samples / params["batch_size"])
    warmup = round(params["warmup_epochs"] * steps_per_epoch)
    if warmup <= 0:
        return None
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / warmup))


def train_epoch(net, opt, X, y, generator, batch_size: int, loss_fn, scheduler=None) -> float:
    """Trains the MLP model for one epoch in random order and returns the average loss of the optimization objective.
    
    This function performs a single epoch of training for the MLP model. 
    It shuffles the training data, computes the loss for each batch, and updates the model parameters using backpropagation. 
    If a learning rate scheduler is provided, it updates the learning rate after each batch.
    
    Args:
        net: The MLP model to train.    
        opt: The optimizer for updating the model parameters.
        X: The input features for training.
        y: The target labels for training.
        generator: A random number generator for shuffling the data.
        batch_size (int): The size of each training batch.
        loss_fn: The loss function to compute the optimization objective.
        scheduler: An optional learning rate scheduler.

    Returns:
        float: The average loss of the optimization objective over the epoch.
    """
    net.train()
    order = torch.randperm(X.shape[0], generator=generator).numpy()
    total = torch.zeros((), device=y.device)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        logits = net(*to_tensors(X[idx], y.device))
        loss = loss_fn(logits, y[torch.from_numpy(idx).to(y.device)])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if scheduler is not None:
            scheduler.step()
        total += loss.detach() * len(idx)
    return float(total) / len(order)


@torch.no_grad()
def predict_logits(net, X) -> np.ndarray:
    """Predicts the logits for the input features using the trained MLP model.
    
    This function performs a forward pass through the MLP model to compute the logits for the input features.

    Args:
        net: The trained MLP model.
        X: The input features for prediction.
    Returns:
        np.ndarray: The predicted logits for the input features.
    """
    net.eval()
    device = next(net.parameters()).device
    return np.vstack([net(*to_tensors(X[s:s + PREDICT_BATCH], device)).cpu().numpy()
                      for s in range(0, X.shape[0], PREDICT_BATCH)])


def plain_loss(net, X, labels, classes) -> float:
    """Computes the cross-entropy loss without weights and smoothing for known classes.
    
    This function calculates the cross-entropy loss for the predictions made by the MLP model on the input features and labels.
    Comparisons can be made between training, validation, and different configurations.
    
    Args:
        net: The trained MLP model.
        X: The input features for prediction.
        labels: The target labels for the input features.
        classes: The unique classes in the dataset.
    Returns:
        float: The computed cross-entropy loss.
    """
    index = {c: i for i, c in enumerate(classes)}
    labels = np.asarray(labels)
    mask = np.array([lab in index for lab in labels])
    if not mask.any():
        return float("nan")
    logits = torch.from_numpy(predict_logits(net, X[np.flatnonzero(mask)]))
    target = torch.tensor([index[lab] for lab in labels[mask]])
    return float(torch.nn.functional.cross_entropy(logits, target))


class TextMLP:
    """Features + network with the interface expected by __functions__ (classes_, predict_proba).
    
    This class wraps the trained MLP model and feature extractor, providing a convenient interface for making predictions on new input texts.
    
    Attributes:
        features: The feature extractor used to transform input texts into feature representations.
        net: The trained MLP model for making predictions.
        classes_: The unique classes in the dataset.
    Methods:
        predict_proba(texts): Predicts the class probabilities for the input texts using the trained MLP model.
    """

    def __init__(self, features, net, classes):
        """Initializes the wrapper with feature extractor, network and classes.

        Args:
            features: The fitted feature extractor.
            net: The trained MLP model.
            classes: The class labels in the order of the network outputs.
        """
        self.features, self.net, self.classes_ = features, net, np.asarray(classes)

    def predict_proba(self, texts) -> np.ndarray:
        """Predicts the class probabilities for the input texts.

        The texts are transformed with the feature extractor, passed through the network and the
        resulting logits are converted to probabilities with softmax.

        Args:
            texts: The input texts.

        Returns:
            np.ndarray: The class probabilities, one row per text.
        """
        logits = predict_logits(self.net, self.features.transform(texts).tocsr())
        return softmax(logits.astype(np.float64), axis=1)


class Precomputed:
    """Precomputed features + network with the interface expected by __functions__ (classes_, predict_proba).
    
    This class wraps the trained MLP model and precomputed feature representations, providing a convenient interface for making predictions on new input features.
    Attributes:
        net: The trained MLP model for making predictions.
        classes_: The unique classes in the dataset.
    Methods:
        predict_proba(X): Predicts the class probabilities for the input features using the trained MLP model.        
    """

    def __init__(self, net, classes):
        """Initializes the wrapper with network and classes.

        Args:
            net: The MLP model.
            classes: The class labels in the order of the network outputs.
        """
        self.net, self.classes_ = net, np.asarray(classes)

    def predict_proba(self, X) -> np.ndarray:
        """Predicts the class probabilities for precomputed feature vectors.

        Args:
            X: The precomputed sparse feature matrix.

        Returns:
            np.ndarray: The class probabilities (softmax of the logits), one row per sample.
        """
        return softmax(predict_logits(self.net, X).astype(np.float64), axis=1)


def evaluate_config(params, X_train, X_val, train, val, device, args) -> dict:
    """Evaluates a configuration by training the MLP model and computing validation metrics.
    
    This function trains the MLP model using the provided training data and parameters, 
    computes validation metrics on the validation data, and returns a dictionary containing the parameters, 
    validation metrics, and evaluation time in seconds.
    It stops training early if the validation metrics do not improve for a specified number of epochs (patience).
        
    Args:
        params (dict): The parameters for the MLP model.
        X_train: The training feature data.
        X_val: The validation feature data.
        train: The training data (texts and labels).
        val: The validation data (texts and labels).
        device (str): The device to move the model and data to.
        args: The command-line arguments containing training options.
    Returns:
        dict: A dictionary containing the parameters, validation metrics, and evaluation time in seconds.

    """

    start = time.perf_counter()
    classes = np.unique(train[1])
    y = torch.from_numpy(encode(classes, train[1])).to(device)
    net, opt = new_net(params, X_train.shape[1], len(classes), device, args.random_state)
    loss_fn = make_loss(params, classes, train[1], device)
    scheduler = make_scheduler(opt, params, X_train.shape[0])
    on_net = Precomputed(net, classes)
    rng = np.random.default_rng(args.random_state)
    sample = rng.choice(X_train.shape[0], min(X_train.shape[0], X_val.shape[0]), replace=False)
    X_sample, y_sample = X_train[sample], [train[1][i] for i in sample]
    generator = torch.Generator().manual_seed(args.random_state)
    best_epoch, best_metrics, bad, history = 0, None, 0, []
    for epoch in range(1, args.max_epochs + 1):
        objective = train_epoch(net, opt, X_train, y, generator, params["batch_size"], loss_fn, scheduler)
        metrics = compute_metrics(on_net, X_val, val[1])
        train_metrics = compute_metrics(on_net, X_sample, y_sample)
        history.append({
            "epoch": epoch,
            "objective": objective,
            "train": {**train_metrics, "loss": plain_loss(net, X_sample, y_sample, classes)},
            "val": {**metrics, "loss": plain_loss(net, X_val, val[1], classes)},
        })
        if best_metrics is None or score(metrics, args.metric) > score(best_metrics, args.metric):
            best_epoch, best_metrics, bad = epoch, metrics, 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    return {
        "params": {**params, "epochs": best_epoch},
        "val": best_metrics,
        "epochs_history": history,
        "seconds": round(time.perf_counter() - start, 1)
    }


def fit_model(params: dict, texts, labels, device: str, seed: int, what: str) -> TextMLP:
    """Fits the MLP model on the provided texts and labels using the specified parameters.
    
    This function builds the feature representation, initializes the MLP model and optimizer, and trains the model for a fixed number of epochs.
    It returns a TextMLP object that wraps the trained model and feature extractor, allowing for easy
    prediction on new input texts.
    
    Args:
        params (dict): The parameters for the MLP model.
        texts: The input texts for training.
        labels: The target labels for the input texts.
        device (str): The device to move the model and data to.
        seed (int): The random seed for reproducibility.
        what (str): A description of the training context (e.g., "Training", "Validation").
    Returns:
        TextMLP: An object that wraps the trained MLP model and feature extractor, providing a convenient interface for making predictions on new input texts.
    """

    start = time.perf_counter()
    features = build_features(params["char_ngram_max"])
    X = features.fit_transform(texts).astype(np.float32).tocsr()
    classes = np.unique(labels)
    y = torch.from_numpy(encode(classes, labels)).to(device)
    net, opt = new_net(params, X.shape[1], len(classes), device, seed)
    loss_fn = make_loss(params, classes, labels, device)
    scheduler = make_scheduler(opt, params, X.shape[0])
    generator = torch.Generator().manual_seed(seed)
    for _ in range(params["epochs"]):
        train_epoch(net, opt, X, y, generator, params["batch_size"], loss_fn, scheduler)
    log.info("training on %s: %d epochs, %.1f s", what, params["epochs"], time.perf_counter() - start)
    return TextMLP(features, net, classes)


def score(metrics: dict, metric: str) -> tuple[float, float]:
    """Returns a tuple of the specified metric and top1 accuracy for sorting configurations.
    
    This function retrieves the value of the specified metric and the top1 accuracy from the provided metrics dictionary.

    Args:
        metrics (dict): A dictionary containing various evaluation metrics.
        metric (str): The name of the metric to retrieve.
    Returns:
        tuple: A tuple containing the value of the specified metric and the top1 accuracy.
    """
    return metrics[metric], metrics["top1"]


def data_fingerprint(*paths) -> str:
    """Computes a fingerprint of the input data files based on their contents.
    
    This function reads the contents of the specified data files, computes a SHA-1 hash of their combined contents, and returns the first 12 characters of the hexadecimal representation of the hash.
    
    Args:
        *paths: The paths to the data files to compute the fingerprint for.
    Returns:
        str: The computed fingerprint of the input data files.
    """
    h = hashlib.sha1()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:12]


def log_result(i: int, total: int, result: dict, metric: str) -> None:
    """Logs the result of a configuration evaluation.
    
    This function logs the parameters and validation metrics of a configuration evaluation, including the specified metric, top1 accuracy, and evaluation time.
    
    Args:
        i (int): The index of the current configuration evaluation.
        total (int): The total number of configuration evaluations.
        result (dict): A dictionary containing the parameters and validation metrics of the configuration evaluation.
        metric (str): The name of the metric to log.
    """
    p, m = result["params"], result["val"]
    log.info(
        "[%d/%d] char-ngram-max=%d h=%s dropout=%g lr=%g bs=%d wd=%g ls=%g cw=%s wu=%g epochs=%d | "
        "%s=%.4f top1=%.4f top3=%.4f top5=%.4f | %.1f s%s",
        i, total, p["char_ngram_max"], p["hidden"], p["dropout"], p["learning_rate"],
        p["batch_size"], p["weight_decay"], p["label_smoothing"], p["class_weight"],
        p["warmup_epochs"], p["epochs"], metric, m[metric], m["top1"], m["top3"], m["top5"],
        result["seconds"], " (Cache)" if result.get("cached") else ""
    )


def cache_params(params: dict) -> dict:
    """Leave values that correspond to the old behaviour out of the key (see LEGACY_PARAMS).

    This keeps cache keys of older results valid when new parameters are set to their legacy defaults.

    Args:
        params (dict): The parameters of a configuration.

    Returns:
        dict: The parameters without entries whose value equals the legacy default.
    """
    return {k: v for k, v in params.items() if k not in LEGACY_PARAMS or v != LEGACY_PARAMS[k]}


def grid_search(args, train, val, device: str) -> tuple[dict, list[dict]]:
    """Performs a grid search over all hyperparameter combinations.

    This function evaluates every configuration from the Cartesian product of the parameter lists given on the
    command line. Results are cached on disk in a directory named after the data fingerprint, so that already
    evaluated configurations are loaded instead of retrained. TF-IDF features are computed once per
    char_ngram_max value. The results are sorted by the selection metric (Top-1 as tie-breaker).

    Args:
        args: The command-line arguments containing the parameter grid and training options.
        train: The training data (texts and labels).
        val: The validation data (texts and labels).
        device (str): The device to train on.

    Returns:
        tuple[dict, list[dict]]: The parameters of the best configuration and the sorted list of all results.
    """
    # char_ngram_max as the outer loop: TF-IDF is computed exactly once per value
    grid = {
        "char_ngram_max": args.char_ngram_max,  # outer loop: TF-IDF only once per value
        "hidden": args.hidden,
        "dropout": args.dropout,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "class_weight": args.class_weight,
        "warmup_epochs": args.warmup_epochs,
    }
    configs = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]

    cache = Path(args.cache_dir) / data_fingerprint(args.train, args.val)
    cache.mkdir(parents=True, exist_ok=True)
    log.info("hyperparameter search: %d configurations", len(configs))

    results, features = [], {}
    for i, params in enumerate(configs, 1):
        key = json.dumps({
            "params": cache_params(params),
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "metric": args.metric,
            "seed": args.random_state,
            "history": "train_val_metrics"
        }, sort_keys=True)
        result_file = cache / f"result_{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"
        if result_file.exists():
            cached = json.loads(result_file.read_text(encoding="utf-8"))
            # old results do not know the new parameters -> add values from the configuration
            result = {**cached, "params": {**params, **cached["params"]}, "cached": True}
        else:
            c = params["char_ngram_max"]
            # only the features of the current c-value in memory
            if c not in features:
                start = time.perf_counter()
                vec = build_features(c)
                X_train = vec.fit_transform(train[0]).astype(np.float32).tocsr()
                X_val = vec.transform(val[0]).astype(np.float32).tocsr()
                features = {c: (X_train, X_val)}
                log.info("TF-IDF (char_ngram_max=%d): %d features, %.1f s", c,
                         X_train.shape[1], time.perf_counter() - start)
            X_train, X_val = features[c]
            result = evaluate_config(params, X_train, X_val, train, val, device, args)
            tmp = result_file.with_name(result_file.name + ".tmp")
            tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            tmp.replace(result_file)  # atomic: no half result after an interruption
        results.append(result)
        log_result(i, len(configs), result, args.metric)

    results.sort(key=lambda r: score(r["val"], args.metric), reverse=True)
    best = results[0]
    log.info(
        "best configuration: %s (%s=%.4f, top1=%.4f)",
        best["params"], args.metric, best["val"][args.metric], best["val"]["top1"]
    )
    return best["params"], results


# ---------------------------------------------------------------- Subcommands
def cmd_train(args) -> None:
    """Trains, calibrates, evaluates and saves the neural network model.

    This function determines the hyperparameters (from a parameter file or by grid search), trains the model on the
    training data, fits temperature scaling and a shared multiclass isotonic calibration (on the validation data or
    out-of-fold over training + validation), optionally refits on training + validation, evaluates on the test data,
    prints metrics, calibration and threshold tables, and saves the model together with its metadata.

    Args:
        args: The parsed command-line arguments.

    Raises:
        SystemExit: If --oof-calibration is used without --refit-train-val, or if the parameter file
            lacks required parameters.
    """
    if args.oof_calibration and not args.refit_train_val:
        raise SystemExit("--oof-calibration erfordert --refit-train-val.")

    n_jobs = resolve_n_jobs(args.n_jobs)
    # CPU-threads for training and prediction
    torch.set_num_threads(n_jobs)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("PyTorch %s, device: %s, CPU-threads: %d", torch.__version__, device, n_jobs)
    train, val, test = (read_data(p) for p in (args.train, args.val, args.test))

    # group names only for display (first occurrence, training first)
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
            raise SystemExit(f"there are missing parameters in {args.params_from}, i.e.: {sorted(missing)}")
        # for older parameter files, fill in missing legacy parameters with command-line values
        for key in LEGACY_PARAMS:
            if key not in params:
                params[key] = getattr(args, key)[0]
                log.info("%s is missing in %s – I'll take the parameter from command line: %s", key, args.params_from, params[key])
        log.info("parameters from %s (without search): %s", args.params_from, params)
        search_results = []
    else:
        params, search_results = grid_search(args, train, val, device)

    # model only trained on training data: provides T and validation metrics
    model = fit_model(params, train[0], train[1], device, args.random_state, "Training")
    train_metrics = compute_metrics(model, train[0], train[1])
    val_metrics = compute_metrics(model, val[0], val[1])
    if args.oof_calibration:
        temperature, calibration_n, excluded_singletons, oof_logits, oof_targets = fit_temperature_oof(
            lambda texts, labels, seed, what: fit_model(params, texts, labels, device, seed, what),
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
    log.info("temperature T = %.4f (%s)", temperature, calibration_method)
    if args.refit_train_val:
        model = fit_model(params, train[0] + val[0], train[1] + val[1], device, args.random_state, "training + validation")

    # Test data: single use, exclusively for the final model
    test_metrics = compute_metrics(model, test[0], test[1])
    calibration_t = calibration_report(model, test[0], test[1], temperature)
    calibration = calibration_report(model, test[0], test[1], temperature, isotonic=isotonic)
    calibration_top_n = calibration_report(model, test[0], test[1], temperature, isotonic=isotonic, top_k=args.top_k)
    thresholds_test = threshold_table(model, test[0], test[1], temperature, isotonic=isotonic)

    val_name = "Validation (Model only trained on training)" if args.refit_train_val else "Validation"
    print("\n" + format_metrics({"Training": train_metrics, val_name: val_metrics, "Test": test_metrics}))
    print("\n" + format_calibration(calibration_t) + "\n")
    print(format_calibration(calibration) + "\n")
    print(f"Top-{args.top_k} Calibration:\n" + format_calibration(calibration_top_n) + "\n")
    print(format_thresholds(thresholds_val, "Threshold values validation (for selection)") + "\n")
    print(format_thresholds(thresholds_test, "Threshold values test (for confirmation)") + "\n")

    metadata = {
        "algorithm": "mlp_torch",
        "created": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "torch_version": torch.__version__,
        "device": device,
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
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "temperature": temperature,
        "calibration_method": calibration_method,
        "calibration_folds": 5 if args.oof_calibration else 0,
        "calibration_samples": calibration_n,
        "calibration_excluded_singletons": excluded_singletons,
        "val_metrics": val_metrics,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "calibration_test": calibration,
        "calibration_test_temperature_only": calibration_t,
        "top-k": args.top_k,
        f"calibration_top{args.top_k}_test": calibration_top_n,
        "thresholds_val": thresholds_val,
        "thresholds_test": thresholds_test,
        "search_results": search_results,
    }
    # save model on CPU to avoid GPU dependency when loading/for inference
    model.net.cpu()
    save_model(args.model, model, model.classes_, group_names, temperature, metadata, isotonic=isotonic)


def dropout_rate(value: str) -> float:
    """Converts a string to a float representing the dropout rate.
    
    Args:
        value (str): The dropout rate as a string.
        
    Returns:
        float: The dropout rate as a float.
        
    Raises:
        argparse.ArgumentTypeError: If the value is not in the range [0, 1).
    """
    x = float(value)
    if not 0 <= x < 1:
        raise argparse.ArgumentTypeError("muss in [0, 1) liegen")
    return x


def label_smoothing_rate(value: str) -> float:
    """Converts a string to a float representing the label smoothing factor.

    Same range check as dropout_rate, but as a separate function, so that argparse names the
    correct type in its error message for non-numeric input.

    Args:
        value (str): The label smoothing factor as a string.

    Returns:
        float: The label smoothing factor as a float.

    Raises:
        argparse.ArgumentTypeError: If the value is not in the range [0, 1).
    """
    x = float(value)
    if not 0 <= x < 1:
        raise argparse.ArgumentTypeError("muss in [0, 1) liegen")
    return x


def hidden_layers(value: str) -> int | list[int]:
    """Converts a string to an integer or a list of integers representing the sizes of hidden layers.
    
    Args:
        value (str): The sizes of the hidden layers as a string.
        
    Returns:
        int | list[int]: The sizes of the hidden layers as an integer or a list of integers.
        
    Raises:
        argparse.ArgumentTypeError: If the value is not a valid integer or a comma-separated list of integers.
    """
    sizes = [positive_int(v) for v in value.split(",")]
    return sizes[0] if len(sizes) == 1 else sizes


def non_negative_float(value: str) -> float:
    """Converts a string to a non-negative float.

    Args:
        value (str): The value as a string.

    Returns:
        float: The value as a float.

    Raises:
        argparse.ArgumentTypeError: If the value is negative.
    """
    x = float(value)
    if x < 0:
        raise argparse.ArgumentTypeError("muss >= 0 sein")
    return x


def build_parser() -> argparse.ArgumentParser:
    """Builds the command-line argument parser for the neural network script.
    
    This function sets up the argument parser with subcommands for training and predicting with the neural network model.
    It defines the available command-line options, their types, default values, and help messages.
    
    Returns:
        argparse.ArgumentParser: The constructed argument parser.
    """
    p = get_train_parser("Train a simple neural Network", "nn")
    p.add_argument("--hidden", type=hidden_layers, nargs="+", default=[256, 512], help="Grid: versteckte Schicht(en), z. B. 512 oder 100,100 (zwei Schichten)")
    p.add_argument("--dropout", type=dropout_rate, nargs="+", default=[0.2, 0.5], help="Grid: Dropout-Rate nach der versteckten Schicht")
    p.add_argument("--learning-rate", type=positive_float, nargs="+", default=[1e-3], help="Grid: Lernrate (Adam)")
    p.add_argument("--batch-size", type=positive_int, nargs="+", default=[512], help="Grid: Beispiele pro Mini-Batch")
    p.add_argument("--weight-decay", type=non_negative_float, nargs="+", default=[0.0], help="Grid: Weight Decay (AdamW); 0 = aus (Adam)")
    p.add_argument("--label-smoothing", type=label_smoothing_rate, nargs="+", default=[0.0], help="Grid: Label Smoothing in [0, 1); 0 = aus")
    p.add_argument("--warmup-epochs", type=non_negative_float, nargs="+", default=[0.0], help="Grid: Epochen mit linear ansteigender Lernrate; 0 = aus")
    p.add_argument("--max-epochs", type=positive_int, default=30, help="Höchstzahl Epochen je Konfiguration")
    p.add_argument("--patience", type=positive_int, default=3, help="Epochen ohne Verbesserung bis zum Abbruch")
    p.set_defaults(func=cmd_train)

    return p


def main() -> None:
    """Entry point: sets up logging, parses the command-line arguments and runs the selected subcommand."""
    setup_logging()
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
