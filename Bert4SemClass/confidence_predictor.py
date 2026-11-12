"""Predictor for confidence level based on score value.

Trained with pairs of score value and classification outcome.

"""

import pickle

from sklearn.isotonic import IsotonicRegression


class ConfidencePredictor:
    """Confidence preditor based on isotonic regression."""
    def __init__(self, iso : IsotonicRegression | None = None):
        """Initialize.
        
        Args:
            iso: Trained regression model. Default: None.
        """        
        if iso:
            self._iso = iso
        else:
            self._iso = IsotonicRegression(out_of_bounds="clip")

    @classmethod
    def from_saved(cls, path : str):
        """New predictor from stored regression model.
        
        Args:
            path: Path to serialized IsoRegression object.

        Returns:
            ConfidencePredictor object.
        
        """
        with open(path, "rb") as infile:
            iso = pickle.load(infile)
            predictor = ConfidencePredictor(iso)
            return predictor
        
    def train(self, scores, correct):
        """Train regression model.
        
        Args:
            scores: array-like of shape (n_samples,) or (n_samples, 1).
                    Training data (score values).
            correct: array-like of shape (n_samples,).
                     Training target.
        
        """
        self._iso.fit(scores, correct)

    def predict(self, score):
        """Predict probability for a score.
        
        Args:
            score: score value to predict probality for

        Returns:
            Probability for score.
        """
        # Requires array-like as input and returns ndarray.
        pred = self._iso.predict([score])
        return pred[0]

    def save(self, path : str):
        """Serialize trained model to file.
        
        Arguments:
            path: File path for saving trained model.

        """
        with open(path, "wb") as outfile:
            pickle.dump(self._iso, outfile)  


if __name__ == "__main__":
    # Visualization of regression curve
    #
    # Call example:
    # python confidence_predictor.py data/output/protos/dbmdz_pfwb_mnr_3e_64b_256d_predictor.pkl
    #
    import os
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("predictor_path", type=str)

    args = parser.parse_args()
    print(f"Loading calibrator from {args.predictor_path}")
    confidence_pred = ConfidencePredictor.from_saved(args.predictor_path)
    print("... loaded")
    name = (os.path.split(args.predictor_path)[-1])[:-4]

    iso = confidence_pred._iso

    import numpy as np
    import matplotlib.pyplot as plt

    # Knots of piecewise constant function
    # print(iso.X_thresholds_)  # Score thresholds
    # print(iso.y_thresholds_)  # Calibrated probalities
    # print(iso.X_min_)
    # print(iso.X_max_)

    # Dense points for smooth plot
    X_dense = np.linspace(iso.X_min_, 1, 1000)
    y_calibrated = iso.predict(X_dense)

    plt.figure(figsize=(10, 6))

    # Calibration curve
    plt.plot(X_dense, y_calibrated, "b-", linewidth=2, label="Isotonic Regression")

    # Diagonal for comparison
    plt.plot([iso.X_min_, 1], [iso.X_min_, 1], "k--", linewidth=1, label="Ideal Curve")

    plt.xlabel(f"Uncalibrated Score, xmin={iso.X_min_:.4f}")
    plt.ylabel("Calibrated Probality")
    plt.title(f"{name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(iso.X_min_ - 0.05, 1.05)
    plt.ylim(-0.05, 1.05)

    plt.show()