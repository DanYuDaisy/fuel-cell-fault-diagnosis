"""Simulate data, train the models, test them with noise and save the results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from fcdiag.baselines import train_knn, train_svm
from fcdiag.cnn import CNNClassifier
from fcdiag.features import circuit_features
from fcdiag.robustness import robustness_coefficient
from fcdiag.simulate import CLASSES, CURRENTS_A, add_noise, simulate, split_by_test

COLOURS = {"CNN": "#0072B2", "CNN, trained with noise": "#D55E00",
           "SVM": "#009E73", "KNN": "#7F7F7F"}
MARKERS = {"CNN": "o", "CNN, trained with noise": "s", "SVM": "^", "KNN": "D"}


def plot_spectra(data, path):
    amps = CURRENTS_A[1]
    figure, axis = plt.subplots(figsize=(6.5, 4))
    palette = ["#000000", "#D55E00", "#E69F00", "#009E73", "#56B4E9", "#CC79A7"]
    for index, name in enumerate(CLASSES):
        z = data.spectra[(data.label == index) & (data.current == amps)].mean(0) * 1000
        axis.plot(z.real, -z.imag, color=palette[index], label=name, linewidth=1.8)
    axis.set(xlabel="Real impedance (mΩ)", ylabel="Negative imaginary impedance (mΩ)",
             title=f"Simulated mean spectra at {amps:g} A")
    axis.set_aspect("equal", adjustable="datalim")
    axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_confusion(label, predicted, path):
    matrix = confusion_matrix(label, predicted, labels=range(len(CLASSES)))
    figure, axis = plt.subplots(figsize=(5.4, 4.8))
    axis.imshow(matrix, cmap="Blues")
    for (row, column), count in np.ndenumerate(matrix):
        axis.text(column, row, count, ha="center", va="center",
                  color="white" if count > matrix.max() / 2 else "black")
    axis.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
    axis.set_yticks(range(len(CLASSES)), CLASSES)
    axis.set(xlabel="Predicted", ylabel="True", title="CNN on simulated test data, no added noise")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def plot_robustness(levels, accuracy, path):
    figure, axis = plt.subplots(figsize=(6.5, 4))
    for name, values in accuracy.items():
        axis.plot(levels * 100, np.array(values) * 100, color=COLOURS[name],
                  marker=MARKERS[name], markersize=4.5, linewidth=1.8, label=name)
    axis.set(xlabel="Noise added to the test spectra (%)", ylabel="Accuracy (%)",
             title="Accuracy on simulated test data as noise increases")
    axis.set_ylim(0, 103)
    axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main(quick=False, output=Path(__file__).parent / "results"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = simulate(tests_per_condition=5 if quick else 20)
    train, validation, test = split_by_test(data)
    print(f"{len(train)} training, {len(validation)} validation and {len(test)} test spectra")

    epochs = 5 if quick else 60
    cnn = CNNClassifier(epochs=epochs).fit(train, validation)
    noisy_cnn = CNNClassifier(epochs=epochs, noise_copies=2 if quick else 10,
                              batch_size=128).fit(train, validation)
    print("Networks trained. Fitting circuits for the baselines...")
    train_features = circuit_features(train.spectra, train.current)
    svm, knn = train_svm(train_features, train), train_knn(train_features, train)

    levels = np.array([0, 0.05, 0.10]) if quick else np.arange(11) / 100
    draws = 1 if quick else 3
    accuracy = {name: [] for name in COLOURS}
    rng = np.random.default_rng(1)
    for level in levels:
        scores = {name: [] for name in COLOURS}
        for _ in range(1 if level == 0 else draws):
            spectra = add_noise(test.spectra, level, rng)
            features = circuit_features(spectra, test.current)
            predictions = {"CNN": cnn.predict(spectra, test.current),
                           "CNN, trained with noise": noisy_cnn.predict(spectra, test.current),
                           "SVM": svm.predict(features), "KNN": knn.predict(features)}
            for name, predicted in predictions.items():
                scores[name].append(float(np.mean(predicted == test.label)))
        for name in scores:
            accuracy[name].append(float(np.mean(scores[name])))
        print(f"{level:4.0%} noise  " + "  ".join(f"{n}: {a[-1]:.3f}" for n, a in accuracy.items()))

    results = {
        "data": "simulated",
        "noise_levels": levels.tolist(),
        "accuracy": accuracy,
        "robustness_coefficient": {name: robustness_coefficient(levels, values)
                                   for name, values in accuracy.items()},
    }
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    plot_spectra(data, output / "spectra.png")
    plot_confusion(test.label, cnn.predict(test.spectra, test.current), output / "confusion_cnn.png")
    plot_robustness(levels, accuracy, output / "robustness.png")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="small run to check the installation")
    parser.add_argument("--output", default=Path(__file__).parent / "results")
    arguments = parser.parse_args()
    results = main(arguments.quick, arguments.output)
    for name, value in results["robustness_coefficient"].items():
        print(f"Robustness coefficient, {name}: {value:.3f}")
