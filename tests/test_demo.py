import numpy as np

from fcdiag.cnn import CNNClassifier
from fcdiag.features import circuit_features, fit_circuit, to_matrix
from fcdiag.robustness import robustness_coefficient
from fcdiag.simulate import FAULT_PARAMETERS, add_noise, circuit_impedance, simulate, split_by_test


def test_no_test_is_shared_between_splits():
    train, validation, test = split_by_test(simulate(tests_per_condition=5))
    ids = [set(part.test_id) for part in (train, validation, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert all(len(np.unique(part.label)) == 6 for part in (train, validation, test))


def test_matrix_alternates_real_and_imaginary_rows():
    spectra = (np.arange(50) - 1j * np.arange(100, 150))[None]
    matrix = to_matrix(spectra, sigma=1e-6)[0]
    assert np.allclose(matrix[0], np.arange(10))
    assert np.allclose(matrix[1], np.arange(100, 110))
    assert np.allclose(matrix[8], np.arange(40, 50))


def test_circuit_fit_reproduces_every_fault_spectrum():
    for parameters in FAULT_PARAMETERS.values():
        spectrum = circuit_impedance(parameters)
        fitted = circuit_impedance(fit_circuit(spectrum))
        assert np.max(np.abs(fitted - spectrum)) < 0.01 * np.abs(spectrum).max()


def test_label_is_not_among_the_features():
    data = simulate(tests_per_condition=1, repeats=1)
    assert circuit_features(data.spectra[:2], data.current[:2]).shape == (2, 8)  # 7 values + current


def test_zero_noise_changes_nothing():
    spectra = simulate(tests_per_condition=1, repeats=1).spectra
    assert np.array_equal(add_noise(spectra, 0, np.random.default_rng(0)), spectra)


def test_robustness_coefficient():
    errors = [0, 0.05, 0.1]
    assert np.isclose(robustness_coefficient(errors, [1, 1, 1]), 1)
    assert robustness_coefficient(errors, [1, 0.5, 0]) > robustness_coefficient(errors, [0, 0.5, 1])


def test_cnn_trains_and_is_repeatable():
    train, validation, test = split_by_test(simulate(tests_per_condition=5))
    first, second = (CNNClassifier(epochs=2).fit(train, validation).predict(test.spectra, test.current)
                     for _ in range(2))
    assert first.shape == test.label.shape
    assert np.array_equal(first, second)
