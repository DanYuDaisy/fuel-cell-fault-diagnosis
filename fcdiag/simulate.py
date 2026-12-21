"""Simulated impedance spectra for six operating conditions of a fuel cell stack.

No measured data is used. Each spectrum comes from an equivalent circuit,
R0 - (R1||C1) - (R2||C2) - (R3||C3), with the circuit values printed in
Table 2 of Yu et al., J. Energy Chemistry 96 (2024) 544-558 (CC BY 4.0).
The table covers one current (25 A). The dependence on current and the
size of the random variation are assumptions made for this demo.
"""
from dataclasses import dataclass

import numpy as np

CLASSES = ["Normal", "High CO", "High MeOH", "Low H2", "High air", "Low air"]
CURRENTS_A = np.array([16.5, 24.75, 33.0, 41.25, 49.5])
REFERENCE_CURRENT_A = 25.0
FREQUENCIES_HZ = 10 ** (4 - np.arange(50) / 10)  # 10 points per decade, 50 points

# R0, R1, C1, R2, C2, R3, C3 (ohm, farad), published values at 25 A.
FAULT_PARAMETERS = {
    "High CO": [0.0226, 0.0177, 10.3900, 0.0184, 0.9506, 0.0067, 0.1421],
    "High MeOH": [0.0232, 0.0151, 11.1746, 0.0189, 0.9752, 0.0026, 0.5868],
    "High air": [0.0228, 0.0089, 13.4274, 0.0191, 1.2491, 0.0028, 0.4998],
    "Low air": [0.0228, 0.0786, 6.4164, 0.0036, 0.4593, 0.0035, 1.1349],
    "Low H2": [0.0235, 0.0182, 13.1153, 0.0188, 1.0793, 0.0043, 0.3454],
}
# Normal operation drifts as the stack ages, so it is sampled over its lifetime.
NORMAL_HOURS = np.array([0, 144, 288, 456, 624, 792])
NORMAL_PARAMETERS = np.array([
    [0.0217, 0.0153, 11.7776, 0.0173, 1.1310, 0.0026, 0.4875],
    [0.0224, 0.0167, 11.0080, 0.0178, 1.0845, 0.0029, 0.3956],
    [0.0227, 0.0163, 11.0652, 0.0180, 1.0454, 0.0030, 0.3970],
    [0.0227, 0.0162, 10.9730, 0.0181, 1.0242, 0.0029, 0.4064],
    [0.0233, 0.0163, 10.6085, 0.0182, 0.9851, 0.0032, 0.3505],
    [0.0236, 0.0161, 10.8740, 0.0182, 0.9687, 0.0033, 0.3308],
])

# Assumptions for this demo.
CURRENT_EXPONENT = 0.3     # R1-R3 fall as current rises: R ~ (I / 25 A) ** -0.3
TEST_VARIATION = 0.03      # relative spread between independent tests
REPEAT_VARIATION = 0.01    # relative spread between repeats of one test
MEASUREMENT_NOISE = 0.002  # relative noise on every impedance point


@dataclass
class Dataset:
    spectra: np.ndarray   # complex impedance, shape (samples, 50)
    current: np.ndarray   # ampere, shape (samples,)
    label: np.ndarray     # index into CLASSES, shape (samples,)
    test_id: np.ndarray   # repeats of the same test share one id

    def __len__(self):
        return len(self.label)

    def subset(self, index):
        return Dataset(self.spectra[index], self.current[index],
                       self.label[index], self.test_id[index])


def circuit_impedance(parameters, frequencies=FREQUENCIES_HZ):
    """Impedance of R0 - (R1||C1) - (R2||C2) - (R3||C3)."""
    r0, r1, c1, r2, c2, r3, c3 = parameters
    jw = 2j * np.pi * frequencies
    return r0 + sum(r / (1 + jw * r * c) for r, c in ((r1, c1), (r2, c2), (r3, c3)))


def add_noise(spectra, level, rng):
    """Add Gaussian noise scaled by the mean absolute value of each spectrum.

    Real and imaginary parts are treated separately, as in the 2025 paper.
    `level` is a fraction: 0.05 means 5 % noise. It can be one number or one
    value per spectrum.
    """
    level = np.broadcast_to(np.asarray(level, dtype=float), (len(spectra),))[:, None]
    real, imag = spectra.real, spectra.imag
    real = real + rng.normal(size=real.shape) * level * np.abs(real).mean(1, keepdims=True)
    imag = imag + rng.normal(size=imag.shape) * level * np.abs(imag).mean(1, keepdims=True)
    return real + 1j * imag


def simulate(tests_per_condition=20, repeats=3, seed=0):
    """Simulate every class at every current, with several repeats per test."""
    rng = np.random.default_rng(seed)
    spectra, current, label, test_id = [], [], [], []
    test = 0
    for class_index, name in enumerate(CLASSES):
        for amps in CURRENTS_A:
            for _ in range(tests_per_condition):
                if name == "Normal":
                    hours = rng.uniform(NORMAL_HOURS[0], NORMAL_HOURS[-1])
                    base = np.array([np.interp(hours, NORMAL_HOURS, column)
                                     for column in NORMAL_PARAMETERS.T])
                else:
                    base = np.array(FAULT_PARAMETERS[name])
                base[[1, 3, 5]] *= (amps / REFERENCE_CURRENT_A) ** -CURRENT_EXPONENT
                base = base * np.exp(rng.normal(0, TEST_VARIATION, 7))
                for _ in range(repeats):
                    parameters = base * np.exp(rng.normal(0, REPEAT_VARIATION, 7))
                    spectra.append(circuit_impedance(parameters))
                    current.append(amps)
                    label.append(class_index)
                    test_id.append(test)
                test += 1
    spectra = add_noise(np.array(spectra), MEASUREMENT_NOISE, rng)
    return Dataset(spectra, np.array(current), np.array(label), np.array(test_id))


def split_by_test(data, seed=0, fractions=(0.6, 0.2, 0.2)):
    """Split into train, validation and test sets without splitting a test.

    Repeats of one test are nearly identical. If they land on both sides of
    the split, the score rewards memory instead of generalisation.
    """
    rng = np.random.default_rng(seed)
    parts = ([], [], [])
    for class_index in np.unique(data.label):
        for amps in np.unique(data.current):
            chosen = (data.label == class_index) & (data.current == amps)
            tests = rng.permutation(np.unique(data.test_id[chosen]))
            first = round(fractions[0] * len(tests))
            second = first + round(fractions[1] * len(tests))
            for part, ids in zip(parts, (tests[:first], tests[first:second], tests[second:])):
                part.append(np.flatnonzero(np.isin(data.test_id, ids)))
    return tuple(data.subset(np.concatenate(part)) for part in parts)
