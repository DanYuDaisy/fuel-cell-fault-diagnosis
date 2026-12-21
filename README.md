# Fuel cell fault diagnosis from impedance spectra

Can a model tell what is wrong with a fuel cell from one electrical measurement, and does it still work when the signal is noisy? This demo trains a small neural network and two classical models to recognise normal operation and five faults, then tests them with increasing noise.

> **Simulated data here, real experiments in the papers.** This demo uses only simulated spectra. The published papers it builds on use real experimental measurements from a high-temperature PEM fuel cell stack. Those measurements are not included here, so the scores below describe this demo and not the published results.

![Accuracy as noise increases](results/robustness.png)

## Results on simulated data

| Model | Accuracy, no added noise | Accuracy, 10% noise | Robustness coefficient |
| --- | --- | --- | --- |
| CNN | 99.4% | 46.7% | 0.73 |
| CNN, trained with noise | 99.7% | 94.4% | 0.98 |
| SVM on circuit values | 100% | 59.5% | 0.79 |
| KNN on circuit values | 100% | 59.4% | 0.79 |

- All four models look almost perfect on clean data. Only the noise test shows how different they are.
- The plain CNN copes worse with noise than the simpler models. Training it with noisy examples fixes that.
- The SVM and KNN were not trained with noise, so the table does not show that a CNN is always the better choice.

## How it works

1. **Simulate** impedance spectra for six conditions at five currents (`fcdiag/simulate.py`).
2. **Describe** each spectrum as a 10 × 10 matrix for the CNN, or as fitted circuit values for the SVM and KNN (`fcdiag/features.py`).
3. **Train** the models (`fcdiag/cnn.py`, `fcdiag/baselines.py`). The CNN receives the current as an extra input.
4. **Test** with 0 to 10% noise, and summarise the curve in one robustness coefficient (`fcdiag/robustness.py`).

Repeats of the same simulated test always stay on the same side of the train/test split. Repeats are nearly identical, so mixing them would make the scores look better than they are.

![Simulated spectra](results/spectra.png)

## Run it

```bash
pip install -r requirements.txt
python run_demo.py          # about two minutes on a laptop CPU
python run_demo.py --quick --output quick_results  # small run to check the installation
pytest
```

`demo.ipynb` walks through the same steps on a smaller data set. The published figures were made with Python 3.13 and PyTorch 2.10; other versions can give slightly different numbers.

## About the simulated data

The circuit values come from Table 2 of the 2024 paper below, which covers one current (25 A). The effect of current, the variation between tests and the measurement noise are my assumptions, listed at the top of `fcdiag/simulate.py`. Real measurements are more varied, so expect lower scores on them.

## Papers

The code is a cleaned-up, simplified version of methods from my PhD at Aalborg University. Both papers use real experimental data; please see them for the experiments and the published results:

- D. Yu, X. Li, S. S. Araya, S. L. Sahlin, F. Zhou, V. Liso. *A novel method of EIS application in online fault diagnosis of high-temperature PEMFC with CNN.* Journal of Power Sources 639 (2025) 236663. [doi.org/10.1016/j.jpowsour.2025.236663](https://doi.org/10.1016/j.jpowsour.2025.236663)
- D. Yu, X. Li, S. S. Araya, S. L. Sahlin, V. Liso. *Data-driven diagnosis of high temperature PEM fuel cells based on the electrochemical impedance spectroscopy: Robustness improvement and evaluation.* Journal of Energy Chemistry 96 (2024) 544–558. [doi.org/10.1016/j.jechem.2024.05.014](https://doi.org/10.1016/j.jechem.2024.05.014)

The demo covers the CNN, the SVM and KNN baselines and the robustness test. It does not cover the feature embedding step of the 2024 paper.

## Licence

[MIT](LICENSE)
