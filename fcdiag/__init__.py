"""Fault diagnosis of high-temperature PEM fuel cells from impedance spectra."""
# Load scikit-learn before PyTorch. In some Anaconda installations on Windows,
# the opposite order loads two OpenMP libraries and stops Python.
import sklearn.svm  # noqa: F401
