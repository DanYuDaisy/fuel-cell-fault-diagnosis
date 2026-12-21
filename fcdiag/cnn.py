"""Convolutional network that reads the spectrum matrix and the current."""
import copy

import numpy as np
import torch
from torch import nn

from .features import to_matrix
from .simulate import CLASSES, CURRENTS_A, add_noise


class SpectrumCNN(nn.Module):
    """Two convolution layers; the current joins at the first dense layer."""

    def __init__(self, n_classes=len(CLASSES)):
        super().__init__()
        self.convolution = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=2, padding=1), nn.BatchNorm2d(6), nn.ReLU(),
            nn.MaxPool2d(2, stride=1),
            nn.Conv2d(6, 16, kernel_size=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2, stride=2), nn.Flatten())
        self.dense = nn.Sequential(
            nn.Linear(16 * 5 * 5 + 1, 120), nn.ReLU(),
            nn.Linear(120, 32), nn.ReLU(), nn.Linear(32, n_classes))

    def forward(self, matrix, current):
        return self.dense(torch.cat([self.convolution(matrix), current], dim=1))


class CNNClassifier:
    """Training and prediction around SpectrumCNN.

    With `noise_copies` above zero, noisy copies of the training spectra are
    added, each with a random noise level between 0 and `max_noise`.
    """

    def __init__(self, epochs=60, batch_size=32, learning_rate=1e-3,
                 noise_copies=0, max_noise=0.10, seed=0):
        self.epochs, self.batch_size, self.learning_rate = epochs, batch_size, learning_rate
        self.noise_copies, self.max_noise, self.seed = noise_copies, max_noise, seed

    def _inputs(self, spectra, current):
        matrix = (to_matrix(spectra) - self.mean) / self.std
        return (torch.tensor(matrix[:, None], dtype=torch.float32),
                torch.tensor(current[:, None] / CURRENTS_A.max(), dtype=torch.float32))

    def _with_noisy_copies(self, data, rng):
        spectra = [data.spectra]
        for _ in range(self.noise_copies):
            level = rng.uniform(0, self.max_noise, len(data))
            spectra.append(add_noise(data.spectra, level, rng))
        times = self.noise_copies + 1
        return np.concatenate(spectra), np.tile(data.current, times), np.tile(data.label, times)

    def fit(self, train, validation):
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        spectra, current, label = self._with_noisy_copies(train, rng)
        matrix = to_matrix(spectra)  # scaling uses training data only
        self.mean, self.std = matrix.mean(0), matrix.std(0)
        x, amps = self._inputs(spectra, current)
        y = torch.tensor(label, dtype=torch.long)
        val_spectra, val_current, val_label = self._with_noisy_copies(validation, rng)
        val_x, val_amps = self._inputs(val_spectra, val_current)
        val_y = torch.tensor(val_label, dtype=torch.long)

        self.model = SpectrumCNN()
        optimiser = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        loss_function = nn.CrossEntropyLoss()
        best_loss, best_state = float("inf"), None
        for _ in range(self.epochs):
            self.model.train()
            for batch in torch.randperm(len(y)).split(self.batch_size):
                optimiser.zero_grad()
                loss_function(self.model(x[batch], amps[batch]), y[batch]).backward()
                optimiser.step()
            self.model.eval()
            with torch.no_grad():
                loss = loss_function(self.model(val_x, val_amps), val_y).item()
            if loss < best_loss:  # keep the epoch that does best on validation data
                best_loss, best_state = loss, copy.deepcopy(self.model.state_dict())
        self.model.load_state_dict(best_state)
        return self

    def predict(self, spectra, current):
        self.model.eval()
        with torch.no_grad():
            return self.model(*self._inputs(spectra, current)).argmax(1).numpy()
