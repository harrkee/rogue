from collections import defaultdict
from functools import cached_property
from typing import Sequence, overload

import pandas as pd
import numpy as np
from numpy.linalg import eig
import scipy as sp
import scipy.signal
import seaborn as sns
from sklearn.metrics import r2_score
from dataclasses import dataclass
import numpy.typing as npt


def get_envelope_wave(signal: npt.ArrayLike, percentile: float) -> npt.NDArray:
    """Compute the envelope wave of a signal after discarding small Fourier components.

    First smooths the input by performing a fast fourier transform of the signal and discarding
    any small components. Then uses a Hilbert transorm and takes the absolute value to compute
    the envelope wave.

    Parameters
    -----------
    signal
        Input signal, a 1D array of floats.
    percentile:
        Percentile below which low amplitude components of the input signal are removed in
        frequency space.

    Returns:
    ---------
    npt.NDArray
        The envelope wave of the signal.
    """
    signal_ = np.asarray(signal)

    # Preventing spikes due to Hilbert assumption of periodicity. Make an even extension of 'signal'
    n = len(signal_)
    mirrored_signal = np.concatenate((signal_[::-1], signal_))

    fourier_coeffs = np.fft.fft(mirrored_signal) / (2 * n)

    # discard terms
    cutoff = np.percentile(np.abs(fourier_coeffs), percentile)
    fourier_coeffs[np.abs(fourier_coeffs) < cutoff] = 0.0

    filtered_signal = np.real(np.fft.ifft(fourier_coeffs)) * 2 * n

    # Use hilbert transform to get the envelop wave. Take the second half to undo the mirroring
    return np.abs(scipy.signal.hilbert(filtered_signal)[n:])


class SignalAnalyzer:
    """Calculate properties of peaks in a time series.

    Parameters
    ----------
    signal

    threshold

    """

    def __init__(self, signal: npt.ArrayLike, threshold: float):
        self.signal = signal
        self.threshold = threshold

        # Find the significant wave height of the VIX based on all values passed
        # Wave height is the vertical distance from trough to crest (only if average surface elevation is crossed)
        # Peak prominence is how much a wave rises above the surrounding area
        # - The minimal amount one would need to descend from a peak before being able to ascend a higher peak

        # find the peaks and their properties for the cleaned and raw data
        self.all_peaks, self.properties = scipy.signal.find_peaks(
            self.signal, height=0, threshold=0, prominence=0
        )

    @cached_property
    def sorted_heights(self) -> npt.NDArray:
        # Sort prominences so top third can be found
        heights = self.properties["prominences"].copy()
        heights.sort()
        return heights

    @property
    def mean_prominence(self) -> float:
        return self.sorted_heights.mean()

    @cached_property
    def significant_wave_height(self) -> float:
        # Take the average of the top third (approx) of wave heights
        return sum(self.sorted_heights[-int(len(self.sorted_heights) / 3) :]) / int(
            len(self.sorted_heights) / 3
        )

    @cached_property
    def peaks(self) -> npt.NDArray:
        # Rouge waves must be greater than 2x or 2.5x the swh
        return self.all_peaks[
            self.properties["prominences"]
            > self.threshold * self.significant_wave_height
        ]

    @cached_property
    def peak_heights(self) -> npt.NDArray:
        return self.properties["prominences"][
            self.properties["prominences"]
            > self.threshold * self.significant_wave_height
        ]

    @property
    def min_peaks(self) -> float:
        # Find the minimum distance between peaks
        return min(np.diff(self.peaks))


def anderson_solver(u: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """Solve the 1D stationary non-linear Schrodinger equation for a given potential.

    Time axis is normalised so the step size is 1.

    Parameters
    ----------
    u
        Potential.

    Returns
    -------
    tuple[npt.NDArray, npt.NDArray]
        List of eigenvalues, and the eigenvector matrix. Sorted in ascending order.
    """
    n = len(u)
    vals, vecs = np.linalg.eigh(
        -0.5 * (np.eye(n, k=1) - 2 * np.eye(n) + np.eye(n, k=-1)) + np.diag(u)
    )
    idx = vals.argsort()
    return vals[idx], vecs[:, idx]


@overload
def min_eigenvalues_in_search_window(
    x: npt.ArrayLike,
    potential_window: int,
    search_window: int,
    filter_cutoff: float,
    time: None = None,
) -> npt.NDArray:
    pass


@overload
def min_eigenvalues_in_search_window(
    x: npt.ArrayLike,
    potential_window: int,
    search_window: int,
    filter_cutoff: float,
    time: npt.ArrayLike,
) -> tuple[npt.NDArray, npt.NDArray]:
    pass


def min_eigenvalues_in_search_window(
    x: npt.ArrayLike,
    potential_window: int,
    search_window: int,
    filter_cutoff: float,
    time: npt.ArrayLike | None = None,
) -> tuple[npt.NDArray, npt.NDArray] | npt.NDArray:
    """Calculate the minimum eigenvalues in a window, backwards from the last point in a series.

    Parameters
    ----------
    x
        Raw time series data
    potential_window
        Length of data from which to extract the potential. Counts backwards from most recent data point.
    search_window
        Number of days to search backwards and calculate eigenvalues. Includes most recent day.
    filter_cutoff
        percentile cutoff for envelope wave
    time
        Optional sequence of time stamps corresponding to the input time series. If defined, a
        truncated sequence is returned showing the dates corresponding to the output eigenvalues.

    Returns
    -------
        Array of length search_window with minimum eigenvalues for each day.
    """
    x_data = np.asarray(x)
    if time is not None and len(time_data := np.asarray(time)) != len(x_data):
        raise ValueError("x and time must have the same length")

    envelope_wave = get_envelope_wave(x, filter_cutoff)
    min_evals = []
    # for search_window=10: currentday-9, currentday-8, ... currentday
    for d in reversed(range(1, search_window + 1)):
        signal_in_window = envelope_wave[-(potential_window + d) :]
        evals, _ = anderson_solver(signal_in_window**2)
        min_evals.append(np.min(evals))

    min_evals = np.asarray(min_evals)

    if time is not None:
        return min_evals, time_data[-search_window:]
    return min_evals


class RealTimeSimulationResult:
    """TODO"""

    pass


def real_time_simulation(
    x: npt.ArrayLike,
    time: npt.ArrayLike,
    potential_window: int,
    search_window: int,
    filter_cutoff: float,
) -> RealTimeSimulationResult:
    x_data = np.asarray(x)
    time_data = np.asarray(time)

    peaks = defaultdict(list)

    for t_idx in range(potential_window + search_window, len(time_data)):
        evals, time_ = min_eigenvalues_in_search_window(
            x_data[:t_idx],
            potential_window,
            search_window,
            filter_cutoff,
            time_data[:t_idx],
        )
        eval_grad = np.gradient(np.abs(evals))
        max_grad_idx = np.argmax(eval_grad)

        # put them in a dict for now? TODO process this into some clean output
        peaks[time_[max_grad_idx]].append(eval_grad[max_grad_idx])

    return RealTimeSimulationResult()
