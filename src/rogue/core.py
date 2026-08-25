from functools import cached_property
from typing import overload

import numpy as np
import numpy.typing as npt
import scipy.signal
from scipy.linalg import eigh_tridiagonal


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
    """Helper class to calculate properties of peaks in a time series.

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
    """Solve the 1D stationary Schrodinger equation for a given potential.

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
    dt = (n - 1) / (n - 1) # TODO is this a bug in the original code? Why isn't this 1?
    # can we keep t in? (t[-1] - t[0])/(n-1)
    # looking at new data sets where the step size won't be 1 by default, want to be able to change it
    # should be n-1 on the bottom though for number of steps

    vals, vecs = eigh_tridiagonal(1 / (dt**2) + u, -0.5 * np.ones(n - 1) / (dt**2))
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
        signal_in_window = envelope_wave[-(potential_window + d) : -d]
        evals, _ = anderson_solver(-np.abs(signal_in_window)**2) #VIX isn't negative but leave abs in, needs to be there in general and series with -ve values could be used (term is |psi|^2psi)
        min_evals.append(np.min(evals))

    min_evals = np.asarray(min_evals)

    if time is not None:
        return min_evals, time_data[-search_window:]
    return min_evals


def compute_warning_signal(
    eigenvalues: npt.NDArray,
    threshold: float,
) -> float:
    """Compute rogue wave warning signal given a list of minimum eigenvalues."""
    gradient = np.gradient(np.abs(eigenvalues))
    return len(gradient[gradient > threshold]) * np.max(gradient)


def real_time_simulation(
    x: npt.ArrayLike,
    time: npt.ArrayLike,
    potential_window: int,
    search_window: int,
    filter_cutoff: float,
    threshold: float,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Calculate rogue wave warning indicator for a time series"""
    x_data = np.asarray(x)
    time_data = np.asarray(time)

    # keep track of the maximum eigenvalue gradient at each point in time
    warning_signal = np.zeros_like(x_data)

    for t_idx in range(potential_window + search_window, len(time_data)):
        min_eigenvals, _ = min_eigenvalues_in_search_window(
            x_data[:t_idx],
            potential_window,
            search_window,
            filter_cutoff,
            time_data[:t_idx],
        )
        warning_signal[t_idx] = compute_warning_signal(min_eigenvals, threshold)

    return warning_signal, time_data
