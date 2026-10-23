from typing import overload

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.signal
from scipy.linalg import eigh_tridiagonal

from . import utils


def get_envelope_wave(
    signal: utils.NumArray1D, percentile: float, _legacy: bool = True
) -> utils.FloatArray1D:
    """Compute the envelope wave of a signal after discarding small Fourier components.

    First smooths the input by performing a fast fourier transform of the signal and
    discarding any small components. Then uses a Hilbert transorm and takes the absolute
    value to compute the envelope wave.

    Parameters
    -----------
    signal
        Input signal, a 1D array of floats.
    percentile:
        Percentile below which low amplitude components of the input signal are removed
        in frequency space.

    Returns:
    ---------
    npt.NDArray
        The envelope wave of the signal.
    """
    signal_ = np.asarray(signal)

    # Preventing spikes due to Hilbert assumption of periodicity. Make an even extension
    # of 'signal'
    n = len(signal_)
    mirrored_signal = np.concatenate((signal_[::-1], signal_))

    fourier_coeffs = np.fft.fft(mirrored_signal) / (2 * n)

    # discard terms
    cutoff = np.percentile(np.abs(fourier_coeffs), percentile)

    if _legacy:
        for ii in range(2 * n):  # i .e. for each values of the index
            if abs(fourier_coeffs[ii]) < cutoff:
                # for whatever defined cutoff, if freq comp is less
                # sets it to 0 (eliminates freq comps (noise))
                fourier_coeffs[ii] = 0.0
    else:
        fourier_coeffs[abs(fourier_coeffs) < cutoff] = 0.0

    filtered_signal = np.real(np.fft.ifft(fourier_coeffs)) * 2 * n

    # envelopew = np.abs(scipy.signal.hilbert(filtered_signal))

    # Use hilbert transform to get the envelop wave. Take the second half to undo the
    # mirroring
    return np.abs(scipy.signal.hilbert(filtered_signal))[n:]
    # return np.abs(envelopew[n:])


def anderson_solver(
    u: utils.NumArray1D, dt: float = 1
) -> tuple[utils.FloatArray1D, utils.FloatArray2D]:
    """Solve the 1D stationary Schrodinger equation for a given potential.

    Parameters
    ----------
    u
        Potential.
    dt
        Time step.

    Returns
    -------
    tuple[npt.NDArray, npt.NDArray]
        List of eigenvalues, and the eigenvector matrix. Sorted in ascending order.
    """
    n = len(u)
    # B = np.ones(n-1)
    vals, vecs = eigh_tridiagonal(1 / (dt**2) + u, -0.5 * np.ones(n - 1) / (dt**2))

    idx = vals.argsort()
    return vals[idx], vecs[:, idx]


@overload
def min_eigenvalues_in_search_window(
    x: utils.NumArray1D,
    potential_window: int,
    search_window: int,
    filter_cutoff: float,
    time: None = None,
) -> utils.FloatArray1D:
    pass


@overload
def min_eigenvalues_in_search_window(
    x: utils.NumArray1D,
    potential_window: int,
    search_window: int,
    filter_cutoff: float,
    time: utils.TimeArray1D,
) -> tuple[utils.FloatArray1D, utils.TimeArray1D]:
    pass


def min_eigenvalues_in_search_window(
    x: utils.NumArray1D,
    potential_window: int,
    search_window: int,
    filter_cutoff: float,
    time: utils.TimeArray1D | None = None,
) -> tuple[utils.FloatArray1D, utils.TimeArray1D] | utils.FloatArray1D:
    """Calculate min eigenvalues in a window, backwards from the last point in a series.

    Parameters
    ----------
    x
        Raw time series data
    potential_window
        Length of data from which to extract the potential. Counts backwards from most
        recent data point.
    search_window
        Number of days to search backwards and calculate eigenvalues. Includes most
        recent day.
    filter_cutoff
        percentile cutoff for envelope wave
    time
        Optional sequence of time stamps corresponding to the input time series. If
        defined, a truncated sequence is returned showing the dates corresponding to the
        output eigenvalues.

    Returns
    -------
        Array of length search_window with minimum eigenvalues for each day.
    """
    x_data = np.asarray(x)
    if time is not None and len(time_data := np.asarray(time)) != len(x_data):
        raise ValueError("x and time must have the same length")

    envelope_wave = get_envelope_wave(x, filter_cutoff)
    n = len(envelope_wave)

    min_evals = []
    # for search_window=10: currentday-9, currentday-8, ... currentday
    for d in range(n - search_window, n):
        signal_in_window = envelope_wave[d - (potential_window - 1) : d + 1]
        # breakpoint()
        # VIX isn't negative but leave abs in, needs to be there in general and series
        # with -ve values could be used (term is |psi|^2psi)
        evals, _ = anderson_solver(-(np.abs(signal_in_window) ** 2))
        # min_evals.append(np.min(evals))
        min_evals.append(evals[0])

    min_evals = np.asarray(min_evals)

    if time is not None:
        return min_evals, time_data[-search_window + 1 :]
    return min_evals


def compute_warning_signal(
    eigenvalues: utils.FloatArray1D,
    threshold: float,
) -> tuple[float, float]:
    """Compute rogue wave warning signal given a list of minimum eigenvalues."""
    gradient = np.gradient(np.abs(eigenvalues))
    return len(gradient[gradient > threshold]) * np.max(gradient), np.max(gradient)


def real_time_simulation(
    x: utils.NumArray1D | pd.Series,
    time: utils.TimeArray1D | pd.Series,
    potential_window: int,
    search_window: int,
    filter_cutoff: float,
    threshold: float,
    _verbose: bool = False,
) -> tuple[utils.FloatArray1D, utils.FloatArray1D, utils.TimeArray1D]:
    """Calculate rogue wave warning indicator for a time series"""
    x_data = np.asarray(x)
    time_data = np.asarray(time)
    if _verbose:
        warning_signal = []
    else:
        warning_signal = np.zeros_like(x_data, dtype=float)
        max_gradient = np.zeros_like(x_data, dtype=float)

    for t_idx in range(potential_window - 1 + search_window - 1, len(time_data)):
        min_eigenvals, _ = min_eigenvalues_in_search_window(
            x_data[: t_idx + 1],
            potential_window,
            search_window,
            filter_cutoff,
            time_data[: t_idx + 1],
        )
        # breakpoint()
        if _verbose:
            warning_signal.append(min_eigenvals)
        else:
            warning_signal[t_idx] = compute_warning_signal(min_eigenvals, threshold)[0]
            max_gradient[t_idx] = compute_warning_signal(min_eigenvals, threshold)[1]

    return warning_signal, max_gradient, time_data


@overload
def min_eigenvalues_ex_post(
    x: utils.NumArray1D | pd.Series,
    potential_window: int,
    time: utils.TimeArray1D,
) -> tuple[utils.FloatArray1D, utils.FloatArray1D, utils.TimeArray1D]: ...


@overload
def min_eigenvalues_ex_post(
    x: utils.NumArray1D | pd.Series,
    potential_window: int,
    time: None = None,
) -> tuple[utils.FloatArray1D, utils.FloatArray1D]: ...


def min_eigenvalues_ex_post(
    x: utils.NumArray1D | pd.Series,
    potential_window: int,
    time: npt.ArrayLike | None = None,
) -> (
    tuple[npt.NDArray, npt.NDArray, npt.NDArray]
    | tuple[utils.FloatArray1D, utils.FloatArray1D]
):
    """Calculate the minimum eigenvalues for a pre-processed envelope wave

    Parameters
    ----------
    x
        Envelope wave time series data
    potential_window
        Length of data from which to extract the potential. Counts backwards from most
        recent data point.
    time
        Optional sequence of time stamps corresponding to the input time series. If
        defined, a
        truncated sequence is returned showing the dates corresponding to the output
        eigenvalues.

    Returns
    -------
        Array of minimum eigenvalues for each day, and the gradient of the absolute
        value of the minimum eigenvalues.
    """
    x_data = np.asarray(x)
    if time is not None and len(time_data := np.asarray(time)) != len(x_data):
        raise ValueError("x and time must have the same length")

    min_evals = []
    for t_idx in range(potential_window - 1, len(x_data)):
        evals, _ = anderson_solver(
            -(np.abs(x_data[t_idx - (potential_window - 1) : t_idx + 1]) ** 2)
        )
        min_evals.append(np.min(evals))

    min_evals = np.asarray(min_evals)
    gradient = np.gradient(abs(min_evals))

    if time is not None:
        return (
            min_evals,
            gradient,
            time_data[potential_window - 1 :],
        )
    return min_evals, gradient


def get_indices_of_ve_sign_change(lst):
    arr = np.array(lst)
    sign_changes = np.where(np.diff(np.sign(arr)) > 0)[0]
    return sign_changes.tolist()


def warnings_above_threshold(
    warnings: utils.FloatArray1D, threshold: float
) -> tuple[utils.FloatArray1D, utils.FloatArray1D]:
    warnings_filt = np.where(warnings > threshold, warnings, 0)
    first_warning_indices = [
        x + 1 for x in get_indices_of_ve_sign_change(warnings_filt)
    ]
    first_warnings = np.zeros(len(warnings_filt))
    first_warnings[first_warning_indices] = 1

    return warnings_filt, first_warnings
