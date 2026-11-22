from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from functools import cached_property
from typing import overload

import numpy as np
import pandas as pd
import scipy.signal
import scipy.stats

from . import core, utils


class TimeSeries:
    """Helper class to calculate properties of a time series.

    Parameters
    ----------
    signal
        One-dimensional time series data.
    time
        Optional time stamps corresponding to the signal. If None, integer timestamps
        are used from [0,N) where N=len(signal). Assumes that these timestamps are
        evenly spaced.
    """

    def __init__(
        self,
        signal: utils.NumArray | Sequence[float | int] | pd.Series,
        time: utils.TimeArray
        | Sequence[float | int | np.datetime64 | datetime]
        | pd.Series
        | None = None,
        name: str = "TimeSeries",
    ):
        self.signal = np.asarray(signal)
        self.time = (
            np.asarray(time)
            if time is not None
            else np.arange(len(self.signal), dtype=np.int64)
        )
        self.name = name

        if len(self.time) != len(self.signal):
            raise ValueError("signal and time must be the same length")

        self._all_peaks_idx, self.properties = scipy.signal.find_peaks(
            self.signal, height=0, threshold=0, prominence=0
        )

        # all_peaks contains user-provided time stamps, _all_peaks_idx uses arr indices
        self.all_peaks = self.time[self._all_peaks_idx]

    def append(self, x: float, t: float | np.datetime64):
        """Adds a new datapoint to the end of the time series.

        Re-runs the peak finding algorithm with the new data.

        Parameters
        ----------
        x
            New data point.
        t
            Time stamp of new data point.
        """
        self.signal = np.append(self.signal, x)
        self.time = np.append(self.signal, t)

        self._all_peaks_idx, self.properties = scipy.signal.find_peaks(
            self.signal, height=0, threshold=0, prominence=0
        )
        self.all_peaks = self.time[self._all_peaks_idx]

    @cached_property
    def sorted_heights(self) -> utils.NumArray:
        """Peak prominences sorted in ascending order."""
        # Sort prominences so top third can be found
        heights = self.properties["prominences"].copy()
        heights.sort()
        return heights

    @property
    def mean_prominence(self) -> float:
        return self.sorted_heights.mean()

    @cached_property
    def significant_wave_prominence(self) -> float:
        """The significant wave prominence of the signal.

        Computes the average of the top third largest wave prominences.
        """
        return np.mean(self.sorted_heights[-(len(self.sorted_heights) // 3) :])

    @overload
    def get_peaks(self, threshold: float, index: bool = True) -> utils.IntArray:
        pass

    @overload
    def get_peaks(self, threshold: float, index: bool = False) -> utils.TimeArray:
        pass

    def get_peaks(
        self, threshold: float, index: bool = True
    ) -> utils.IntArray | utils.TimeArray:
        """Get positions of peaks that exceed a given threshold.

        Parameters
        ----------
        threshold
            Threshold for peaks in units of the significant wave prominence.
        index
            If True, return the peak positions as indices in the time series.
            If False (default), returns positions using the time stamps given in
            the input time array.

        Returns
        -------
        npt.NDArray
            Positions where the signal exceeds threshold * significant_wave_prominence.
        """
        peaks = self._all_peaks_idx if index else self.all_peaks
        return peaks[
            self.properties["prominences"]
            > threshold * self.significant_wave_prominence
        ]

    def get_peak_prominences(self, threshold: float) -> utils.NumArray:
        """Get the prominence of all peaks that exceed a given threshold.

        Parameters
        ----------
        threshold
            Threshold for peaks in units of the significant wave prominence.

        Returns
        -------
        npt.NDArray
            Peaks in the signal that exceed threshold * significant_wave_prominence.
        """
        return self.properties["prominences"][
            self.properties["prominences"]
            > threshold * self.significant_wave_prominence
        ]

    @overload
    def min_distance(self, threshold: float, index: bool = True) -> int:
        pass

    @overload
    def min_distance(
        self, threshold: float, index: bool = False
    ) -> float | np.timedelta64 | timedelta:
        pass

    def min_distance(
        self, threshold: float, index: bool = True
    ) -> int | float | np.timedelta64 | timedelta:
        """Return the minimum distance between peaks above a given threshold.

        Parameters
        ----------
        threshold
            Threshold for peaks in units of the significant wave height.
        index
            If True, return the minimum distance in array indices. If False
            (default), returns the distance in units of the time stamps given in
            the input time array.
        Returns
        -------
        """
        peaks = self.get_peaks(threshold=threshold, index=index)
        return min(np.diff(peaks))

    def skewness(self):
        return scipy.stats.skew(self.signal, axis=0)

    def kurtosis(self):
        return scipy.stats.kurtosis(self.signal, axis=0)

    def time_until_next_peak(
        self, threshold: float, pad: bool = True
    ) -> utils.IntArray:
        """Time until next peak above a given threshold for each step in the series.

        Returns zero on the day of a peak.

        Parameters
        ----------
        threshold
            Threshold for peaks in units of the significant wave height.
        pad
            If True, pad the end of the output with -1 so it has the same length as
            the time series.
        """
        peak_indices = self.get_peaks(threshold=threshold, index=True)
        return self.time_until(peak_indices, pad=pad)

    def time_since_last_peak(
        self, threshold: float, pad: bool = True
    ) -> utils.IntArray:
        """Time since last peak above a given threshold for each step in the series.

        Returns zero on the day of a peak.

        Parameters
        ----------
        threshold
            Threshold for peaks in units of the significant wave prominence.
        pad
            If True, pad the start of the output with -1 so it has the same length as
            the time series.
        """
        peak_indices = self.get_peaks(threshold=threshold, index=True)
        return self.time_since(peak_indices, pad=pad)

    def time_until(
        self,
        events: utils.IntArray | Sequence[int],
        pad: bool = True,
    ) -> utils.IntArray:
        """Time until the next of a given list of events, for each point in the series.

        Parameters
        ----------
        events
            Indices of events in the time series.
        pad
            If True, pad the end of the output with -1 so it has the same length as
            the signal.
        """
        # add a ficticious event at position -1 to start measuring from
        event_indices = np.insert(events, 0, -1)
        tu = np.concatenate(
            [
                np.arange(event_indices[n] - event_indices[n - 1] - 1, -1, -1)
                for n in range(1, len(event_indices))
            ]
        )
        if pad:
            return np.concatenate(
                [tu, -1 * np.ones(len(self.signal) - len(tu), dtype=int)]
            )
        return tu

    def time_since(
        self,
        events: utils.IntArray | Sequence[int],
        pad: bool = True,
    ) -> utils.IntArray:
        """Time since the last of a given list of events, for each point in the series.

        Parameters
        ----------
        events
            Indices of events in the time series.
        pad
            If True, pad the start of the output with -1 so it has the same length as
            the signal.
        """
        # add a ficticious event at position n so we measure up to the last time step
        event_indices = np.append(events, len(self.signal))
        ts = np.concatenate(
            [
                np.arange(0, event_indices[n] - event_indices[n - 1])
                for n in range(1, len(event_indices))
            ]
        )
        if pad:
            return np.concatenate([np.ones(event_indices[0], dtype=int) * -1, ts])
        return ts

    def get_envelope_wave(
        self, percentile: float, name: str | None = None
    ) -> TimeSeries:
        """Compute the envelope wave and return as a new TimeSeries.

        First smooths the data by performing a fast fourier transform of the
        signal and discarding any small components. Then uses a Hilbert transorm
        and takes the absolute value to compute the envelope wave.

        Parameters
        -----------
        percentile:
            Percentile below which low amplitude components of the input signal
            are removed in frequency space.

        Returns:
        ---------
        TimeSeries
            The envelope wave of the signal.
        """
        envelope_signal = core.get_envelope_wave(
            signal=self.signal, percentile=percentile
        )
        return TimeSeries(
            signal=envelope_signal,
            time=self.time,
            name=f"{self.name}_env_{percentile}%" if name is None else name,
        )
