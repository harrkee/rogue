from collections.abc import Sequence
from datetime import datetime, timedelta
from functools import cached_property
from typing import overload

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.signal
import scipy.stats

# TODO typing is a bit crazy, pandas Series are annoying. Can we improve?
NumArray1D = (
    Sequence[float | int] 
    | np.ndarray[tuple[int], np.dtype[np.float64 | np.int64]] 
    | pd.Series
)
TimeArray1D = (
    Sequence[float | int | np.datetime64 | datetime] 
    | np.ndarray[tuple[int], np.dtype[np.float64 | np.int64 | np.datetime64]] 
    | pd.Series
)


class SignalAnalyzer:
    """Helper class to calculate properties of peaks in a time series.

    Parameters
    ----------
    signal

    threshold
    
    time
        Optional time stamps corresponding to the signal. If None, integer timestamps are
        used from [0,N) where N=len(signal).

    """

    def __init__(self, signal: NumArray1D, time: TimeArray1D | None = None):        
        self.signal = np.asarray(signal)
        self.time = np.asarray(time) if time is not None else np.arange(len(self.signal))

        if len(self.time) != len(self.signal):
            raise ValueError("signal and time must be the same length")

        self._all_peaks_idx, self.properties = scipy.signal.find_peaks(
            self.signal, height=0, threshold=0, prominence=0
        )
        
        # all_peaks contains user-provided time stamps, _all_peaks_idx uses arr indices
        self.all_peaks = self.time[self._all_peaks_idx]

    @cached_property
    def sorted_heights(self) -> npt.NDArray:
        """Peak prominences sorted in ascending order."""
        # Sort prominences so top third can be found
        heights = self.properties["prominences"].copy()
        heights.sort()
        return heights

    @property
    def mean_prominence(self) -> float:
        return self.sorted_heights.mean()

    @cached_property
    def significant_wave_height(self) -> float:
        """The significant wave height of the signal.
        
        Computes the average of the top third largest wave heights.
        """
        return np.mean(self.sorted_heights[-(len(self.sorted_heights) // 3):])


    def get_peaks(self, threshold: float, index: bool = True) -> npt.NDArray:
        """Get positions of peaks that exceed a given threshold.
        
        Parameters
        ----------
        threshold
            Threshold for peaks in units of the significant wave height.
        index
            If True, return the peak positions as indices in the time series. If False (default),
            returns positions using the time stamps given in the input time array.  
        
        Returns
        -------
        npt.NDArray
            Positions where the signal exceeds threshold * significant_wave_height.
        """
        peaks = self._all_peaks_idx if index else self.all_peaks
        return peaks[
            self.properties["prominences"]
            > threshold * self.significant_wave_height
        ]

    def get_peak_heights(self, threshold: float) -> npt.NDArray:
        """Get the heights of all peaks that exceed a given threshold.
        
        Parameters
        ----------
        threshold
            Threshold for peaks in units of the significant wave height.
            
        Returns
        -------
        npt.NDArray
            Peaks in the signal that exceed threshold * significant_wave_height.
        """
        return self.properties["prominences"][
            self.properties["prominences"]
            > threshold * self.significant_wave_height
        ]

    @overload
    def min_distance(self, threshold: float, index: bool = True) -> int:
        pass
    
    @overload
    def min_distance(self, threshold: float, index: bool = False) -> float | np.timedelta64 | timedelta:
        pass

    def min_distance(self, threshold: float, index: bool = True) ->  int | float | np.timedelta64 | timedelta:
        """Return the minimum distance between peaks above a given threshold.
        
        Parameters
        ----------
        threshold
            Threshold for peaks in units of the significant wave height.
        index
            If True, return the minimum distance in array indices. If False (default),
            returns the distance in units of the time stamps given in the input time array. 
        Returns
        -------
        """
        peaks = self.get_peaks(threshold=threshold, index=index)
        return min(np.diff(peaks))

    def skewness(self):
        return scipy.stats.skew(self.signal, axis=0)
    
    def kurtosis(self):
        return scipy.stats.kurtosis(self.signal, axis=0)
    
    
    def time_until_next_peak(self, threshold: float) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
        """Time until next peak above a given threshold for each step in the time series.
        
        Returns zero on the day of a peak.
        
        TODO: returned in index units only (so it assumed each step is equal in size?), can we do real time?
        """
        peak_indices = self.get_peaks(threshold=threshold, index=True)
        
        # add a ficticious peak at position -1 to start measuring from
        peak_indices = np.insert(peak_indices, 0, -1)
        return np.concatenate([
            np.arange(peak_indices[n] - peak_indices[n-1] - 1, -1, -1)
            for n in range(1, len(peak_indices))
        ])
        
        
    def time_since_last_peak(self, threshold: float) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
        """Time since last peak above a given threshold for each step in the time series.
        
        Returns zero on the day of a peak.
        
        TODO: returned in index units only (so it assumed each step is equal in size?), can we do real time?
        """
        peak_indices = self.get_peaks(threshold=threshold, index=True)
        
        # add a ficticious peak at position n so we measure up to the last time step
        peak_indices = np.append(peak_indices, len(self.signal))
        tslp = np.concatenate([
            np.arange(0, peak_indices[n] - peak_indices[n-1])
            for n in range(1, len(peak_indices))
        ])
        
        # pad the start with zeroes
        return np.insert(tslp, 0, np.zeros(peak_indices[0]))
