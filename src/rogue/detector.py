import numpy as np

from .time_series import TimeSeries


class RogueWaveDetector:
    """Class for monitoring a signal in real time and detecting rogue waves.

    TODO: should support adding new datapoints to the end of a time series, and
    subsequently calculating an updated rogue wave warning. Should be smart, don't need
    to re-run real time simulation everytime a new datapoint is added, just need to do
    the calculation for the latest day.
    """

    def __init__(
        self,
        time_series: TimeSeries,
        percentile: float,
    ):
        self.time_series = time_series
        self._percentile = percentile
        self.envelope_wave = self.time_series.get_envelope_wave(
            percentile=self._percentile
        )

    def append(self, x: float, t: float | np.datetime64):
        self.time_series.append(x, t)
        self.envelope_wave = self.time_series.get_envelope_wave(
            percentile=self._percentile
        )
