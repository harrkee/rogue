from functools import cached_property

import numpy as np
import pandas as pd

from . import core, utils
from .time_series import TimeSeries


class PredictionMetrics:
    """Given a time series and a warning signal, analyse performance

    Parameters
    ----------
    time_series
        Time series for which the warning signal is compared. Peaks in this time series
        should be predicted by the warning signal.
    warning_signal
        Peak warning indicator. Unfiltered.
    peak_threshold
        Threshold for peaks in units of the significant wave height.
    warning_threshold
        Threshold for the warning signal.
    potential_window
        Length of data from which the potential was extracted to compute the warning
        signal.
    search_window
        Number of days used for searching backwards to compute the warning signal.
    """

    def __init__(
        self,
        time_series: TimeSeries,
        warning_signal: utils.FloatArray,
        peak_threshold: float,
        warning_threshold: float,
        potential_window: int,
        search_window: int,
        secondary_peak_threshold: float,
        two_tier: bool = False,
    ):
        self.time_series = time_series
        self.warning_signal = warning_signal
        self.two_tier = two_tier

        self.peak_indices = self.time_series.get_peaks(
            threshold=peak_threshold, index=True
        )
        self.secondary_peak_indices = self.time_series.get_peaks(
            threshold=secondary_peak_threshold, index=True
        )

        self.tslp = self.time_series.time_since_last_peak(peak_threshold, pad=True)
        self.tunp = self.time_series.time_until_next_peak(peak_threshold, pad=True)

        self.sec_tslp = self.time_series.time_since_last_peak(
            secondary_peak_threshold, pad=True
        )
        self.sec_tunp = self.time_series.time_until_next_peak(
            secondary_peak_threshold, pad=True
        )

        (self.warning_signal_filtered, self.first_warnings) = (
            core.warnings_above_threshold(warning_signal, warning_threshold)
        )
        # incides where the warning signal is non zero, and above threshold
        self.warning_signal_filtered_indices = np.asarray(
            [i for i, ws in enumerate(self.warning_signal_filtered) if ws > 0],
            dtype=int,
        )

        self.potential_window = potential_window
        self.search_window = search_window

    @cached_property
    def peak_to_warning_index_map(self):
        """Assign warning signals to peaks in the time series.

        Return a map {peak index: [list of warning signal indices]}
        """
        peak2warning_map = {}
        prev_peak_index = -1
        for peak_index in self.peak_indices:
            peak2warning_map[int(peak_index)] = self.warning_signal_filtered_indices[
                # less that 3 windows before the peak
                (
                    self.warning_signal_filtered_indices - peak_index
                    > -3 * self.potential_window
                )
                # ... but more than 1 window away from previous peak
                & (
                    self.warning_signal_filtered_indices - prev_peak_index
                    > self.potential_window
                )
                # and up to one search window after the peak
                & (
                    self.warning_signal_filtered_indices - peak_index
                    < self.search_window
                )
            ]
            prev_peak_index = peak_index
        return peak2warning_map

    @cached_property
    def warning_to_peak_index_map(self):
        """Assign peaks to warning signals.

        Return a map {warning index: peak index}.
        """
        peak2warning_map = self.peak_to_warning_index_map
        warning2peak_map = {}
        for peak_index, warning_indices in peak2warning_map.items():
            for w_idx in warning_indices:
                if w_idx in warning2peak_map:
                    raise RuntimeError(
                        f"Warning signal at index {w_idx} has been mapped to more "
                        "than one peak"
                    )
                warning2peak_map[int(w_idx)] = peak_index
        return warning2peak_map

    def signal_df(self) -> pd.DataFrame:
        """Dataframe of first signal appearances.

        Tabulates properties of points where warning signals first appear.
        """
        df = pd.DataFrame(
            columns=[
                "date",
                "first signal index",
                "days before next peak",
                "days since last peak",
                "false alert",
                "late alert",
            ]
        )
        first_signal_indices = [
            x + 1
            for x in core.get_indices_of_ve_sign_change(self.warning_signal_filtered)
        ]
        df["first signal index"] = first_signal_indices
        df["date"] = self.time_series.time[first_signal_indices]
        df["days before next peak"] = self.tunp[first_signal_indices]
        df["days since last peak"] = self.tslp[first_signal_indices]
        df["false alert"] = ~df["first signal index"].isin(
            self.warning_to_peak_index_map
        )
        df["late alert"] = (df["days since last peak"] < self.search_window) & (
            df["days since last peak"] != -1
        )
        return df

    def peak_df(self) -> pd.DataFrame:
        """Dataframe of peaks in the time series.

        Tabulates properties of peaks in the time series.
        """
        df = pd.DataFrame(
            columns=[
                "date",
                "peak index",
                "predicted",
                "days since last warning",
            ]
        )
        df["peak index"] = self.peak_indices
        df["date"] = self.time_series.time[self.peak_indices]
        time_since_warning = self.time_series.time_since(
            self.warning_signal_filtered_indices, pad=True
        )
        df["days since last warning"] = time_since_warning[self.peak_indices]
        df["predicted"] = [
            (w[0] < p if len(w) > 0 else False)
            for p, w in self.peak_to_warning_index_map.items()
        ]
        return df

    def df_combined(self) -> pd.DataFrame:
        """Combined dataframe of peaks and warnings in chronological order."""
        signal_df = self.signal_df()
        signal_df.insert(1, "type", "warning signal")
        peak_df = self.peak_df()
        peak_df["type"] = "peak"

        df = pd.concat([signal_df, peak_df])
        return df.sort_values(by="date")

    def df_numeric(self) -> pd.DataFrame:
        """Return metrics as a dataframe, returning all data in numerical format."""
        time_index = pd.Series(self.time_series.time, name="date")
        time_index = time_index.reset_index().set_index("date")
        warning_table = pd.DataFrame(
            index=time_index["index"],
            columns=[
                "date",
                "first warnings",
                "days before next peak",
                "days since last peak",
                "peaks",
                "false alert",
                "late alert",
                "no alert",
                "days since last warning",
            ],
        )

        warning_table.loc[self.first_warnings.astype(bool), "first warnings"] = 1
        warning_table.loc[self.peak_indices, "peaks"] = 1

        if self.two_tier == True:
            warning_table.loc[self.secondary_peak_indices, "secondary peaks"] = 1

        warning_table = warning_table.dropna(how="all")

        warning_table["days before next peak"] = self.tunp[warning_table.index]
        warning_table["days since last peak"] = self.tslp[warning_table.index]

        if self.two_tier == True:
            warning_table["days before next secondary peak"] = self.sec_tunp[
                warning_table.index
            ]
            warning_table["days since last secondary peak"] = self.sec_tslp[
                warning_table.index
            ]

        warning_table["date"] = self.time_series.time[warning_table.index]

        warnings_filt_no_peaks = self.warning_signal_filtered.copy()
        warnings_filt_no_peaks[self.peak_indices] = 0

        tslw = self.time_series.time_since(
            time_index.loc[warnings_filt_no_peaks.astype(bool), "index"].values
        )
        warning_table["days since last warning"] = tslw[warning_table.index]

        warning_table.loc[
            (warning_table["first warnings"] == 1)
            & (
                (warning_table["days before next peak"] > 3 * self.potential_window)
                | (warning_table["days before next peak"] == -1)
            )
            & (
                (warning_table["days since last peak"] >= self.search_window)
                | (warning_table["days since last peak"] == -1)
            ),
            "false alert",
        ] = 1
        warning_table.loc[
            (warning_table["first warnings"] == 1)
            & (warning_table["days since last peak"] < self.search_window)
            & (warning_table["days since last peak"] != -1),
            "late alert",
        ] = 1

        warning_table.index.name = "date index"
        warning_table = warning_table.reset_index()
        warning_table_peak_index = warning_table[warning_table["peaks"] == 1].index

        for peak in warning_table_peak_index:
            if peak != 0:
                if (
                    (warning_table.loc[peak - 1, "peaks"] == 1)
                    | (
                        warning_table.loc[peak - 1, "days before next peak"]
                        > 3 * self.potential_window
                    )
                    | (
                        (
                            warning_table.loc[peak - 1, "days since last peak"]
                            < self.potential_window
                        )
                        & (warning_table.loc[peak - 1, "days since last peak"] != -1)
                    )
                ):
                    warning_table.loc[peak, "no alert"] = 1
            else:
                warning_table.loc[peak, "no alert"] = 1

        if self.two_tier == True:
            warning_table.loc[
                (warning_table["false alert"] == 1)
                & (
                    warning_table["days before next secondary peak"]
                    <= 3 * self.potential_window
                )
                & (warning_table["days before next secondary peak"] != -1),
                "secondary alert",
            ] = 1
            warning_table.loc[
                (warning_table["false alert"] == 1)
                & (warning_table["days since last secondary peak"] < 10)
                & (warning_table["days since last secondary peak"] != -1),
                "secondary alert (late)",
            ] = 1

            warning_table = warning_table[
                [
                    "date index",
                    "date",
                    "first warnings",
                    "days before next peak",
                    "days since last peak",
                    "peaks",
                    "false alert",
                    "late alert",
                    "no alert",
                    "days since last warning",
                    "secondary alert",
                    "secondary alert (late)",
                    "secondary peaks",
                    "days before next secondary peak",
                    "days since last secondary peak",
                ]
            ]

        return warning_table

    def statdict(self, L, filter=False) -> dict:
        """
        Dictionary of statistics
        """

        dictionary = {}
        df = self.df_numeric()

        if filter:
            # if filter is on, only calculate statistics for results
            # more than 3 windows from the start of the dataset
            df = df[df["date index"] > 3 * L]

        # false alert percentage
        dictionary["false alert %"] = (
            df["false alert"].sum() / df["first warnings"].sum()
        )

        dictionary["false alerts"] = df["false alert"].sum()

        # detection percentage
        dictionary["detection %"] = 1 - df["no alert"].sum() / df["peaks"].sum()
        dictionary["peaks not detected"] = df["no alert"].sum()

        # precision
        dictionary["precision"] = (
            1
            - df[["false alert", "late alert"]].sum().sum() / df["first warnings"].sum()
        )

        # precision (excl. late signals)
        dictionary["precision (excl. late)"] = (
            1 - df["false alert"].sum() / df["first warnings"].sum()
        )

        # mean time signal appears before peak
        dictionary["mean warning time"] = df.loc[
            (df["first warnings"] == 1)
            & (df["late alert"] != 1)
            & (df["false alert"] != 1),
            "days before next peak",
        ].mean()

        if self.two_tier == True:
            # false alert percentage (excl. secondary alerts)
            dictionary["false alert (excl. secondary) %"] = (
                df["false alert"].sum() - df["secondary alert"].sum()
            ) / df["first warnings"].sum()
            # precision (excl. secondary alerts)
            dictionary["precision (excl. secondary)"] = (
                1
                - (
                    df[["false alert", "late alert"]].sum().sum()
                    - df["secondary alert"].sum()
                )
                / df["first warnings"].sum()
            )
            # precision (excl. secondary alerts and late alerts)
            dictionary["precision (excl. late and secondary)"] = (
                1
                - (df["false alert"].sum() - df["secondary alert"].sum())
                / df["first warnings"].sum()
            )
        return dictionary
