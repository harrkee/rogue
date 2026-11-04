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
        Peak warning indicated. Unfiltered.
    peak_threshold
        Threshold for peaks in units of the significant wave height.
    warning_threshold
        Threshold for the warning signal.
    """

    def __init__(
        self,
        time_series: TimeSeries,
        warning_signal: utils.FloatArray1D,
        peak_threshold: float,
        warning_threshold: float,
        potential_window: int,
    ):
        self.time_series = time_series
        self.warning_signal = warning_signal

        self.peak_indices = self.time_series.get_peaks(
            threshold=peak_threshold, index=True
        )

        self.tslp = self.time_series.time_since_last_peak(peak_threshold, pad=True)
        self.tunp = self.time_series.time_until_next_peak(peak_threshold, pad=True)

        (self.warning_signal_filtered, self.first_warnings) = (
            core.warnings_above_threshold(warning_signal, warning_threshold)
        )

        self.potential_window = potential_window

    def df(self) -> pd.DataFrame:
        """Return metrics as a dataframe

        TODO: this is just copy-pasting Rosie's functions. Don't understand most of it,
        can probably be improved in some ways. What is the magic number 10 for?
        """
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
            ],
        )

        warning_table.loc[self.first_warnings.astype(bool), "first warnings"] = 1
        warning_table.loc[self.peak_indices, "peaks"] = 1
        warning_table = warning_table.dropna(how="all")

        warning_table["days before next peak"] = self.tunp[warning_table.index]
        warning_table["days since last peak"] = self.tslp[warning_table.index]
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
                (warning_table["days since last peak"] >= 10)
                | (warning_table["days since last peak"] == -1)
            ),
            "false alert",
        ] = 1
        warning_table.loc[
            (warning_table["first warnings"] == 1)
            & (warning_table["days since last peak"] < 10)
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
                        warning_table.loc[peak - 1, "days since last warning"]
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

        return warning_table

    def statdict(self) -> dict:
        """
        Dictionary of statistics
        """

        dictionary = {}
        df = self.df()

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

        return dictionary
