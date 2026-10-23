"""
====================================================================
VIX, VXO or VSTOXX index: data analysis and extreme event prediction
====================================================================

"""

# %%
# Import libraries
import pathlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy as sp
from numpy.linalg import eig


# %%
# -------------------------------------
# ---------FFT to clean data-----------
# -------------------------------------
# %%
def FFT(X, N, percentile):
    """
    Fast Fourier Transform function to smooth VOL data,
    followed by taking the absolute value of the analytic signal to extract the extract wave envelope.

    Parameters
    -----------
    X: unprocessed time series

    N: length of time series

    percentile: percentile of peaks below which low amplitude components of the VOL are removed in frequency space
        This is anything below the 90th percentile for the typical VOL: the top 10% of values are kept

    Returns:
    ---------

    amplitude_envelope: the envelope of the time series (VOL)

    """
    # Preventing spikes due to Hilbert assumption of periodicity. Make an even extension of 'signal'
    Y = np.concatenate((X[::-1], X))

    fft1 = np.fft.fft(Y) / 2 / N  # calculates normalized FFT

    cutoff_low = np.percentile(np.abs(fft1), percentile)  # percentile as a cutoff

    for ii in range(2 * N):  # i .e. for each values of the index
        if abs(fft1[ii]) < cutoff_low:
            # for whatever defined cutoff, if freq comp is less
            # sets it to 0 (eliminates freq comps (noise))
            fft1[ii] = 0.0

    VOL1 = (
        np.real(np.fft.ifft(fft1)) * 2 * N
    )  # calculates IFFT, after removing low peaks

    # The amplitude envelope is given by the absolute value of the analytic signal
    VOL2 = abs(sp.signal.hilbert(VOL1))

    # Get the amplitude of the second half
    amplitude_envelope = np.abs(VOL2[N:])

    return amplitude_envelope


# -------------------------------------
# --------significant wave height------
# -------------------------------------


@dataclass
class SWH:
    all_peaks: float
    all_peaks_raw: float
    properties: dict
    properties_raw: dict
    mean_prominence: float
    mean_prominence_raw: float
    swh: float
    swh_raw: float
    peaks: float
    peaks_low: float
    peaks_raw: float
    peak_heights: float
    min_peaks: float


# %%
def SWH_func(X, Y, cutoff, cutoff_low):
    """
    Function to create an instance of the SWH class:
    - Identify all peaks in raw and processed signal
    - Get prominences
    - Find significant wave height based on full dataset
    - Identify all rogue waves
    - Find the minimum distance between all peaks

    Parameters
    -----------
    X: time series

    Y: unprocessed time series

    cutoff: value of the eigenvalue gradient beyond which is considered a signal

    cutoff_low: lower value of cutoff

    Returns:
    ---------

    SWH: instance of the SWH class

    """
    # Find the significant wave height of the VOL based on all values passed
    # Wave height is the vertical distance from trough to crest (only if average surface elevation is crossed)
    # Peak prominence is how much a wave rises above the surrounding area
    # - The minimal amount one would need to descend from a peak before being able to ascend a higher peak

    # find the peaks and their properties for the cleaned and raw data
    all_peaks, properties = sp.signal.find_peaks(X, height=0, threshold=0, prominence=0)
    all_peaks_raw, properties_raw = sp.signal.find_peaks(
        Y, height=0, threshold=0, prominence=0
    )

    # Sort prominences so top third can be found
    heights = properties["prominences"].copy()
    heights.sort()
    mean_prominence = heights.mean()

    # Take the average of the top third (approx) of wave heights
    swh = sum(heights[-int(len(heights) / 3) :]) / int(len(heights) / 3)

    # Sort prominences so top third can be found
    heights_raw = properties_raw["prominences"].copy()
    heights_raw.sort()
    mean_prominence_raw = heights_raw.mean()

    # Take the average of the top third (approx) of wave heights
    swh_raw = sum(heights_raw[-int(len(heights_raw) / 3) :]) / int(len(heights_raw) / 3)

    # Rouge waves must be greater than 2x or 2.5x the swh
    peaks = all_peaks[properties["prominences"] > cutoff * swh]
    peaks_low = all_peaks[properties["prominences"] > cutoff_low * swh]
    peak_heights = properties["prominences"][properties["prominences"] > cutoff * swh]
    peaks_raw = all_peaks_raw[properties_raw["prominences"] > cutoff * swh_raw]

    # Find the minimum distance between peaks
    min_peaks = min(np.diff(peaks))

    return SWH(
        all_peaks,
        all_peaks_raw,
        properties,
        properties_raw,
        mean_prominence,
        mean_prominence_raw,
        swh,
        swh_raw,
        peaks,
        peaks_low,
        peaks_raw,
        peak_heights,
        min_peaks,
    )


# -----------------------------------------
# ---------Peaks---------------------------
# -----------------------------------------
def peak_days(data_frame, peaks):
    """
    Function to calculate the number of days between rogue waves in the time series

    Parameters
    -----------
    data_frame: a dataframe containing the time series and a corresponding date index

    peaks: the index locations of rogue wave peaks in the dataframe

    Returns:
    ---------

    data_frame: a dataframe containing the time series and a corresponding date index

    """
    # Find how many days it has been since the last peak in the VOL
    for p, peak in enumerate(peaks):
        if p < len(peaks) - 1:
            data_frame.loc[peaks[p] : peaks[p + 1], "days since last peak"] = (
                data_frame.loc[peak : peaks[p + 1], "date index"]
                - data_frame.loc[peak, "date index"]
            )
        else:
            data_frame.loc[peaks[p] :, "days since last peak"] = (
                data_frame.loc[peak:, "date index"] - data_frame.loc[peak, "date index"]
            )
    # Find how many days it is until the next peak in the VOL
    for p, peak in enumerate(peaks):
        if p == 0:
            data_frame.loc[: peaks[p], "days before next peak"] = (
                data_frame.loc[peak, "date index"] - data_frame.loc[:peak, "date index"]
            )
        else:
            data_frame.loc[peaks[p - 1] + 1 : peaks[p], "days before next peak"] = (
                data_frame.loc[peak, "date index"]
                - data_frame.loc[peaks[p - 1] + 1 : peak, "date index"]
            )

    return data_frame


def low_peak_days(data_frame, peaks):
    """
    Function to calculate the number of days between rogue waves in the time series

    Parameters
    -----------
    data_frame: a dataframe containing the time series and a corresponding date index

    peaks: the index locations of rogue wave peaks in the dataframe

    Returns:
    ---------

    data_frame: a dataframe containing the time series and a corresponding date index

    """
    # Find how many days it has been since the last peak in the VOL
    for p, peak in enumerate(peaks):
        if p < len(peaks) - 1:
            data_frame.loc[peaks[p] : peaks[p + 1], "days since last low peak"] = (
                data_frame.loc[peak : peaks[p + 1], "date index"]
                - data_frame.loc[peak, "date index"]
            )
        else:
            data_frame.loc[peaks[p] :, "days since last low peak"] = (
                data_frame.loc[peak:, "date index"] - data_frame.loc[peak, "date index"]
            )
    # Find how many days it is until the next peak in the VOL
    for p, peak in enumerate(peaks):
        if p == 0:
            data_frame.loc[: peaks[p], "days before next low peak"] = (
                data_frame.loc[peak, "date index"] - data_frame.loc[:peak, "date index"]
            )
        else:
            data_frame.loc[peaks[p - 1] + 1 : peaks[p], "days before next low peak"] = (
                data_frame.loc[peak, "date index"]
                - data_frame.loc[peaks[p - 1] + 1 : peak, "date index"]
            )

    return data_frame


# -------------------------------------
# -----------Power law decay-----------
# -------------------------------------
# %%
# Omori function
def func(t, K, t0, p):
    return K * ((t + t0) ** (1 - p) - t0 ** (1 - p)) / (1 - p)


def func2(t, K, t0):
    return K * np.log(t / t0 + 1)


# %%
# Counting aftershocks
def wave_count(data_frame, peaks, swh, swh_raw):
    """
    Function to count the number of waves exceeding the significant wave height after an extreme event

    Parameters
    -----------
    data_frame: a dataframe containing the time series and a corresponding date index

    peaks: the index locations of rogue wave peaks in the dataframe

    swh: significant wave height for the processed time series

    swh_raw: significant wave height for the unprocessed time series

    Returns:
    ---------

    data_frame: a dataframe containing the time series and a corresponding date index

    """
    for p, peak in enumerate(peaks):
        if p < len(peaks) - 1:
            data_frame.loc[peaks[p] : peaks[p + 1], "wave count"] = (
                data_frame.loc[peak : peaks[p + 1], "heights"] > swh
            ).cumsum()
            data_frame.loc[peaks[p] : peaks[p + 1], "raw wave count"] = (
                data_frame.loc[peak : peaks[p + 1], "raw heights"] > swh_raw
            ).cumsum()
        else:
            data_frame.loc[peaks[p] :, "wave count"] = (
                data_frame.loc[peak:, "heights"] > swh
            ).cumsum()
            data_frame.loc[peaks[p] :, "raw wave count"] = (
                data_frame.loc[peak:, "raw heights"] > swh_raw
            ).cumsum()
    return data_frame


# -------------------------------------
# --------------moments----------------
# -------------------------------------
# %%
def skew(X, L):
    skew = np.zeros(N)
    # for loop to calcuate the skewness for entire VOL
    for i in range(L, N):
        skew[i] = sp.stats.skew(X[i - L : i], axis=0, bias=True)

    return skew


def kurt(X, L):
    # for loop to calcuate the kurtosis for entire VOL
    kurt = np.zeros(N)

    for i in range(L, N):
        kurt[i] = sp.stats.kurtosis(X[i - L : i], axis=0, bias=True)

    return kurt


def pmoment_fn(x, p):
    # calculates pth moment
    pmoment = np.mean(np.power(x - np.mean(x), p)) / np.power(
        np.mean(np.power(x - np.mean(x), 2)), p / 2
    )

    return pmoment


# %%
# -----------------------------------------
# ---------Anderson localisation-----------
# -----------------------------------------
def width(v):
    """
    Function to calculate eigenvector width

    Parameters
    -----------
    v: eigenvector

    Returns
    --------

    res1: average width of the peak

    res2: average position of the peak
    """
    # calculates eigenvec width
    # input : v=eigenvector
    # outputs :
    # res1=average width of the peak
    # res2 = average position of the peak
    N = len(v)
    t = np.linspace(0, N - 1, N)
    max_value = max(v)
    max_index = np.argmax(v)

    res1 = np.sqrt(
        np.trapezoid((v * v) * np.power((t - t[max_index]), 2)) / np.trapezoid(v * v)
    )  # calc ave width
    res2 = np.sqrt(
        np.trapezoid((v * v) * (t * t)) / np.trapezoid(v * v)
    )  # calculate ave pos (should approx correspond to t0)

    return res1, res2


def anderson(t, A):
    """
    Function to calculate eigenvectors and eigenvealues of a given potential

    Parameters
    -----------
    t: time (array)

    A: potential (array)

    Returns
    --------

    eigenvec: matrix where each column is an eigenvector

    eigenval: list of eigenvalues

    V: lowest eigenvector (corresponding to eigenvalue with most negative value)

    W: lowest eigenvalue (most negative value)

    """
    # anderson function , calculates eigenvector and eigenvalue

    n = len(t)  # t is the time
    dt = (t[-1] - t[0]) / (n - 1)  # dt is the step size

    B = np.ones(n - 1)

    # Determine the eigenvalue and the eigenvector
    # np.diag of a vector returns. matrix with the vector values on the diagonal
    W, V = eig(
        -1 / (2 * dt * dt) * (np.diag(B, 1) - 2 * np.identity(n) + np.diag(B, -1))
        + np.diag(A)
    )

    idx = W.argsort()[::-1]
    W = W[idx]
    V = V[:, idx]
    # 1st term is second derivative and 2nd term is the potential
    # V is a matrix whose columns represent the eigenvectors
    # W is a list whose elements are the eigenvalues

    # Last element is most negative for argsort
    eigenvec = V[:, -1].T  # lowest eigenvector
    eigenval = W[-1]  # lowest eigenvalue

    return eigenvec, eigenval, V, W


# -----------------------------------------
# ---------Eigenvalue algorithm------------
# -----------------------------------------
# %%
def eigenvalue_data(X, dates, L, N):
    """
    Function to collect data on the eigensystem for each point in the time series

    Parameters
    -----------

    X: time series of envelope wave

    dates: dates corresponding to X

    L: window size of potential

    N: length of X

    Returns:

    data_frame: data_frame containing minimum eigenvector distance, width, localisation,
                average width, adverage localisation, as well as the minimum eigenvalue and
                the skewness and kurtosis of the potential

    """

    data_frame = pd.DataFrame(
        index=dates[L - 1 :],
        columns=[
            "date index",
            "distance",
            "eigenvalue",
            "width",
            "localisation",
            "avg width",
            "avg loc",
            "skewness",
            "kurtosis",
        ],
    )

    eigendict = {}
    eigenvals = {}
    for N1 in range(N - L + 1):  # need to go to N-L
        # runs through each point of VOL from start to end
        # and calculates eigenvector & eigenvalue for each

        t = np.linspace(
            N1, N1 + L - 1, L
        )  # in matlab this goes from 1 to L, so here 0 to L-1
        A = -np.power(
            abs(X[N1 : N1 + L]), 2
        )  # want last element to be L-1 as we're starting at zero

        eigenvec, eigenval, V, W = anderson(t, A)

        max_value = np.max(eigenvec)
        max_index = np.argmin(eigenvec)  # eigenvector peaks are negative

        distance = L - max_index
        # position of eigenvector w.r.t . end of interval

        width1, width2 = width(abs(eigenvec))
        # calculate eigenvector width
        avg_width = 0.0
        avg_loc = 0.0
        for i in range(len(W)):
            avg_width = avg_width + width(abs(V[:, i]))[0] / len(W)
            avg_loc = avg_loc + (L - width(abs(V[:, i]))[1]) / L / len(W)

        data_frame.loc[dates[N1 + L - 1], :] = [
            N1 + L - 1,
            distance / L,
            eigenval,
            width1,
            width2,
            avg_width,
            avg_loc,
            sp.stats.skew(A, axis=0, bias=True),
            sp.stats.kurtosis(A, axis=0, bias=True) / 40,
        ]

        eigendict[N1 + L - 1] = V
        eigenvals[N1 + L - 1] = W

    return data_frame, eigendict, eigenvals


# %%
def real_time_eigenvalue_data(X, date_index, L, percentile):
    """
    Function to collect data on the eigensystem for each point in the time series
    without indtroducting future information

    Parameters
    -----------

    X: time series of envelope wave

    date_index: index of dates corresponding to X

    L: window size of potential

    percentile: percentile used for the FTT function,
        applied only to the available data up to the current data point

    Returns:

    eigenvals: dataframe containing eigenvalues for ten days up to the current date index

    """
    eigenvals = pd.DataFrame(index=date_index[L - 1 :], columns=list(range(-9, 1, 1)))
    # First date will be date number 88 for window size 80.
    for date in date_index[L - 1 + 9 :]:
        # envelope only goes up to date
        env = FFT(X[: date + 1], len(X[: date + 1]), percentile)
        # want 9 days up to and include date to be solved
        x = -9
        # start from 9 days before date, go up to date
        for N1 in range(date - 10 + 1, date + 1):  # need to go to N-L
            # runs through each point of VOL from start to end
            # and calculates eigenvector & eigenvalue for each
            # this will go from 0 to 79 (length = 80 window length) for the first date of 88, and continue from there
            t = np.linspace(
                N1 - L + 1, N1, L
            )  # in matlab this goes from 1 to L, so here 0 to L-1
            # env slice need a +1 to get a number of data points up to and including N1
            A = -np.power(abs(env[N1 - L + 1 : N1 + 1]), 2)

            eigenvec, eigenval, V, W = anderson(t, A)

            eigenvals.loc[date, x] = eigenval
            x += 1

    return eigenvals


# %%
# -----------------------------------------
# ------Eigenvalue gradient signal---------
# -----------------------------------------
# %%
# Find all sign changes for signal
def get_indices_of_sign_change(lst):
    arr = np.array(lst)
    sign_changes = np.where(np.diff(np.sign(arr)) != 0)[0]
    return sign_changes.tolist()


def get_indices_of_no_sign_change(lst):
    arr = np.array(lst)
    sign_changes = np.where(np.diff(np.sign(arr)) == 0)[0]
    return sign_changes.tolist()


# Find everwhere signal turns on
def get_indices_of_ve_sign_change(lst):
    arr = np.array(lst)
    sign_changes = np.where(np.diff(np.sign(arr)) > 0)[0]
    return sign_changes.tolist()


# Find everwhere signal turns off
def get_indices_of_nve_sign_change(lst):
    arr = np.array(lst)
    sign_changes = np.where(np.diff(np.sign(arr)) < 0)[0]
    return sign_changes.tolist()


# %%
def find_signals(data_frame, peaks, cutoff, cutoff_low):
    """
    Function to find warning signifiers of rogue waves
    More than one cutoff/method is used to find signals

    Parameters
    -----------

    data_frame: a dataframe containing results of the anderson algorithm

    peaks: the index locations of rogue wave peaks in the dataframe

    cutoff: value of the eigenvalue gradient beyond which is considered a signal

    cutoff_low: lower value of cutoff

    Returns
    --------

    data_frame: a dataframe containing results of the anderson algorithm

    """
    data_frame["eigenvalue gradient"] = np.gradient(abs(data_frame["eigenvalue"]))
    data_frame["VOL gradient"] = np.gradient(data_frame["FFT"])
    data_frame["width gradient"] = np.gradient(data_frame["width"])
    data_frame["gradient derivative"] = np.gradient(data_frame["eigenvalue gradient"])
    data_frame["distance derivative"] = np.gradient(data_frame["distance"])
    data_frame["gradient of VOL sq"] = np.gradient(data_frame["FFT"] ** 2)

    gradient_cuttoff_3 = data_frame.loc[
        data_frame["days before next peak"] > 3 * L, "eigenvalue gradient"
    ].max()
    gradient_cuttoff_2 = data_frame.loc[
        data_frame["days before next peak"] > 2 * L, "eigenvalue gradient"
    ].max()
    gradient_cuttoff = data_frame.loc[
        data_frame["days before next peak"] > L, "eigenvalue gradient"
    ].max()

    env_sq_gradient_cutoff = data_frame.loc[
        data_frame["days before next peak"] > 3 * L, "gradient of VOL sq"
    ].max()

    gradient_signal_1 = np.where(
        data_frame["eigenvalue gradient"].values > gradient_cuttoff, 0.5, np.nan
    )
    gradient_signal_2 = np.where(
        (data_frame["eigenvalue gradient"].values > gradient_cuttoff_2), 0.5, np.nan
    )
    gradient_signal_3 = np.where(
        (data_frame["eigenvalue gradient"].values > gradient_cuttoff_3), 0.5, np.nan
    )
    gradient_signal = np.where(
        data_frame["eigenvalue gradient"].values > cutoff, 0.5, np.nan
    )
    gradient_signal_low = np.where(
        data_frame["eigenvalue gradient"].values > cutoff_low, 0.5, np.nan
    )

    data_frame["signal"] = gradient_signal
    data_frame["signal low"] = gradient_signal_low

    data_frame["signal 1"] = gradient_signal_1
    data_frame["signal 2"] = gradient_signal_2
    data_frame["signal 3"] = gradient_signal_3
    data_frame["first signals"] = 0 * gradient_signal
    data_frame["last signals"] = 0 * gradient_signal

    env_sq_gradient_signal = np.where(
        data_frame["gradient of VOL sq"].values > env_sq_gradient_cutoff, 0.5, np.nan
    )
    data_frame["square signal"] = env_sq_gradient_signal
    data_frame["eigenvalue pct change"] = data_frame["eigenvalue"].pct_change()
    # look at eigenvector distance signal - Orla uses gradient
    data_frame["distance signal"] = np.where(
        data_frame["distance derivative"].values < -0.4, 0.5, np.nan
    )
    # Use the middle signal for assessment
    first_signal_indices = [
        x + L for x in get_indices_of_ve_sign_change(np.nan_to_num(gradient_signal_low))
    ]

    data_frame.loc[first_signal_indices, "first signals"] = 1
    last_signal_indices = [
        x + L - 1
        for x in get_indices_of_nve_sign_change(np.nan_to_num(gradient_signal_low))
    ]
    data_frame.loc[last_signal_indices, "last signals"] = 1
    data_frame["peaks"] = 0.0 * gradient_signal
    data_frame.loc[[i for i in peaks if i in data_frame.index], "peaks"] = 1

    return data_frame


# %%
# -------------------------------------
# --------Loading data-----------------
# -------------------------------------
# %%
# Choose volatility series
# series_name = "VIX"
# series_name = 'VXO'
series_name = "VSTOXX"
# %%
# This will read and write files to and from the parent folder
path = str(pathlib.Path(__file__).parent) + "/"
# %%
# Load VIX data
if series_name == "VIX":
    volatility_df = pd.read_csv(path + "vix_full.csv", index_col=0, header=0).dropna()

    volatility_df.rename(columns={"HIGH": "Raw"}, inplace=True)
    volatility_df.columns = volatility_df.columns.str.strip()
    volatility_df.index = pd.to_datetime(volatility_df.index)

    # VIX threshold for rogue peaks
    threshold = 300

# %%
# Load VXO data
if series_name == "VXO":
    volatility_df = pd.read_csv(path + "vxo_full.csv", index_col=0, header=0).dropna()
    volatility_df.index = pd.to_datetime(volatility_df.index)
    volatility_df.rename(columns={"High": "Raw"}, inplace=True)

    # VXO threshold for out-of-sample test
    threshold = 700
# %%
# Load VSTOXX data
if series_name == "VSTOXX":
    volatility_df = pd.read_csv(
        path + "vstoxx_full.csv", index_col=0, header=0
    ).dropna()
    volatility_df.rename(columns={"Indexvalue": "Raw"}, inplace=True)
    volatility_df.index = pd.to_datetime(volatility_df.index)

    # VSTOXX threshold for out-of-sample test
    threshold = 300
# %%
volatility_df.index.names = ["Date"]
# %%
#  Dates as datetime index
dates = volatility_df.index
date_index = pd.DataFrame(dates)
date_index = date_index.reset_index().set_index("Date")
volatility_df.index = dates
VOL = volatility_df.loc[:, "Raw"].values
VOL_raw = volatility_df.loc[:, "Raw"].values

# %%
N = len(VOL)

# %%
# --------------------------------------------
# --------FFT: extracting envelope wave------
# --------------------------------------------
percentile = 95
VOL = FFT(VOL_raw, N, percentile)
volatility_df["FFT"] = VOL
volatility_df["FFT"].to_csv(path + f"results/{series_name}_envelope.csv")
# %%
# --------------------------------------------
# -----------significant wave height----------
# --------------------------------------------
SWH_all = SWH_func(VOL, VOL_raw, 2.5, 2)
# %%
# Option to write SWH to file, can check for different percentiles
# attrs = vars(SWH_all)
# print(' \n'.join("%s: %s" % item for item in attrs.items()))
# with open(f"SWH_percentile_{percentile}.txt", "w") as text_file:
#     text_file.write(' \n'.join("%s: %s" % item for item in attrs.items()))
# %%
# Use date index for the VOL dataframe
volatility_df.reset_index(drop=False, inplace=True)
volatility_df["date index"] = volatility_df.index
# Find VOL wave heights above the swh following a crash
volatility_df.loc[SWH_all.all_peaks_raw, "raw heights"] = SWH_all.properties_raw[
    "prominences"
]
volatility_df.loc[SWH_all.all_peaks, "heights"] = SWH_all.properties["prominences"]
volatility_df = wave_count(volatility_df, SWH_all.peaks, SWH_all.swh, SWH_all.swh_raw)
# Find how many days it has been since the last peak in the VOL
volatility_df = peak_days(volatility_df, SWH_all.peaks)
volatility_df = low_peak_days(volatility_df, SWH_all.peaks_low)
# %%
# ------------------------------------------
# -----Eigenvalue algorithm real-time-------
# ------------------------------------------
# %%
# window size
L = 80
print(L)
# %%
# Same value of L and same cutoffs for VIX, VXO, and VSTOXX
cutoff = 74
cutoff_low = 50
# %%
# Run full algorithm and collect eigenvalue data
eigenvals = pd.DataFrame()
eigenvals = real_time_eigenvalue_data(
    VOL_raw, date_index["index"].values, L, percentile
)
# %%
# This takes the gradients along the columns i.e. one row at a time from date-9 to date
gradients = pd.DataFrame(
    np.gradient(abs(eigenvals), axis=1),
    index=eigenvals.index,
    columns=eigenvals.columns,
)

# %%
# ------------------------------------------
# --------------Find signals----------------
# ------------------------------------------
# %%
signals = pd.DataFrame(
    np.where(gradients > cutoff, 1, 0), index=eigenvals.index, columns=eigenvals.columns
)
signals = signals.replace(0, np.nan)
signals_filtered = signals.dropna(how="all")
# %%
# Use a lower cutoff to check for less accurate warnings
signals_low = pd.DataFrame(
    np.where(gradients > cutoff_low, 1, 0),
    index=eigenvals.index,
    columns=eigenvals.columns,
)
signals_low = signals_low.replace(0, np.nan)
signals_filtered_low = signals_low.dropna(how="all")
# %%
signal_count = signals_filtered[signals_filtered > 0].sum(axis=1)
signal_count_low = signals_filtered_low[signals_filtered_low > 0].sum(axis=1)
# %%
# Option to write results to file
# eigenvals.to_csv(path + f"results/{series_name}_rt_min_eigenvalues.csv", index=True)
# gradients.to_csv(path + f"results/{series_name}_rt_gradients.csv", index=True)
# %%
# Get max gradient in gradients matrix, associate it with last date of data
volatility_df.loc[L - 1 + 9 :, "max gradients"] = gradients.max(axis=1).loc[L - 1 + 9 :]
# Also get date signal appears in timeline to prevent false alerts
volatility_df.loc[L - 1 + 9 :, "max gradients date index"] = volatility_df.loc[
    L - 1 + 9 :, :
].index + gradients.loc[L - 1 + 9 :].idxmax(axis=1)
# %%
# Get the gradient on the last day in a row of 10
volatility_df.loc[L - 1 + 9 :, "last day gradient"] = gradients.loc[L - 1 + 9 :, 0]
# %%
# Calculate cross correlation between the maximum eigenvalue gradient and the highs of the VOL
tau_max = 30
cross_corr = pd.DataFrame(columns=["cross correlation"])
for tau in range(-tau_max, tau_max, 1):
    max_gradients = np.where(
        volatility_df.loc[L - 1 + 9 :, "max gradients"].values > 0.0001,
        volatility_df.loc[L - 1 + 9 :, "max gradients"].values,
        np.nan,
    )
    VOL_heights = np.where(
        volatility_df.loc[L - 1 + 9 :, "max gradients"].values > 0.0001,
        volatility_df.loc[L - 1 + 9 :, "Raw"].shift(tau).values,
        np.nan,
    )
    cross_corr.loc[tau, "cross correlation"] = np.ma.corrcoef(
        np.ma.masked_invalid(max_gradients[tau_max:-tau_max]),
        np.ma.masked_invalid(VOL_heights[tau_max:-tau_max]),
    )[0, 1]
# Write the cross correlation to file
cross_corr.to_csv(path + f"results/{series_name}_cross_corr.csv")
# %%
# ------------------------------------------
# ------------Signal performance------------
# ------------------------------------------
# Add peaks and signals to the volatility df
volatility_df.loc[SWH_all.peaks, "peaks"] = 1
volatility_df.loc[SWH_all.peaks_low, "peaks low"] = 1
volatility_df.loc[signals_filtered.index, "real time signals"] = 1
volatility_df.loc[signals_filtered_low.index, "rt signals low"] = 1
volatility_df.loc[signal_count.index, "signal count"] = signal_count.values
volatility_df.loc[signal_count_low.index, "signal count (low)"] = (
    signal_count_low.values
)
# Rogue wave warnings are given by the maximum eigenvalue gradient multiplied by the low signal count
volatility_df.loc[:, "rogue wave warnings"] = (
    volatility_df.loc[:, "max gradients"] * volatility_df.loc[:, "signal count (low)"]
)

# %%
# Create a real-time warning dataframe
rt_warnings = volatility_df.loc[
    :,
    [
        "real time signals",
        "rt signals low",
        "peaks",
        "peaks low",
        "signal count",
        "signal count (low)",
    ],
].dropna(how="all")
# %%
# Add gradients and date (index) corresponding to day max gradient appears
rt_warnings.loc[:, "max gradients"] = volatility_df.loc[
    rt_warnings.index, "max gradients"
]
rt_warnings.loc[:, "max signal date index"] = volatility_df.loc[
    rt_warnings.index, "max gradients date index"
]
rt_warnings.loc[:, "warning date"] = volatility_df.loc[rt_warnings.index, "Date"]
rt_warnings.loc[
    ~rt_warnings["max signal date index"].isna(), "max signal event date"
] = dates[rt_warnings.loc[:, "max signal date index"].dropna().values.astype(int)]
rt_warnings.loc[:, "days before next peak"] = volatility_df.loc[
    rt_warnings.index, "days before next peak"
]
rt_warnings.loc[:, "days since last peak"] = volatility_df.loc[
    rt_warnings.index, "days since last peak"
]
rt_warnings.loc[:, "days before next low peak"] = volatility_df.loc[
    rt_warnings.index, "days before next low peak"
]
rt_warnings.loc[:, "days since last low peak"] = volatility_df.loc[
    rt_warnings.index, "days since last low peak"
]
rt_warnings.loc[:, "last day gradient"] = volatility_df.loc[
    rt_warnings.index, "last day gradient"
]
rt_warnings.loc[:, "rogue wave warnings"] = (
    volatility_df.loc[rt_warnings.index, "max gradients"]
    * volatility_df.loc[rt_warnings.index, "signal count (low)"]
)
# %%
# Sort columns
rt_warnings = rt_warnings.loc[
    :,
    [
        "warning date",
        "rogue wave warnings",
        "max signal event date",
        "max signal date index",
        "real time signals",
        "rt signals low",
        "signal count",
        "signal count (low)",
        "peaks",
        "peaks low",
        "max gradients",
        "days before next peak",
        "days since last peak",
        "days before next low peak",
        "days since last low peak",
        "last day gradient",
    ],
]
# %%
# find first signals for real time results
first_signal_indices = [
    x + 1
    for x in get_indices_of_ve_sign_change(
        np.nan_to_num(volatility_df["real time signals"])
    )
]
rt_warnings.loc[first_signal_indices, "first signals"] = 1
# %%
# Write to csv
rt_warnings.to_csv(path + f"results/{series_name}_rt_warnings.csv", index=True)
# %%
# Add marker for when the rogue wave warnings cross the out-of-sample threshold
volatility_df.loc[
    volatility_df["rogue wave warnings"] > threshold, "rogue wave warnings filt"
] = 1
# %%
# find first rogue waves signals for real time results
first_signal_indices = [
    x + 1
    for x in get_indices_of_ve_sign_change(
        np.nan_to_num(volatility_df["rogue wave warnings filt"])
    )
]
rt_warnings.loc[first_signal_indices, "first rogue signals"] = 1

# %%
# Filter the warnings dataframe so it just contains the first signals in a series
# and the rogue peaks
first_rt_warnings = rt_warnings.loc[
    (rt_warnings["first rogue signals"] > 0) | (rt_warnings["peaks low"] > 0)
].reset_index(drop=False)
# Extract the indices of the peaks in this new frame
peak_index = first_rt_warnings.loc[first_rt_warnings["peaks"] == 1].index
peak_index_vol = volatility_df.loc[volatility_df["peaks"] == 1].index
# %%
# Loop through the peaks and find where they are missed
# If before a peak there is another peak,
# or a signal more than three window lengths away ,
# or it is less than a window away from the last peak,
# the peak is marked "no flag" and considered missed
for p, peak in enumerate(peak_index):
    if peak != 0:
        if (
            (first_rt_warnings.loc[peak - 1, "days before next peak"] > 3 * L)
            | (first_rt_warnings.loc[peak - 1, "days since last peak"] < L)
            | (first_rt_warnings.loc[peak - 1, "peaks"] == 1)
        ):
            first_rt_warnings.loc[peak_index[p], "no flag"] = 1
        else:
            first_rt_warnings.loc[peak_index[p], "no flag"] = np.nan
    # in case the first entry in the frame is for a peak:
    else:
        first_rt_warnings.loc[peak_index[p], "no flag"] = 1.0

first_rt_warnings.loc[
    (
        first_rt_warnings["first rogue signals"]
        == 1
        & (first_rt_warnings["days before next peak"] > 3 * L)
        & (first_rt_warnings["days since last peak"] > 10)
        & (first_rt_warnings["days before next low peak"] > 3 * L)
        & (first_rt_warnings["days since last low peak"] > 10)
    ),
    "false flag",
] = 1
first_rt_warnings.loc[
    (
        first_rt_warnings["first rogue signals"]
        == 1
        & (
            (first_rt_warnings["days before next peak"] > 3 * L)
            | first_rt_warnings["days before next peak"].isna()
        )
        & (first_rt_warnings["days since last peak"] > 10)
        & (first_rt_warnings["days before next low peak"] < 3 * L)
    ),
    "low flag",
] = 1
first_rt_warnings.loc[
    (first_rt_warnings["first rogue signals"] == 1)
    & (first_rt_warnings["days since last peak"] < 10),
    "late flag",
] = 1
first_rt_warnings.loc[
    (first_rt_warnings["first rogue signals"] == 1)
    & (first_rt_warnings["days since last low peak"] < 10),
    "low late flag",
] = 1
first_rt_warnings.loc[first_rt_warnings["late flag"] == 1, "low late flag"] = np.nan
first_rt_warnings.loc[
    (
        first_rt_warnings["first rogue signals"]
        == 1
        & (first_rt_warnings["days before next peak"].isna())
        & (first_rt_warnings["days before next low peak"].isna())
    ),
    "false flag",
] = 1

# Peak detection probability
false_flag_perc = (
    first_rt_warnings["false flag"].sum()
    / first_rt_warnings["first rogue signals"].sum()
)
detection_perc = (
    1 - first_rt_warnings["no flag"].sum() / first_rt_warnings["peaks"].sum()
)
minimum_notice = (
    first_rt_warnings[(first_rt_warnings["first rogue signals"] == 1)]
    .loc[:, "days before next peak"]
    .min()
)
mean_notice = (
    first_rt_warnings[
        (first_rt_warnings["first rogue signals"] == 1)
        & (first_rt_warnings["days before next peak"] < L)
    ]
    .loc[:, "days before next peak"]
    .mean()
)
precision = (
    1
    - first_rt_warnings[["false flag", "late flag", "low flag", "low late flag"]]
    .sum()
    .sum()
    / first_rt_warnings["first rogue signals"].sum()
)
exc_late_precision = 1 - first_rt_warnings[
    ["false flag", "low flag", "low late flag"]
].sum().sum() / (
    first_rt_warnings["first rogue signals"].sum()
    - first_rt_warnings["late flag"].sum()
)

print(f"Percentage of false flags: {100 * false_flag_perc} %")
print(f"Percentage of peaks which are detected: {100 * detection_perc:.2f} %")
print(f"Minimum notice: {minimum_notice:.2f} days")
print(f"Mean notice: {mean_notice:.2f} days")
print(f"Precision: {100 * precision:.2f} %")
print(f"Precision (excluding late signals): {100 * exc_late_precision:.2f} %")

# %%
# Consider low peaks
first_rt_warnings_low = rt_warnings.loc[
    (rt_warnings["first rogue signals"] > 0) | (rt_warnings["peaks low"] > 0)
].reset_index(drop=False)

peak_index = first_rt_warnings_low.loc[first_rt_warnings_low["peaks low"] == 1].index
for p, peak in enumerate(peak_index):
    if peak != 0:
        if (
            (first_rt_warnings.loc[peak - 1, "days before next low peak"] > 3 * L)
            | (first_rt_warnings.loc[peak - 1, "days since last low peak"] < L)
            | (first_rt_warnings.loc[peak - 1, "peaks"] == 1)
        ):
            first_rt_warnings_low.loc[peak_index[p], "no flag"] = 1
        else:
            first_rt_warnings_low.loc[peak_index[p], "no flag"] = np.nan
    else:
        first_rt_warnings_low.loc[peak_index[p], "no flag"] = 1.0

first_rt_warnings_low.loc[
    (
        first_rt_warnings_low["first rogue signals"]
        == 1
        & (first_rt_warnings_low["days before next low peak"] > 3 * L)
        & (first_rt_warnings_low["days since last low peak"] > 10)
    ),
    "false flag",
] = 1
first_rt_warnings_low.loc[
    (first_rt_warnings_low["first rogue signals"] == 1)
    & (first_rt_warnings_low["days since last low peak"] < 10),
    "late flag",
] = 1
first_rt_warnings_low.loc[
    (
        first_rt_warnings_low["first rogue signals"]
        == 1
        & (first_rt_warnings_low["days before next peak"].isna())
        & (first_rt_warnings_low["days before next low peak"].isna())
    ),
    "false flag",
] = 1

# Peak detection probability
false_flag_perc = (
    first_rt_warnings_low["false flag"].sum()
    / first_rt_warnings_low["first rogue signals"].sum()
)
detection_perc = (
    1
    - first_rt_warnings_low["no flag"].sum() / first_rt_warnings_low["peaks low"].sum()
)
minimum_notice = (
    first_rt_warnings_low[(first_rt_warnings_low["first rogue signals"] == 1)]
    .loc[:, "days before next peak"]
    .min()
)
mean_notice = (
    first_rt_warnings_low[
        (first_rt_warnings_low["first rogue signals"] == 1)
        & (first_rt_warnings_low["days before next peak"] < L)
    ]
    .loc[:, "days before next peak"]
    .mean()
)
precision = (
    1
    - first_rt_warnings_low[["false flag", "late flag"]].sum().sum()
    / first_rt_warnings_low["first rogue signals"].sum()
)
exc_late_precision = 1 - first_rt_warnings_low[["false flag"]].sum().sum() / (
    first_rt_warnings_low["first rogue signals"].sum()
    - first_rt_warnings_low["late flag"].sum()
)

print(f"Percentage of false flags: {100 * false_flag_perc} %")
print(f"Percentage of peaks which are detected: {100 * detection_perc:.2f} %")
print(f"Minimum notice: {minimum_notice:.2f} days")
print(f"Mean notice: {mean_notice:.2f} days")
print(f"Precision: {100 * precision:.2f} %")
print(f"Precision (excluding late signals): {100 * exc_late_precision:.2f} %")
# %%
# create warning table for manuscript
warning_table = first_rt_warnings[
    [
        "warning date",
        "first rogue signals",
        "days before next peak",
        "days before next low peak",
        "peaks",
        "peaks low",
        "false flag",
        "late flag",
        "low flag",
        "low late flag",
        "no flag",
    ]
]
warning_table["no flag (low)"] = first_rt_warnings_low["no flag"]
# %%
# These are the large tabels in the supplementary info
warning_table.fillna("--").to_csv(path + f"results/{series_name}_warning_table.csv")
# %%
# Write the final volatility df to file
volatility_df.to_csv(path + f"results/{series_name}_volatility_df.csv")
