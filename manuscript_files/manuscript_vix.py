"""
=================================================================
VIX index: full dataset analysis and extreme event identification
=================================================================

"""

# %%
# Import libraries
import pathlib
from dataclasses import dataclass

import matplotlib
import numpy as np
import pandas as pd
import scipy as sp
import seaborn as sns
from matplotlib import pyplot as plt
from numpy.linalg import eig
from sklearn.metrics import r2_score


# %%
# -------------------------------------
# ---------FFT to clean data-----------
# -------------------------------------
# %%
def FFT(X, N, percentile):
    """
    Fast Fourier Transform function to smooth VIX data,
    followed by taking the absolute value of the analytic signal to extract the extract wave envelope.

    Parameters
    -----------
    X: unprocessed time series

    N: length of time series

    percentile: percentile of peaks below which low amplitude components of the VIX are removed in frequency space

    Returns:
    ---------

    amplitude_envelope: the envelope of the time series (VIX)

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

    VIX1 = (
        np.real(np.fft.ifft(fft1)) * 2 * N
    )  # calculates IFFT, after removing low peaks

    # The amplitude envelope is given by the absolute value of the analytic signal
    VIX2 = abs(sp.signal.hilbert(VIX1))

    # Get the amplitude of the second half
    amplitude_envelope = np.abs(VIX2[N:])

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
    # Find the significant wave height of the VIX based on all values passed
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
    # Find how many days it has been since the last peak in the VIX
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
    # Find how many days it is until the next peak in the VIX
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
    # for loop to calcuate the skewness for entire VIX
    for i in range(L, N):
        skew[i] = sp.stats.skew(X[i - L : i], axis=0, bias=True)

    return skew


def kurt(X, L):
    # for loop to calcuate the kurtosis for entire VIX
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
        # runs through each point of VIX from start to end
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
# -------------------------------------
# --------Loading data-----------------
# -------------------------------------
# %%
# This will read and write files to and from the parent folder
path = str(pathlib.Path(__file__).parent) + "/"

# %%
# VIX data
VIX_df = pd.read_csv(path + "VIX_History_16_2_26.csv", index_col=0, header=0).dropna()

# %%
#  Dates as datetime index
VIX_df.columns = VIX_df.columns.str.strip()
VIX_df.index = pd.to_datetime(VIX_df.index)
dates = VIX_df.index
date_index = pd.DataFrame(dates)
date_index = date_index.reset_index().set_index("DATE")
VIX_df.index = dates
VIX = VIX_df.loc[:, "HIGH"].values
VIX_raw = VIX_df.loc[:, "HIGH"].values
# %%
N = len(VIX)
# %%
# --------------------------------------------
# --------FFT: extracting envelope wave------
# --------------------------------------------
percentile = 92.5
VIX = FFT(VIX_raw, N, percentile)
VIX_df["FFT"] = VIX

# %%
# --------------------------------------------
# ----------plots: distributions--------------
# --------------------------------------------
# Get parameters from significant wave height function
# This will give you peak locations and prominences
SWH_all = SWH_func(VIX, VIX_df.loc[:, "HIGH"], 2.5, 2)

# %%
# Plotting the VIX and envelope wave along with the distributions of the peaks
matplotlib.rc("font", size=36)
plt.rcParams["savefig.dpi"] = 600
# Plotting extreme wave statistics
fig, ax = plt.subplots(
    3,
    1,
    layout="constrained",
    figsize=(25, 25),
    gridspec_kw={"height_ratios": [1.5, 1, 1]},
)
ax[0].plot(dates, VIX, label="envelope wave", color="black")
ax[0].plot(dates, VIX_raw, linestyle=":", label="VIX", color="grey")
# ax[0].hlines(y=35, xmin=dates[0], xmax=dates[-1], color='gray', label='VIX=35')
ax[0].scatter(
    dates[SWH_all.peaks],
    VIX[SWH_all.peaks],
    color="red",
    label="peaks > 2.5 swh: envelope",
    s=80,
)
# ax[0].scatter(dates[SWH_all.peaks_low], VIX[SWH_all.peaks_low], color='red', marker='x', label='peaks > 2 swh: envelope',s=80)
ax[0].scatter(
    dates[SWH_all.peaks_raw],
    VIX_raw[SWH_all.peaks_raw],
    color="gray",
    marker="x",
    label="peaks > 2.5 swh: VIX",
    s=80,
)
ax[0].annotate(
    "a)",
    xy=(0.95, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
# Plots the height of the VIX at the locations of all peaks (not just peaks over the SWH)
counts_raw, bins_raw, patches_raw = ax[1].hist(
    VIX_raw[SWH_all.all_peaks_raw], bins=18, log=True, color="black", alpha=0.7
)
xcenters_raw = (bins_raw[:-1] + bins_raw[1:]) / 2
# ax[1].set_xticks(xcenters_raw)
ax[1].tick_params("x", rotation=45)
# ax[1].axvline(x=35, color='orange', label='VIX = 35')
ax[1].set_ylim(top=1000)
ax[1].annotate(
    "b)",
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
# Plots the prominences of the envelope wave (not just peaks over the SWH)
counts, bins, patches = ax[2].hist(
    SWH_all.properties["prominences"], bins=18, log=True, color="black", alpha=0.7
)
xcenters = (bins[:-1] + bins[1:]) / 2
# ax[2].set_xticks(xcenters)
ax[2].tick_params("x", rotation=45)
ax[2].axvline(x=SWH_all.swh, color="orange", label="significant wave height")
ax[2].axvline(x=2.5 * SWH_all.swh, color="red", label="rogue wave min. height")
ax[2].axvline(x=SWH_all.mean_prominence, color="green", label="mean prominence")
ax[2].set_ylim(top=1000)
ax[2].annotate(
    "c)",
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
ax[0].legend(framealpha=0.3, loc="upper left")
ax[1].legend()
ax[2].legend()
ax[0].set_ylabel("index values")
ax[1].set_ylabel("frequency (log)")
ax[2].set_ylabel("frequency (log)")
ax[1].set_xlabel("VIX at peak locations (bins)")
ax[2].set_xlabel("envelope wave prominences (bins)")

plt.savefig(path + "results/VIX peaks and distributions.pdf")

# %%
# Plotting the distribution of differences in envelope wave values P days apart
matplotlib.rc("font", size=18)
plt.rcParams["savefig.dpi"] = 600
fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=False, layout="constrained")
for P in [1, 2, 5, 10, 20]:
    point_difference_VIX = [VIX[i + P] - VIX[i] for i in range(len(VIX) - P - 1)]
    point_difference_VIX_raw = [
        VIX_raw[i + P] - VIX_raw[i] for i in range(len(VIX) - P - 1)
    ]

    point_difference_VIX_norm = (
        point_difference_VIX - np.mean(point_difference_VIX)
    ) / np.std(point_difference_VIX)
    point_difference_VIX_raw_norm = (
        point_difference_VIX_raw - np.mean(point_difference_VIX_raw)
    ) / np.std(point_difference_VIX_raw)

    # log scale on y axis, use kernal density estimation to estimate the probability distribution
    sns.histplot(
        point_difference_VIX,
        line_kws={"label": f"VIX envelope: {P} day(s)"},
        log_scale=(False, True),
        binwidth=0.1,
        kde=True,
        stat="probability",
        ax=ax[0],
    )
    sns.histplot(
        point_difference_VIX_norm,
        line_kws={"label": f"VIX envelope: {P} day(s)"},
        log_scale=(False, True),
        binwidth=0.1,
        kde=True,
        stat="probability",
        ax=ax[1],
    )
    ax[0].containers[0].remove()
    ax[1].containers[0].remove()


ax[0].legend(loc="upper left")
ax[1].legend(loc="upper left")
# y axis is probability for a bin of width 0.1
ax[0].set_ylabel("probability")
ax[1].set_ylabel("probability")
ax[0].annotate(
    "a)",
    xy=(0.96, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
ax[1].annotate(
    "b)",
    xy=(0.96, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
ax[0].set_xlabel("$\\Delta$env = env(t + $\\Delta$t) - env(t)")
ax[1].set_xlabel("$\\Delta$env normalised to std")

plt.savefig(path + "results/turbulent flow norm.pdf")
# %%
# Looking at relaxation time
# Use date index for the VIX dataframe
VIX_df.reset_index(drop=False, inplace=True)
VIX_df["date index"] = VIX_df.index
# Find VIX wave heights above the swh following a rogue peak
VIX_df.loc[SWH_all.all_peaks_raw, "raw heights"] = SWH_all.properties_raw["prominences"]
VIX_df.loc[SWH_all.all_peaks, "heights"] = SWH_all.properties["prominences"]
VIX_df = wave_count(VIX_df, SWH_all.peaks, SWH_all.swh, SWH_all.swh_raw)
# %%
# Examining power law fits for three examples of extreme events in the VIX
# 2008 (peak 5), 2011 (peak 7), and 2020 (peak 11)
# if you change the parameters for the FTT function, the location of peaks may change
index_08 = SWH_all.peaks[5]
index_11 = SWH_all.peaks[7]
index_20 = SWH_all.peaks[11]
# number of days following peak to include
lin_08 = 320
lin_11 = 150
lin_20 = 300
# %%
# straight line fit using log-log of VIX data
fit_08 = np.polyfit(
    np.log(VIX_df.loc[index_08 : index_08 + lin_08, "date index"]),
    np.log(VIX_df.loc[index_08 : index_08 + lin_08, "FFT"].values),
    1,
)
predict = np.poly1d(fit_08)
r2score = r2_score(
    np.log(VIX_df.loc[index_08 : index_08 + lin_08, "FFT"].values),
    predict(np.log(VIX_df.loc[index_08 : index_08 + lin_08, "date index"])),
)
# %%
# curve fits using Omori's law in cumulative form (func2)
popt_08, pcov_08 = sp.optimize.curve_fit(
    func2,
    np.linspace(0, lin_08, lin_08 + 1),
    VIX_df.loc[index_08 : index_08 + lin_08, "raw wave count"].values,
    maxfev=10000,
)
r2score_08 = r2_score(
    VIX_df.loc[index_08 : index_08 + lin_08, "raw wave count"],
    func2(np.linspace(0, lin_08, lin_08 + 1), *popt_08),
)
popt_20, pcov_20 = sp.optimize.curve_fit(
    func2,
    np.linspace(0, lin_11, lin_11 + 1),
    VIX_df.loc[index_20 : index_20 + lin_11, "raw wave count"].values,
    maxfev=10000,
)
r2score_20 = r2_score(
    VIX_df.loc[index_20 : index_20 + lin_11, "raw wave count"],
    func2(np.linspace(0, lin_11, lin_11 + 1), *popt_20),
)
popt_10, pcov_10 = sp.optimize.curve_fit(
    func2,
    np.linspace(0, lin_20, lin_20 + 1),
    VIX_df.loc[index_11 : index_11 + lin_20, "raw wave count"].values,
    maxfev=10000,
)
r2score_10 = r2_score(
    VIX_df.loc[index_11 : index_11 + lin_20, "raw wave count"],
    func2(np.linspace(0, lin_20, lin_20 + 1), *popt_10),
)
# %%
# Plotting the results
matplotlib.rc("font", size=16)
plt.rcParams["savefig.dpi"] = 600
# Plotting Omori's law and the fit of the 08 crash
fig, ax = plt.subplots(2, 2, layout="tight", figsize=(14, 10))
# ax[0,0].plot(np.linspace(0,lin_08,lin_08+1),VIX_df.loc[index_08:index_08+lin_08,"wave count"], label='VIX')
ax[0, 0].plot(
    np.linspace(0, lin_08, lin_08 + 1),
    VIX_df.loc[index_08 : index_08 + lin_08, "raw wave count"],
    linestyle="--",
    color="tab:blue",
)
ax[0, 0].plot(
    np.linspace(0, lin_08, lin_08 + 1),
    func2(np.linspace(0, lin_08, lin_08 + 1), *popt_08),
    "r-",
    label="R^2=%5.3f" % (r2score_08),
)
a00 = ax[0, 0].twinx()
a00.plot(
    np.linspace(0, lin_08, lin_08 + 1),
    VIX_df.loc[index_08 : index_08 + lin_08, "HIGH"],
    color="black",
)
# ax[1,0].plot(np.linspace(0,lin_11,lin_11+1),VIX_df.loc[SWH_all.peaks[11]:SWH_all.peaks[11]+lin_11,"wave count"], label='VIX')
ax[1, 0].plot(
    np.linspace(0, lin_11, lin_11 + 1),
    VIX_df.loc[index_20 : index_20 + lin_11, "raw wave count"],
    linestyle="--",
    color="tab:blue",
)
ax[1, 0].plot(
    np.linspace(0, lin_11, lin_11 + 1),
    func2(np.linspace(0, lin_11, lin_11 + 1), *popt_20),
    "r-",
    label="R^2=%5.3f" % (r2score_20),
)
a10 = ax[1, 0].twinx()
a10.plot(
    np.linspace(0, lin_11, lin_11 + 1),
    VIX_df.loc[index_20 : index_20 + lin_11, "HIGH"],
    color="black",
)
# ax[1,1].plot(np.linspace(0,lin_20,lin_20+1),VIX_df.loc[index_11:index_11+lin_20,"wave count"], label='VIX')
ax[1, 1].plot(
    np.linspace(0, lin_20, lin_20 + 1),
    VIX_df.loc[index_11 : index_11 + lin_20, "raw wave count"],
    linestyle="--",
    color="tab:blue",
)
ax[1, 1].plot(
    np.linspace(0, lin_20, lin_20 + 1),
    func2(np.linspace(0, lin_20, lin_20 + 1), *popt_10),
    "r-",
    label="R^2=%5.3f" % (r2score_10),
)
a11 = ax[1, 1].twinx()
a11.plot(
    np.linspace(0, lin_20, lin_20 + 1),
    VIX_df.loc[index_11 : index_11 + lin_20, "HIGH"],
    color="black",
)
ax[0, 1].scatter(
    np.log(VIX_df.loc[index_08 : index_08 + lin_20, "date index"]),
    np.log(VIX_df.loc[index_08 : index_08 + lin_20, "FFT"].values),
    marker=".",
    color="orange",
    label="envelope wave",
)
ax[0, 1].plot(
    np.unique(np.log(VIX_df.loc[index_08 : index_08 + lin_20, "date index"])),
    np.poly1d(fit_08)(
        np.unique(np.log(VIX_df.loc[index_08 : index_08 + lin_20, "date index"]))
    ),
    linestyle="--",
    label="line of best fit",
)

# ax[0,1].tick_params("x", rotation=45)
ax[0, 1].set_ylabel("ln(envelope wave)")
ax[0, 1].set_xlabel("ln(date index)")
ax[0, 1].annotate("m: -18.2, c: 158.4", (8.5, 4.2))
ax[0, 1].annotate(f"R^2: {r2score:.2f}", (8.5, 4))
ax[0, 1].set_title("b)", fontfamily="serif", loc="left", fontsize="medium")
ax[0, 1].legend()
ax[0, 0].set_ylabel("N(t)", color="tab:blue")
ax[0, 0].tick_params(axis="y", labelcolor="tab:blue")
a00.set_ylabel("VIX", color="black")
ax[0, 0].set_xlabel("Days since peak (13/10/2008)")
ax[0, 0].legend()
ax[0, 0].set_title("a)", fontfamily="serif", loc="left", fontsize="medium")
ax[1, 0].set_ylabel("N(t)", color="tab:blue")
ax[1, 0].tick_params(axis="y", labelcolor="tab:blue")
ax[1, 0].set_xlabel("Days since peak (16/03/2020)")
ax[1, 0].legend(loc="upper left")
ax[1, 0].set_title("c)", fontfamily="serif", loc="left", fontsize="medium")
a10.set_ylabel("VIX", color="black")
ax[1, 1].set_ylabel("N(t)", color="tab:blue")
ax[1, 1].tick_params(axis="y", labelcolor="tab:blue")
ax[1, 1].set_xlabel("Days since peak (9/08/2011)")
ax[1, 1].legend()
ax[1, 1].set_title("d)", fontfamily="serif", loc="left", fontsize="medium")

a11.set_ylabel("VIX", color="black")
plt.savefig(path + "results/Omori.pdf", bbox_inches="tight")

# %%
# ------------------------------------------
# -----Eigenvalue algorithm-----------------
# ------------------------------------------
# %%
# L should be less that the minimum distance between prominent peaks to resolve them
# But large enough to capture changing behaviour of the system
L = 173
# %%
# Run full algorithm
eigendict = {}
eigenvals = {}
VIX_data, eigendict, eigenvals = eigenvalue_data(VIX, dates, L, N)
# %%
# Set the index to the date index
VIX_data.reset_index(inplace=True, drop=False)
VIX_data.index = VIX_data["date index"]
# %%
# Add VIX data
VIX_data["FFT"] = VIX[L - 1 :]
# %%
# Calculate eigenvalue gradient
VIX_data["eigenvalue gradient"] = np.gradient(abs(VIX_data["eigenvalue"]))
VIX_data["gradient of vix sq"] = np.gradient(VIX_data["FFT"] ** 2)

# %%
# cutoffs chosen through trial and error,
# and by using plots of eigenvalue gradient vs days before next peak
cutoff = 100
cutoff_low = 74
# Add days from and to peaks to VIX_data
VIX_df = peak_days(VIX_df, SWH_all.peaks)
VIX_data.loc[:, ["days since last peak", "days before next peak"]] = VIX_df.loc[
    L - 1 :, ["days since last peak", "days before next peak"]
]
# %%
# ------------------------------------------
# -------Plot -- key results ---------------
# ------------------------------------------
# %%
matplotlib.rc("font", size=16)
plt.rcParams["savefig.dpi"] = 600
# Scatter plots of the eigenvalue gradient vs the number of days before the next peak
fig, ax = plt.subplots(4, 1, layout="constrained", figsize=(12, 14))
ax[0].scatter(
    VIX_data["days before next peak"],
    VIX_data["eigenvalue gradient"],
    marker=".",
    color="black",
    alpha=0.7,
    label="Minimum eigenvalue gradient",
)
ax[0].hlines(
    y=cutoff_low,
    xmin=0,
    xmax=VIX_data["days before next peak"].max(),
    color="red",
    label=f"cutoff = {round(cutoff_low, ndigits=1)}",
    linestyle="--",
)
ax[0].annotate(
    "a)",
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
ax[0].legend()
ax[0].set_xlabel("Days before next peak")
ax[1].scatter(
    VIX_data.loc[:, "days before next peak"],
    VIX_data.loc[:, "gradient of vix sq"],
    color="black",
    marker=".",
    alpha=0.7,
    label="Gradient of the envelope wave squared",
)
ax[1].hlines(
    y=cutoff_low,
    xmin=0,
    xmax=VIX_data["days before next peak"].max(),
    color="red",
    label=f"cutoff = {round(cutoff_low, ndigits=1)}",
    linestyle="--",
)

ax[1].set_xlabel("Days before next peak")
ax[1].legend()
ax[1].annotate(
    "b)",
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
ax[2].plot(
    dates, VIX / np.max(VIX), label="envelope wave", color="grey", linestyle="--"
)
ax[2].plot(
    dates[L - 1 :],
    abs(VIX_data["eigenvalue"].values) / np.max(abs(VIX_data["eigenvalue"].values)),
    label="minimum eigenvalue (inverted)",
    color="red",
)
ax[2].plot(dates, VIX**2 / np.max(VIX**2), label="potential (inverted)", color="black")
ax[2].legend()
ax[2].annotate(
    "c)",
    xy=(0.96, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)

ax[3].plot(
    dates[L - 1 :],
    VIX_data["eigenvalue gradient"].values
    / VIX_data["eigenvalue gradient"].values.max(),
    color="black",
    label="eigenvalue gradient",
)
ax[3].plot(dates, VIX_raw / VIX_raw.max(), linestyle=":", color="grey", label="VIX")
ax[3].hlines(
    y=cutoff_low / VIX_data["eigenvalue gradient"].values.max(),
    xmin=dates[0],
    xmax=dates[-1],
    color="red",
    label=f"cutoff = {round(cutoff_low, ndigits=1)}",
    linestyle="--",
)
ax[3].legend()
ax[3].annotate(
    "d)",
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
plt.savefig(path + f"results/gradients vs days before next peak, L {L}.pdf")

# %%
# ------------------------------------------
# -------Plot----------histograms ----------
# ------------------------------------------
# %%
hist_list_distance = [
    VIX_data.loc[VIX_data["days before next peak"] < 5, "distance"],
    VIX_data.loc[
        (VIX_data["days before next peak"] >= 5)
        & (VIX_data["days before next peak"] < 10),
        "distance",
    ],
    VIX_data.loc[
        (VIX_data["days before next peak"] >= 10)
        & (VIX_data["days before next peak"] < 20),
        "distance",
    ],
    VIX_data.loc[
        (VIX_data["days before next peak"] >= 20)
        & (VIX_data["days before next peak"] < 30),
        "distance",
    ],
    VIX_data.loc[
        (VIX_data["days before next peak"] >= 30)
        & (VIX_data["days before next peak"] < 100),
        "distance",
    ],
]
hist_list_width = [
    VIX_data.loc[VIX_data["days before next peak"] < 5, "width"],
    VIX_data.loc[
        (VIX_data["days before next peak"] >= 5)
        & (VIX_data["days before next peak"] < 10),
        "width",
    ],
    VIX_data.loc[
        (VIX_data["days before next peak"] >= 10)
        & (VIX_data["days before next peak"] < 20),
        "width",
    ],
    VIX_data.loc[
        (VIX_data["days before next peak"] >= 20)
        & (VIX_data["days before next peak"] < 30),
        "width",
    ],
    VIX_data.loc[
        (VIX_data["days before next peak"] >= 30)
        & (VIX_data["days before next peak"] < 100),
        "width",
    ],
]
string_list = [
    "days before next peak<5",
    "5<=days before next peak<10",
    "10<=days before next peak<20",
    "20<=days before next peak<30",
    "30<=days before next peak<100",
]
hist_list_width2 = [
    VIX_data.loc[
        (VIX_data["days before next peak"] <= 5)
        & (VIX_data["days before next peak"] > 0),
        "width",
    ],
    VIX_data.loc[
        (VIX_data["days before next peak"] > 5)
        & (VIX_data["days before next peak"] <= 30),
        "width",
    ],
    VIX_data.loc[VIX_data["days before next peak"] > 30, "width"],
]
hist_list_dist2 = [
    VIX_data.loc[
        (VIX_data["days before next peak"] <= 5)
        & (VIX_data["days before next peak"] > 0),
        "distance",
    ],
    VIX_data.loc[
        (VIX_data["days before next peak"] > 5)
        & (VIX_data["days before next peak"] <= 30),
        "distance",
    ],
    VIX_data.loc[VIX_data["days before next peak"] > 30, "distance"],
]
hist_list_skew2 = [
    VIX_data.loc[
        (VIX_data["days before next peak"] <= 5)
        & (VIX_data["days before next peak"] > 0),
        "skewness",
    ],
    VIX_data.loc[
        (VIX_data["days before next peak"] > 5)
        & (VIX_data["days before next peak"] <= 30),
        "skewness",
    ],
    VIX_data.loc[VIX_data["days before next peak"] > 30, "skewness"],
]
hist_list_kurt2 = [
    VIX_data.loc[
        (VIX_data["days before next peak"] <= 5)
        & (VIX_data["days before next peak"] > 0),
        "kurtosis",
    ],
    VIX_data.loc[
        (VIX_data["days before next peak"] > 5)
        & (VIX_data["days before next peak"] <= 30),
        "kurtosis",
    ],
    VIX_data.loc[VIX_data["days before next peak"] > 30, "kurtosis"],
]
string_list2 = [
    "days before next peak<5",
    "5<=days before next peak<30",
    "days before next peak>30",
]
hist_list_grad = [
    VIX_data.loc[
        (VIX_data["days before next peak"] <= 5)
        & (VIX_data["days before next peak"] > 0),
        "eigenvalue gradient",
    ],
    VIX_data.loc[
        (VIX_data["days before next peak"] > 5)
        & (VIX_data["days before next peak"] <= 30),
        "eigenvalue gradient",
    ],
    VIX_data.loc[(VIX_data["days before next peak"] > 30), "eigenvalue gradient"],
]
string_list_grad = [
    "0<days before next peak<=5",
    "5<days before next peak<=30",
    "days before next peak>30",
]
# %%
matplotlib.rc("font", size=16)
fig, ax = plt.subplots(2, 2, layout="constrained", figsize=(12, 8), dpi=600)
ax[0, 0].hist(
    hist_list_width2,
    density=True,
    histtype="stepfilled",
    alpha=0.3,
    label=string_list_grad,
    bins=30,
)
ax[0, 0].set_xlabel("Minimum eigenvector width (bins)")
ax[0, 0].set_ylabel("Density")
ax[0, 0].annotate(
    "a)",
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
ax[0, 0].legend()
ax[1, 0].hist(
    hist_list_dist2,
    density=True,
    histtype="stepfilled",
    alpha=0.3,
    label=string_list_grad,
    bins=30,
)
ax[1, 0].set_xlabel("Minimum eigenvector distance (bins)")
ax[1, 0].set_ylabel("Density")
ax[1, 0].annotate(
    "c)",
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
# ax[1,0].legend()
ax[0, 1].hist(
    hist_list_skew2,
    density=True,
    histtype="stepfilled",
    alpha=0.3,
    label=string_list_grad,
    bins=30,
)
ax[0, 1].set_xlabel("Skewness (bins)")
ax[0, 1].set_ylabel("Density")
ax[0, 1].annotate(
    "b)",
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
# ax[0,1].legend()
ax[1, 1].hist(
    hist_list_kurt2,
    density=True,
    histtype="stepfilled",
    alpha=0.3,
    label=string_list_grad,
    bins=30,
)
ax[1, 1].set_xlabel("Kurtosis (bins)")
ax[1, 1].set_ylabel("Density")
ax[1, 1].annotate(
    "d)",
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
plt.savefig(path + f"results/all histogram distributions, L {L}.pdf")
