"""Tests rogue against the original implementation written for manuscript."""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

import rogue

SAMPLE_DATA_DIR = Path(__file__).parent.parent / "sample_data"
REFERENCE_DIR = Path(__file__).parent / "references"


@pytest.fixture(scope="module")
def vix_high_envelope_p95_reference():
    """Reference envelope wave against which to test."""
    reference_file = REFERENCE_DIR / "VIX_History_16_2_26_ENVELOPE_p95.csv"
    return pd.read_csv(reference_file)


@pytest.fixture(scope="module")
def vix_high_anderson_L80_p95_reference() -> tuple[npt.NDArray, npt.NDArray]:
    """Reference eigenvals/vecs for the last day in blah blah"""
    eigvals = np.load(REFERENCE_DIR / "anderson_vals_L80_p95.npy")
    eigvecs = np.load(REFERENCE_DIR / "anderson_vecs_L80_p95.npy")
    return eigvals, eigvecs


@pytest.fixture(scope="module")
def vix_high():
    """Load sample VIX data for processing. Returns per-day high only."""
    vix_df = pd.read_csv(SAMPLE_DATA_DIR / "VIX_History_16_2_26.csv")
    vix_df["DATE"] = pd.to_datetime(vix_df["DATE"])
    vix_df = vix_df[["DATE", "HIGH"]]
    vix_df.columns = ["DATE", "VIX"]
    return vix_df


@pytest.fixture(scope="module")
def vxo_df():
    """Load sample VXO data for processing. Returns per-day high only."""
    vxo_df = pd.read_csv(SAMPLE_DATA_DIR / "vxo_full.csv")
    vxo_df.rename(columns={"Unnamed: 0": "Date"}, inplace=True)
    vxo_df["Date"] = pd.to_datetime(vxo_df["Date"])
    vxo_df = vxo_df[["Date", "High"]]
    return vxo_df


@pytest.fixture(scope="module")
def vstoxx_df():
    """Load sample VIX data for processing. Returns per-day high only."""
    vstoxx_df = pd.read_csv(SAMPLE_DATA_DIR / "vstoxx_full.csv")
    vstoxx_df["Date"] = pd.to_datetime(vstoxx_df["Date"])
    vstoxx_df = vstoxx_df[["Date", "Indexvalue"]]
    return vstoxx_df


@pytest.fixture(scope="module")
def vix_high_envelope_p95(vix_high: pd.DataFrame) -> npt.NDArray:
    """Compute the envelope wave of the vix high values."""
    return rogue.core.get_envelope_wave(vix_high["VIX"], percentile=95)


@pytest.fixture(scope="module")
def vix_warnings_reference():
    """Load VIX df of results. Take rogue wave warnings only."""
    vol_df = pd.read_csv(REFERENCE_DIR / "VIX_volatility_df.csv")
    vix_warnings = vol_df["rogue wave warnings"].fillna(0)

    return vix_warnings


@pytest.fixture(scope="module")
def vxo_warnings_reference():
    """Load VIX df of results. Take rogue wave warnings only."""
    vol_df = pd.read_csv(REFERENCE_DIR / "VXO_volatility_df.csv")
    vxo_warnings = vol_df["rogue wave warnings"].fillna(0)

    return vxo_warnings


@pytest.fixture(scope="module")
def vstoxx_warnings_reference():
    """Load VIX df of results. Take rogue wave warnings only."""
    vol_df = pd.read_csv(REFERENCE_DIR / "VSTOXX_volatility_df.csv")
    vstoxx_warnings = vol_df["rogue wave warnings"].fillna(0)

    return vstoxx_warnings


@pytest.fixture(scope="module")
def vix_warnings(vix_high: pd.DataFrame) -> npt.NDArray:
    """Compute rogue wave warnings ."""
    vix = rogue.TimeSeries(signal=vix_high["VIX"], time=vix_high["DATE"], name="VIX")
    warning_signal, _, _ = rogue.core.real_time_simulation(
        vix.signal,
        vix.time,
        potential_window=80,
        search_window=10,
        filter_cutoff=95,
        threshold=50,
    )
    return warning_signal


@pytest.fixture(scope="module")
def vxo_warnings(vxo_df: pd.DataFrame) -> npt.NDArray:
    """Compute rogue wave warnings ."""
    vxo = rogue.TimeSeries(signal=vxo_df["High"], time=vxo_df["Date"], name="VXO")
    warning_signal, _, _ = rogue.core.real_time_simulation(
        vxo.signal,
        vxo.time,
        potential_window=80,
        search_window=10,
        filter_cutoff=95,
        threshold=50,
    )
    return warning_signal


@pytest.fixture(scope="module")
def vstoxx_warnings(vstoxx_df: pd.DataFrame) -> npt.NDArray:
    """Compute rogue wave warnings ."""
    vstoxx = rogue.TimeSeries(
        signal=vstoxx_df["Indexvalue"], time=vstoxx_df["Date"], name="VSTOXX"
    )
    warning_signal, _, _ = rogue.core.real_time_simulation(
        vstoxx.signal,
        vstoxx.time,
        potential_window=80,
        search_window=10,
        filter_cutoff=95,
        threshold=50,
    )
    return warning_signal


def test_envelope_wave(
    vix_high_envelope_p95: npt.NDArray,
    vix_high_envelope_p95_reference: pd.DataFrame,
):
    """Test the get_envelope_wave function against original implementation."""
    assert vix_high_envelope_p95 == pytest.approx(
        vix_high_envelope_p95_reference["FFT"], rel=1e-10
    )


def test_anderson(
    vix_high_envelope_p95: npt.NDArray,
    vix_high_anderson_L80_p95_reference: tuple[npt.NDArray, npt.NDArray],
):
    """Test the anderson_solver method against the original implementation."""
    exp_vals, exp_vecs = vix_high_anderson_L80_p95_reference

    # account for a bug in the original code where the time step was set to (n-1)/n
    dt = 79 / 80

    vals, vecs = rogue.core.anderson_solver(-(vix_high_envelope_p95[-80:] ** 2), dt)

    # eigenvalues are sorted in reverse order in original code
    print(vals)
    assert np.flip(vals) == pytest.approx(exp_vals)

    # eigenvectors are real, and the sign doesn't matter
    assert np.abs(np.flip(vecs, 1)) == pytest.approx(np.abs(exp_vecs))


def test_rogue(
    vix_warnings: npt.NDArray,
    vix_warnings_reference: pd.DataFrame,
):
    """Test the warning signal against original implementation."""
    assert vix_warnings == pytest.approx(vix_warnings_reference)


def test_rogue_vxo(
    vxo_warnings: npt.NDArray,
    vxo_warnings_reference: pd.DataFrame,
):
    """Test the warning signal against original implementation."""
    assert vxo_warnings == pytest.approx(vxo_warnings_reference)


def test_rogue_vstoxx(
    vstoxx_warnings: npt.NDArray,
    vstoxx_warnings_reference: pd.DataFrame,
):
    """Test the warning signal against original implementation."""
    assert vstoxx_warnings == pytest.approx(vstoxx_warnings_reference)
