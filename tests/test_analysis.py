import numpy as np
import pytest

import rogue


@pytest.fixture(scope="module")
def sine_squared():
    """Sampled sine wave squared.

    Contains 24 points with three peaks at pi/2, 3pi/2, 5pi/2 (positions 4, 12, 20)
    """
    x = np.arange(0, 3 * np.pi, np.pi / 8)
    return x, np.sin(x) ** 2


@pytest.mark.parametrize("signal_fixture, expected", [("sine_squared", 1)])
def test_significant_wave_height(
    signal_fixture: str, expected: float, request: pytest.FixtureRequest
):
    _, y = request.getfixturevalue(signal_fixture)
    sa = rogue.analysis.SignalAnalyzer(y)
    assert sa.significant_wave_height == expected


@pytest.mark.parametrize(
    "signal_fixture, index, expected",
    [
        ("sine_squared", False, [np.pi / 2, 3 * np.pi / 2, 5 * np.pi / 2]),
        ("sine_squared", True, [4, 12, 20]),
    ],
)
def test_get_peaks(
    signal_fixture: str,
    index: bool,
    expected: list,
    request: pytest.FixtureRequest,
):
    x, y = request.getfixturevalue(signal_fixture)
    signal_analyzer = rogue.analysis.SignalAnalyzer(y, time=x)
    assert all(signal_analyzer.get_peaks(0, index) == expected)


@pytest.mark.parametrize(
    "signal_fixture, expected",
    [
        (
            "sine_squared",
            [
                0,
                0,
                0,
                0,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                0,
                1,
                2,
                3,
            ],
        ),
    ],
)
def test_time_since_last_peak(
    signal_fixture: str, expected: list, request: pytest.FixtureRequest
):
    _, y = request.getfixturevalue(signal_fixture)
    signal_analyzer = rogue.analysis.SignalAnalyzer(y)
    assert all(signal_analyzer.time_since_last_peak(0) == expected)


@pytest.mark.parametrize(
    "signal_fixture, expected",
    [
        (
            "sine_squared",
            [4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0],
        ),
    ],
)
def test_time_until_last_peak(
    signal_fixture: str, expected: list, request: pytest.FixtureRequest
):
    _, y = request.getfixturevalue(signal_fixture)
    signal_analyzer = rogue.analysis.SignalAnalyzer(y)
    assert all(signal_analyzer.time_until_next_peak(0) == expected)
