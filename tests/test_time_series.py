"""Tests the TimeSeries class."""

import numpy as np
import pytest

import rogue


@pytest.fixture(scope="module")
def sin_squared():
    """Sampled sine wave squared between 0 and 3pi.

    Contains 24 points with three peaks at pi/2, 3pi/2, 5pi/2 (positions 4, 12, 20)
    """
    x = np.arange(0, 3 * np.pi, np.pi / 8)
    return x, np.sin(x) ** 2


@pytest.fixture(scope="module")
def x_sin_squared():
    """Sampled function x*sin(x)^2 between 0 and 6pi.

    Contains 38 points with five peaks as positions 4, 10, 16, 22, 28, 34.
    """
    x = np.arange(0, 6 * np.pi, 0.16 * np.pi)
    return x, x * np.sin(x) ** 2


@pytest.mark.parametrize(
    "signal_fixture, expected",
    [("sin_squared", 1), ("x_sin_squared", 14.557014)],
)
def test_significant_wave_prominence(
    signal_fixture: str, expected: float, request: pytest.FixtureRequest
):
    """SWH is the average of the top third of peak prominences."""
    _, y = request.getfixturevalue(signal_fixture)
    sa = rogue.TimeSeries(y)
    assert sa.significant_wave_prominence == pytest.approx(expected)


@pytest.mark.parametrize(
    "signal_fixture, threshold, index, expected",
    [
        ("sin_squared", 0, False, [np.pi / 2, 3 * np.pi / 2, 5 * np.pi / 2]),
        ("sin_squared", 0, True, [4, 12, 20]),
        ("sin_squared", 0.5, True, [4, 12, 20]),
        ("sin_squared", 1.1, True, []),
        ("x_sin_squared", 0, True, [4, 10, 16, 22, 28, 34]),
        ("x_sin_squared", 1, True, [34]),
        ("x_sin_squared", 0.5, True, [16, 22, 28, 34]),
    ],
)
def test_get_peaks(
    signal_fixture: str,
    threshold: float,
    index: bool,
    expected: list,
    request: pytest.FixtureRequest,
):
    x, y = request.getfixturevalue(signal_fixture)
    signal_analyzer = rogue.TimeSeries(y, time=x)
    assert all(signal_analyzer.get_peaks(threshold, index) == expected)


@pytest.mark.parametrize(
    "signal_fixture, pad, expected",
    [
        (
            "sin_squared",
            True,
            [
                -1,
                -1,
                -1,
                -1,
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
        (
            "sin_squared",
            False,
            [0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3],
        ),
        (
            "x_sin_squared",
            True,
            [
                -1,
                -1,
                -1,
                -1,
                0,
                1,
                2,
                3,
                4,
                5,
                0,
                1,
                2,
                3,
                4,
                5,
                0,
                1,
                2,
                3,
                4,
                5,
                0,
                1,
                2,
                3,
                4,
                5,
                0,
                1,
                2,
                3,
                4,
                5,
                0,
                1,
                2,
                3,
            ],
        ),
        (
            "x_sin_squared",
            False,
            [
                0,
                1,
                2,
                3,
                4,
                5,
                0,
                1,
                2,
                3,
                4,
                5,
                0,
                1,
                2,
                3,
                4,
                5,
                0,
                1,
                2,
                3,
                4,
                5,
                0,
                1,
                2,
                3,
                4,
                5,
                0,
                1,
                2,
                3,
            ],
        ),
    ],
)
def test_time_since_last_peak(
    signal_fixture: str, pad: bool, expected: list, request: pytest.FixtureRequest
):
    _, y = request.getfixturevalue(signal_fixture)
    signal_analyzer = rogue.TimeSeries(y)
    assert all(signal_analyzer.time_since_last_peak(0, pad=pad) == expected)


@pytest.mark.parametrize(
    "signal_fixture, pad, expected",
    [
        (
            "sin_squared",
            True,
            [4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0, -1, -1, -1],
        ),
        (
            "sin_squared",
            False,
            [4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0, 7, 6, 5, 4, 3, 2, 1, 0],
        ),
        (
            "x_sin_squared",
            True,
            [
                4,
                3,
                2,
                1,
                0,
                5,
                4,
                3,
                2,
                1,
                0,
                5,
                4,
                3,
                2,
                1,
                0,
                5,
                4,
                3,
                2,
                1,
                0,
                5,
                4,
                3,
                2,
                1,
                0,
                5,
                4,
                3,
                2,
                1,
                0,
                -1,
                -1,
                -1,
            ],
        ),
        (
            "x_sin_squared",
            False,
            [
                4,
                3,
                2,
                1,
                0,
                5,
                4,
                3,
                2,
                1,
                0,
                5,
                4,
                3,
                2,
                1,
                0,
                5,
                4,
                3,
                2,
                1,
                0,
                5,
                4,
                3,
                2,
                1,
                0,
                5,
                4,
                3,
                2,
                1,
                0,
            ],
        ),
    ],
)
def test_time_until_last_peak(
    signal_fixture: str, pad: bool, expected: list, request: pytest.FixtureRequest
):
    _, y = request.getfixturevalue(signal_fixture)
    signal_analyzer = rogue.TimeSeries(y)
    assert all(signal_analyzer.time_until_next_peak(0, pad=pad) == expected)
