"""Helper functions for plotting with plotly.

Mostly TODO
"""

import plotly.graph_objects as go

from . import utils
from .time_series import TimeSeries


def plot_time_series(
    time_series: TimeSeries, fig: go.Figure | None = None
) -> go.Figure:
    """Plot a time series using a plotly scatter plot.

    Parameters
    ----------
    fig
        An existing plotly figure to which the scatter plot is added if
        given. Otherwise, a new figure is created.

    Returns
    -------
    go.Figure
        Plotly figure.
    """
    if fig is None:
        fig = go.Figure()

    fig.add_trace(
        go.Scatter(x=time_series.time, y=time_series.signal, name=time_series.name),
    )

    fig.update_layout(
        xaxis={"title": "Time"},
        yaxis={"title": time_series.name},
    )
    return fig


def plot_peaks(
    peaks: utils.IntArray | utils.TimeArray, fig: go.Figure, **vline_kwargs
) -> go.Figure:
    for p in peaks:
        fig.add_vline(p, **vline_kwargs)
    return fig
