# %%
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# %%
# This will read and write files to and from the parent folder
path = str(pathlib.Path(__file__).parent) + "/results/"

series_name = ["vix", "vstoxx", "vxo"]
threshold_vix = 300
threshold_vxo = 700
threshold_vstoxx = 300
# load data
volatility_raw = {}
volatility = {}
volatility_df = {}
rt_warnings = {}
for name in series_name:
    volatility[name] = pd.read_csv(path + f"{name}_envelope.csv", index_col=0).values
    volatility_df[name] = pd.read_csv(path + f"{name}_volatility_df.csv", index_col=0)
    rt_warnings[name] = pd.read_csv(path + f"{name}_rt_warnings.csv", index_col=0)
    volatility_raw[name] = volatility_df[name]["Raw"].values
# cross correlations
vstoxx_cross_corr = pd.read_csv(path + "vstoxx_cross_corr.csv", index_col=0)
vxo_cross_corr = pd.read_csv(path + "vxo_cross_corr.csv", index_col=0)
vix_cross_corr = pd.read_csv(path + "vix_cross_corr.csv", index_col=0)

#  Dates as datetime index
dates = {}
date_index = {}
for name in series_name:
    dates[name] = pd.to_datetime(volatility_df[name].Date.values)
    date_index[name] = pd.DataFrame(dates[name])
    date_index[name] = date_index[name].reset_index().set_index(0)
# %%
# -------------------------------------
# --------Figures----------------------
# -------------------------------------
# %%
# Plot of the VIX in 2018 and 2020 showing signals on the day of the event and the day received
matplotlib.rc("font", size=30)
plt.rcParams["savefig.dpi"] = 600
fig, ax = plt.subplots(2, 2, figsize=(26, 14), layout="tight")
ax0 = ax[0, 0].twinx()
ax1 = ax[0, 1].twinx()
ax0.vlines(
    x=dates["vix"][
        rt_warnings["vix"].index[
            rt_warnings["vix"].index.isin(
                date_index["vix"].loc["2017-11":"2018-06", "index"].values
            )
        ]
    ],
    ymin=0,
    ymax=rt_warnings["vix"].loc[
        rt_warnings["vix"].index[
            rt_warnings["vix"].index.isin(
                date_index["vix"].loc["2017-11":"2018-06", "index"].values
            )
        ],
        "signal count",
    ],
    color="orange",
    label="signal count",
    linestyle="--",
)
ax0.set_ylabel("signal count", color="orange")
ax0.tick_params(axis="y", labelcolor="orange")
ax[0, 0].plot(
    dates["vix"][date_index["vix"].loc["2017-11":"2018-06", "index"].values],
    volatility_raw["vix"][date_index["vix"].loc["2017-11":"2018-06", "index"].values],
)
ax[0, 0].set_ylabel("VIX", color="tab:blue")
ax[0, 0].tick_params(axis="y", labelcolor="tab:blue")
ax1.vlines(
    x=dates["vix"][
        rt_warnings["vix"][
            (
                rt_warnings["vix"].index.isin(
                    date_index["vix"].loc["2017-11":"2018-06", "index"].values
                )
            )
            & (rt_warnings["vix"]["real time signals"] == 1)
        ].index
    ],
    ymin=0,
    ymax=rt_warnings["vix"].loc[
        (
            rt_warnings["vix"].index.isin(
                date_index["vix"].loc["2017-11":"2018-06", "index"].values
            )
        )
        & (rt_warnings["vix"]["real time signals"] == 1),
        "max gradients",
    ],
    color="red",
    label="signals (day received)",
    linestyle=":",
)
ax1.vlines(
    x=rt_warnings["vix"].loc[
        (
            rt_warnings["vix"].index.isin(
                date_index["vix"].loc["2017-11":"2018-06", "index"].values
            )
        )
        & (rt_warnings["vix"]["real time signals"] == 1),
        "max signal event date",
    ],
    ymin=0,
    ymax=rt_warnings["vix"].loc[
        (
            rt_warnings["vix"].index.isin(
                date_index["vix"].loc["2017-11":"2018-06", "index"].values
            )
        )
        & (rt_warnings["vix"]["real time signals"] == 1),
        "max gradients",
    ],
    color="blue",
    label="signals (day of event)",
    linestyle=":",
)
ax1.set_ylabel("signal strength")
ax1.legend(loc="upper right")
ax[0, 1].plot(
    dates["vix"][date_index["vix"].loc["2017-11":"2018-06", "index"].values],
    volatility_raw["vix"][date_index["vix"].loc["2017-11":"2018-06", "index"].values],
)
ax[0, 1].set_ylabel("VIX", color="tab:blue")
ax[0, 1].tick_params(axis="y", labelcolor="tab:blue")

ax2 = ax[1, 0].twinx()
ax3 = ax[1, 1].twinx()
ax2.vlines(
    x=dates["vix"][
        rt_warnings["vix"].index[
            rt_warnings["vix"].index.isin(
                date_index["vix"].loc["2019-11":"2020-06", "index"].values
            )
        ]
    ],
    ymin=0,
    ymax=rt_warnings["vix"].loc[
        rt_warnings["vix"].index[
            rt_warnings["vix"].index.isin(
                date_index["vix"].loc["2019-11":"2020-06", "index"].values
            )
        ],
        "signal count",
    ],
    color="orange",
    linestyle="--",
)
ax2.set_ylabel("signal count", color="orange")
ax2.tick_params(axis="y", labelcolor="orange")
ax[1, 0].plot(
    dates["vix"][date_index["vix"].loc["2019-11":"2020-06", "index"].values],
    volatility_raw["vix"][date_index["vix"].loc["2019-11":"2020-06", "index"].values],
)
ax3.vlines(
    x=dates["vix"][
        rt_warnings["vix"][
            (
                rt_warnings["vix"].index.isin(
                    date_index["vix"].loc["2019-11":"2020-06", "index"].values
                )
            )
            & (rt_warnings["vix"]["real time signals"] == 1)
        ].index
    ],
    ymin=0,
    ymax=rt_warnings["vix"].loc[
        (
            rt_warnings["vix"].index.isin(
                date_index["vix"].loc["2019-11":"2020-06", "index"].values
            )
        )
        & (rt_warnings["vix"]["real time signals"] == 1),
        "max gradients",
    ],
    color="red",
    linestyle=":",
)
ax3.vlines(
    x=rt_warnings["vix"].loc[
        (
            rt_warnings["vix"].index.isin(
                date_index["vix"].loc["2019-11":"2020-06", "index"].values
            )
        )
        & (rt_warnings["vix"]["real time signals"] == 1),
        "max signal event date",
    ],
    ymin=0,
    ymax=rt_warnings["vix"].loc[
        (
            rt_warnings["vix"].index.isin(
                date_index["vix"].loc["2019-11":"2020-06", "index"].values
            )
        )
        & (rt_warnings["vix"]["real time signals"] == 1),
        "max gradients",
    ],
    color="blue",
    linestyle=":",
)
ax[1, 1].plot(
    dates["vix"][date_index["vix"].loc["2019-11":"2020-06", "index"].values],
    volatility_raw["vix"][date_index["vix"].loc["2019-11":"2020-06", "index"].values],
)
ax3.set_ylabel("signal strength")

ax[1, 0].set_ylabel("VIX", color="tab:blue")
ax[1, 0].tick_params(axis="y", labelcolor="tab:blue")
ax[1, 1].set_ylabel("VIX", color="tab:blue")
ax[1, 1].tick_params(axis="y", labelcolor="tab:blue")

ax[0, 0].tick_params("x", rotation=45)
ax[0, 1].tick_params("x", rotation=45)
ax[1, 0].tick_params("x", rotation=45)
ax[1, 1].tick_params("x", rotation=45)


ax1.set_ylim(top=ax3.get_ylim()[1])
ax0.set_ylim(top=ax2.get_ylim()[1])
ax[0, 0].set_ylim(top=ax[1, 0].get_ylim()[1])
ax[0, 1].set_ylim(top=ax[1, 0].get_ylim()[1])
ax[0, 0].annotate(
    "a)",
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
ax[0, 1].annotate(
    "b)",
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
ax[1, 0].annotate(
    "c)",
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
ax[1, 1].annotate(
    "d)",
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)

plt.savefig(
    path + "VIX signal counts and signal strengths 2018 and 2020", bbox_inches="tight"
)
# %%
matplotlib.rc("font", size=24)
plt.rcParams["savefig.dpi"] = 600
# Plotting max gradient multiplied by low signal count
fig, ax = plt.subplots(2, 1, figsize=(25, 20))

ax[0].plot(
    dates["vxo"][date_index["vxo"].loc["2020":"2021", "index"].values],
    volatility_raw["vxo"][date_index["vxo"].loc["2020":"2021", "index"].values],
    color="grey",
    label="VXO",
)
ax[0].set_ylim(bottom=-20)
ax[0].set_ylabel("VXO")
ax1 = ax[0].twinx()
ax1.set_ylim(
    bottom=0,
    top=np.max(
        volatility_df["vxo"].loc[:, "max gradients"]
        * volatility_df["vxo"].loc[:, "signal count (low)"]
    )
    + 100,
)
# ax[1].hlines(xmin=dates['vxo']date_index['vxo'].loc['2020':'2021',"index"].values][0], xmax=dates['vxo']date_index['vxo'].loc['2020':'2021',"index"].values][-1], y=35)
ax1.vlines(
    x=dates["vxo"][date_index["vxo"].loc["2020":"2021", "index"].values],
    ymin=0,
    ymax=volatility_df["vxo"].loc[
        date_index["vxo"].loc["2020":"2021", "index"].values, "max gradients"
    ]
    * volatility_df["vxo"].loc[
        date_index["vxo"].loc["2020":"2021", "index"].values, "signal count (low)"
    ],
    color="r",
    label="rogue wave warning signals",
)
ax1.hlines(
    xmin=dates["vxo"][date_index["vxo"].loc["2020":"2021", "index"].values][0],
    xmax=dates["vxo"][date_index["vxo"].loc["2020":"2021", "index"].values][-1],
    y=700,
    label="threshold",
)
ax1.set_ylabel("signal strength")
ax[1].plot(
    dates["vxo"][date_index["vxo"].loc["2020":"2021", "index"].values],
    volatility_raw["vxo"][date_index["vxo"].loc["2020":"2021", "index"].values],
    color="grey",
    label="VXO",
)
ax[1].set_ylim(bottom=-20)
ax[1].set_ylabel("VXO")
ax2 = ax[1].twinx()
ax2.set_ylim(bottom=0, top=600)
ax2.vlines(
    x=dates["vxo"][
        volatility_df["vxo"]
        .loc[
            date_index["vxo"].loc["2020":"2021", "index"].values,
            "max gradients date index",
        ]
        .values.astype(int)
    ],
    ymin=0,
    ymax=volatility_df["vxo"].loc[
        date_index["vxo"].loc["2020":"2021", "index"].values, "max gradients"
    ],
    color="orange",
    label="max gradient (day of event)",
    linestyle="--",
)
ax2.vlines(
    x=dates["vxo"][date_index["vxo"].loc["2020":"2021", "index"].values],
    ymin=0,
    ymax=volatility_df["vxo"].loc[
        date_index["vxo"].loc["2020":"2021", "index"].values, "max gradients"
    ],
    color="blue",
    label="max gradient (day received)",
    linestyle="--",
    alpha=0.3,
)
ax2.set_ylabel("max gradient")
lines, labels = ax[0].get_legend_handles_labels()
lines2, labels2 = ax[1].get_legend_handles_labels()
lines3, labels3 = ax1.get_legend_handles_labels()
lines4, labels4 = ax2.get_legend_handles_labels()
ax[0].legend(lines + lines3, labels + labels3)
ax[1].legend(lines2 + lines4, labels2 + labels4)
ax[0].annotate(
    "a)",
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
ax[1].annotate(
    "b)",
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(+0.5, -0.5),
    textcoords="offset fontsize",
    fontsize="medium",
    verticalalignment="top",
)
plt.savefig(path + "vxo max gradients and signals 2020.pdf", bbox_inches="tight")

# %%
# Plotting  max gradients and max gradient multiplied by low signal count
for name in series_name:
    peak_dates = volatility_df[name].loc[
        volatility_df[name]["peaks"] == 1, "date index"
    ]
    peak_dates_low = volatility_df[name].loc[
        volatility_df[name]["peaks low"] == 1, "date index"
    ]

    matplotlib.rc("font", size=30)
    plt.rcParams["savefig.dpi"] = 600
    fig, ax = plt.subplots(2, 1, figsize=(25, 20))
    ax[0].plot(
        dates[name],
        volatility_raw[name] / np.max(volatility_raw[name]),
        color="black",
        label=name,
        alpha=0.5,
    )
    ax[0].plot(
        dates[name],
        volatility_df[name].loc[:, "max gradients"]
        / np.max(volatility_df[name]["max gradients"]),
        label="max gradient (last 10 days)",
    )
    ax[1].plot(dates[name], volatility[name], color="grey", label="envelope wave")
    if name == "vxo":
        ax[1].axvspan(
            dates[name][0],
            dates[name][date_index[name].loc["2004", "index"].values[-1]],
            color="grey",
            alpha=0.1,
            lw=0,
        )
    if name == "vstoxx":
        ax[1].axvspan(
            dates[name][0],
            dates[name][date_index[name].loc["2013", "index"].values[-1]],
            color="grey",
            alpha=0.1,
            lw=0,
        )
    ax[1].scatter(
        dates[name][peak_dates],
        volatility[name][peak_dates],
        color="r",
        s=80,
        label="envelope wave peaks",
    )
    ax[1].scatter(
        dates[name][peak_dates_low],
        volatility[name][peak_dates_low],
        color="r",
        marker="x",
        s=80,
        label="envelope wave peaks (low)",
    )
    ax[1].set_ylim(bottom=-20)
    ax1 = ax[1].twinx()
    ax1.set_ylim(
        bottom=0,
        top=np.max(
            volatility_df[name].loc[:, "max gradients"]
            * volatility_df[name].loc[:, "signal count (low)"]
        )
        + 100,
    )
    ax1.vlines(
        x=dates[name],
        ymin=0,
        ymax=np.where(
            (volatility_df[name]["days since last low peak"] <= 10),
            volatility_df[name].loc[:, "max gradients"]
            * volatility_df[name].loc[:, "signal count (low)"],
            0,
        ),
        color="tab:blue",
        linestyle="--",
        label="rogue wave warning signals \n(in 10 days following peaks)",
    )
    ax1.vlines(
        x=dates[name],
        ymin=0,
        ymax=np.where(
            (
                (volatility_df[name]["days since last low peak"] > 10)
                | (volatility_df[name]["days since last peak"].isna())
            ),
            volatility_df[name].loc[:, "max gradients"]
            * volatility_df[name].loc[:, "signal count (low)"],
            0,
        ),
        color="r",
        label="rogue wave warning signals \n(surpressed following peaks)",
    )
    if name == "vxo":
        ax1.hlines(
            y=threshold_vxo,
            xmin=dates[name][0],
            xmax=dates[name][-1],
            label="out-of-sample test threshold",
            color="black",
            linestyle="--",
        )
    if name == "vstoxx":
        ax1.hlines(
            y=threshold_vstoxx,
            xmin=dates[name][0],
            xmax=dates[name][-1],
            label="out-of-sample test threshold",
            color="black",
            linestyle="--",
        )
    if name == "vix":
        ax1.hlines(
            y=threshold_vix,
            xmin=dates[name][0],
            xmax=dates[name][-1],
            label="reliability threshold",
            color="black",
            linestyle="--",
        )
    lines, labels = ax[0].get_legend_handles_labels()
    lines2, labels2 = ax[1].get_legend_handles_labels()
    lines3, labels3 = ax1.get_legend_handles_labels()
    ax[0].legend(
        lines + lines2 + lines3, labels + labels2 + labels3, bbox_to_anchor=(1.0, 1.05)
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
    ax[1].annotate(
        "b)",
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(+0.5, -0.5),
        textcoords="offset fontsize",
        fontsize="medium",
        verticalalignment="top",
    )
    plt.savefig(path + f"{name} max gradients and signals.pdf", bbox_inches="tight")
# %%
# Plotting max gradients multiplied by low signal count
for name in series_name:
    peak_dates = volatility_df[name].loc[
        volatility_df[name]["peaks"] == 1, "date index"
    ]
    peak_dates_low = volatility_df[name].loc[
        volatility_df[name]["peaks low"] == 1, "date index"
    ]
    matplotlib.rc("font", size=36)
    plt.rcParams["savefig.dpi"] = 600
    fig, ax = plt.subplots(1, 1, figsize=(25, 10))

    ax.plot(dates[name], volatility[name], color="grey", label=f"{name} envelope wave")
    if name == "vxo":
        ax.axvspan(
            dates[name][0],
            dates[name][date_index[name].loc["2004", "index"].values[-1]],
            color="grey",
            alpha=0.1,
            lw=0,
        )
    if name == "vstoxx":
        ax.axvspan(
            dates[name][0],
            dates[name][date_index[name].loc["2013", "index"].values[-1]],
            color="grey",
            alpha=0.1,
            lw=0,
        )

    ax.scatter(
        dates[name][peak_dates],
        volatility[name][peak_dates],
        color="r",
        s=80,
        label="envelope wave peaks",
    )
    ax.scatter(
        dates[name][peak_dates_low],
        volatility[name][peak_dates_low],
        color="r",
        marker="x",
        s=80,
        label="envelope wave peaks (low)",
    )
    ax.set_ylim(bottom=-20)
    ax1 = ax.twinx()
    ax1.set_ylim(
        bottom=0,
        top=np.max(
            volatility_df[name].loc[:, "max gradients"]
            * volatility_df[name].loc[:, "signal count (low)"]
        )
        + 100,
    )
    ax1.vlines(
        x=dates[name],
        ymin=0,
        ymax=np.where(
            (volatility_df[name]["days since last low peak"] <= 10),
            volatility_df[name].loc[:, "max gradients"]
            * volatility_df[name].loc[:, "signal count (low)"],
            0,
        ),
        color="tab:blue",
        linestyle="--",
        label="rogue wave warning signals \n(in 10 days following peaks)",
    )
    ax1.vlines(
        x=dates[name],
        ymin=0,
        ymax=np.where(
            (
                (volatility_df[name]["days since last low peak"] > 10)
                | (volatility_df[name]["days since last peak"].isna())
            ),
            volatility_df[name].loc[:, "max gradients"]
            * volatility_df[name].loc[:, "signal count (low)"],
            0,
        ),
        color="r",
        label="rogue wave warning signals \n(surpressed following peaks)",
    )
    if name == "vxo":
        ax1.hlines(
            y=threshold_vxo,
            xmin=dates[name][0],
            xmax=dates[name][-1],
            label="out-of-sample test threshold",
            color="black",
            linestyle="--",
        )
    if name == "vstoxx":
        ax1.hlines(
            y=threshold_vstoxx,
            xmin=dates[name][0],
            xmax=dates[name][-1],
            label="out-of-sample test threshold",
            color="black",
            linestyle="--",
        )
    if name == "vix":
        ax1.hlines(
            y=threshold_vix,
            xmin=dates[name][0],
            xmax=dates[name][-1],
            label="reliability threshold",
            color="black",
            linestyle="--",
        )
    lines, labels = ax.get_legend_handles_labels()
    lines3, labels3 = ax1.get_legend_handles_labels()
    ax.legend(lines + lines3, labels + labels3, bbox_to_anchor=(1.075, 1.05))
    ax.tick_params("x", rotation=45)

    plt.savefig(path + f"{name} signals.pdf", bbox_inches="tight")

# %%
# Plotting cross correlation for VIX, VXO, and VSTOX

matplotlib.rc("font", size=24)
plt.rcParams["savefig.dpi"] = 600
# Plot the cross correlation
plt.figure(figsize=(12, 8))
plt.plot(vxo_cross_corr, color="black", linestyle="--", label="VXO")
plt.plot(vstoxx_cross_corr, color="black", linestyle=":", label="VSTOXX")
plt.plot(vix_cross_corr, color="black", linestyle="-", label="VIX")


plt.xlabel("$\\tau$")

plt.ylabel("Pearson cross correlation")
plt.fill_between(x=[0, 9], y1=0.45, y2=0.8, alpha=0.2, color="black")
plt.vlines(ymin=0.45, ymax=0.8, x=0, color="black")
plt.legend()
plt.savefig(path + "cross correlations.pdf", bbox_inches="tight")
# %%
