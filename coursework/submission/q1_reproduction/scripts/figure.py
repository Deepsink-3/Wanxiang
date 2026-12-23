"""First test window and paired differences over all test windows."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(first, windows, dest):
    dest.mkdir(exist_ok=True)
    ink, green, orange = "#173044", "#007B76", "#C45B1C"
    plt.rcParams.update({"font.size":11, "text.color":ink, "axes.labelcolor":ink})
    fig, (top, bottom) = plt.subplots(2, figsize=(11, 7), height_ratios=[2.2, 1],
                                     layout="constrained")
    for ax in (top, bottom):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=ink)
        ax.grid(axis="y", color="#DBE3E6", lw=.7)
        ax.set_axisbelow(True)
    x = np.arange(96)
    top.fill_between(x, first.observed, color="#D9EEEA")
    top.plot(x, first.observed, color=green, lw=2.3, label="Observed")
    top.plot(x, first.SeasonalNaive, color=orange, lw=2, label="SeasonalNaive")
    top.plot(x, first.AutoRidge, color=ink, ls="--", lw=1.9, label="AutoRidge")
    top.set_title("A   First forecast window   /   11–12 May 2019", loc="left", weight="bold")
    top.set_xlim(0,95)
    ticks = [0,13,25,37,49,61,73,85,95]
    top.set_xticks(ticks, first.time.iloc[ticks].dt.strftime("%H:%M"))
    top.set_ylabel("Power (source units)")
    top.legend(frameon=False, loc="upper right")
    top.annotate("05:30   observed 0.25", xy=(47,first.observed.iloc[47]),
                 xytext=(70, 1.45), arrowprops={"arrowstyle":"->","color":ink})
    delta = windows.SeasonalNaive - windows.AutoRidge
    bottom.bar(np.arange(1,33), delta, color=np.where(delta>0,green,orange))
    bottom.axhline(0, lw=.9, color=ink)
    bottom.set_title("B   MAE difference   /   positive values favor AutoRidge", loc="left",
                     weight="bold", pad=10)
    bottom.set(xlim=(.3,32.7), xticks=[1,4,8,12,16,20,24,28,32],
               xlabel="Test window", ylabel="Naive − Ridge")
    fig.savefig(dest / "test_windows.png", dpi=170)
    plt.close(fig)
