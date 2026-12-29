"""Consistent charts for live notebooks and exported reports."""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from sklearn.tree import plot_tree

from .data import TARGETS
from .feature_groups import GROUPS

BLUE, ORANGE, GREEN = "#255E99", "#C55722", "#138478"
COLORS = [BLUE, ORANGE, GREEN]
TITLES = ["Fitness", "Precision"]
NAMES = ["Log", "Model", "Log–model", "Log + model", "Log + log–model",
         "Model + log–model", "All 98"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlecolor": "#203450",
                     "font.size": 10, "axes.titlepad": 12, "figure.dpi": 105})


def save(fig, out, name):
    folder = out / "figures"
    folder.mkdir(exist_ok=True, parents=True)
    for ext in ["pdf", "png"]:
        fig.savefig(folder / f"{name}.{ext}", dpi=170, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def overview(frame, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    pd.crosstab(frame.dataset, frame.origin).plot.barh(stacked=True, color=COLORS, ax=a)
    a.set(title="Records by dataset", xlabel="Records", ylabel="")
    b.scatter(*[frame[t] for t in TARGETS], s=6, alpha=.28, color=GREEN, rasterized=True)
    b.set(title="Paired alignment scores", xlabel="Fitness", ylabel="Precision")
    save(fig, out, "overview")


def partition(frame, manifest, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    pd.crosstab(frame.dataset, manifest.role)[["train", "test"]].plot.barh(
        stacked=True, color=COLORS, ax=axes[0])
    axes[0].set(title="Split by dataset", xlabel="Records", ylabel="")
    for ax, target, label in zip(axes[1:], TARGETS, TITLES):
        for role, color in zip(["train", "test"], COLORS):
            ax.hist(frame.loc[manifest.role.eq(role), target], density=True, bins=np.linspace(0, 1, 21),
                    color=color, alpha=.55, label=role)
        ax.set(title=label, xlabel="Score", ylabel="Density")
        ax.legend()
    save(fig, out, "split")


def performance(table, out, cv=False):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, target, label in zip(axes, TARGETS, TITLES):
        values = table[table.target == target].set_index("group").loc[list(GROUPS)]
        bars = ax.barh(NAMES, values["cv_mae" if cv else "mae"], color=BLUE,
                       xerr=values.cv_std if cv else None, capsize=3)
        ax.bar_label(bars, fmt="%.3f", padding=5)
        ax.margins(x=.22)
        ax.invert_yaxis()
        ax.set(title=label, xlabel="Validation MAE ± one SD" if cv else "Test MAE")
    save(fig, out, "validation" if cv else "test")


def predictions(tables, out, group="all98", residual=False):
    fig, axes = plt.subplots(len(tables), 2, figsize=(10, 4*len(tables)),
                             squeeze=False, layout="constrained")
    for row, (title, data) in zip(axes, tables.items()):
        for ax, target, label in zip(row, TARGETS, TITLES):
            d = data[(data.target == target) & (data.group == group)]
            if residual:
                ax.hist(d.residual, bins=40, color=GREEN)
                ax.axvline(0, ls="--", color="black")
                ax.set(xlabel="Actual − predicted", ylabel="Records")
            else:
                ax.scatter(d.actual, d.predicted, s=12, alpha=.35, color=BLUE, rasterized=True)
                ax.plot([0, 1], [0, 1], "--", color=ORANGE)
                ax.set(xlabel="Actual", ylabel="Predicted", xlim=(-.02, 1.02), ylim=(-.02, 1.02),
                       aspect="equal")
            ax.set_title(f"{title} · {label} · {group}")
    save(fig, out, ("residuals_" if residual else "predictions_") + group)


def source(feature, groups):
    return next(i for i, g in enumerate(["log", "model", "log-model"])
                if feature.removeprefix("missingindicator_") in groups[g])


def importance(data, groups, out, group="all98", top=15):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
    for ax, target, label in zip(axes, TARGETS, TITLES):
        rows = data[(data.target == target) & (data.group == group)].nlargest(top, "importance")
        ax.barh(rows.feature, rows.importance, color=[COLORS[source(f, groups)] for f in rows.feature])
        ax.tick_params(axis="y", labelsize=8)
        ax.invert_yaxis()
        ax.set(title=label, xlabel="Impurity reduction · normalized share")
        ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, NAMES)], loc="lower right")
    save(fig, out, "importance_" + group)


def tree(model, out, target, group):
    fig, ax = plt.subplots(figsize=(17, 5), layout="constrained")
    plot_tree(model["tree"], feature_names=list(model["imputer"].get_feature_names_out()),
              max_depth=2, filled=True, rounded=True, fontsize=7, ax=ax)
    ax.set_title(f"{target} · {group} · first three levels")
    save(fig, out, f"tree_{target}_{group}")


def comparison(gaps, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, target, label in zip(axes, TARGETS, TITLES):
        d = gaps.loc[target].loc[list(GROUPS)]
        y = np.arange(len(d))
        ax.barh(y-.19, d.within_domain, .36, color=BLUE, label="Random split")
        ax.barh(y+.19, d.out_of_domain, .36, color=ORANGE, label="Helpdesk")
        ax.set_yticks(y, NAMES)
        ax.invert_yaxis()
        ax.set(title=label, xlabel="Test MAE")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2)
    save(fig, out, "test_comparison")

    delta = gaps.delta_mae.unstack("target").loc[list(GROUPS), TARGETS].to_numpy()
    limit = abs(delta).max()
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.imshow(delta, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks([0, 1], TITLES)
    ax.set_yticks(range(7), NAMES)
    ax.set_title("MAE difference · Helpdesk minus random split")
    for (i, j), val in np.ndenumerate(delta):
        ax.text(j, i, f"{val:+.4f}", ha="center", va="center",
                color="white" if abs(val) > .55*limit else "black")
    save(fig, out, "gap")
