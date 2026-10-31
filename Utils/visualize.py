import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from collections import Counter
import seaborn as sns
import pandas as pd
import os
import numpy as np
import json
import optuna


class Visualizer:
    def __init__(self, name, mode, couple_mode, save_dir="checkpoints/results", hp_id=None):
        self.name = name
        self.mode = mode

        self.all_train_buffer = []
        self.acc_train_buffer = []
        self.mse_train_buffer = []

        self.hp_id = hp_id
        self.save_dir = save_dir

        self.couple_mode = couple_mode

        if self.hp_id is not None:
            self.save_dir += f"/hp/{self.couple_mode}/{self.hp_id}/{self.mode}"
        else:
            self.save_dir += f"/{self.mode}/{self.couple_mode}/{self.name}"
        os.makedirs(self.save_dir, exist_ok=True)

    def save_stats(self):
        os.makedirs(self.save_dir, exist_ok=True)

        def save_buffer(buffer, name):
            if len(buffer) == 0:
                return
            df = pd.DataFrame(buffer)

            if self.hp_id is not None:
                filename = os.path.join(self.save_dir, f"hp_{self.name}_{name}.csv")
            else:
                filename = os.path.join(self.save_dir, f"{self.name}_{name}.csv")

            write_header = not os.path.exists(filename)
            df.to_csv(filename, mode='a', header=write_header, index=False)

        save_buffer(self.all_train_buffer.copy(), "all_train")
        save_buffer(self.acc_train_buffer.copy(), "acc_train")
        save_buffer(self.mse_train_buffer.copy(), "mse_train")

    def add_loss(self, epoch, loss, dataset):
        self.all_train_buffer.append({
            "epoch": epoch,
            "loss": loss,
            "Dataset": dataset
        })

    def add_accuracy(self, epoch, acc, dataset):
        self.acc_train_buffer.append({
            "epoch": epoch,
            "acc": acc,
            "Dataset": dataset
        })

    def add_mse(self, epoch, loss, dataset):
        self.mse_train_buffer.append({
            "epoch": epoch,
            "loss": loss,
            "Dataset": dataset
        })

    def plot_loss(self, unit="Epoch"):
        df = pd.DataFrame(self.all_train_buffer)
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=df, x="epoch", y="loss", hue="Dataset")

        plt.title(f"Cross Entropy Loss over {unit}s")
        plt.xlabel(f"{unit}")
        plt.ylabel("Cross Entropy Loss")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f"{self.name}_train_loss_plot.png"))
        #plt.show()
        plt.close()

    def plot_accuracy(self, unit="Epoch"):
        df = pd.DataFrame(self.acc_train_buffer)
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=df, x="epoch", y="acc", hue="Dataset")

        plt.title(f"Accuracy over {unit}s")
        plt.xlabel(f"{unit}")
        plt.ylabel("Accuracy")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f"{self.name}_train_acc_plot.png"))
        #plt.show()
        plt.close()

    def plot_mse(self, unit="Session", scale="log"):
        df = pd.DataFrame(self.mse_train_buffer)
        plt.figure(figsize=(10, 6))
        sns.lineplot(data=df, x="epoch", y="loss", hue="Dataset")

        if scale == "log":
            plt.yscale("log")
            plt.title(f"Mean Squared Loss over {unit}s (log scale)")
            plt.xlabel(f"{unit}")
            plt.ylabel("Mean Squared Loss (log)")
            plt.minorticks_on()
        else:
            plt.title(f"Mean Squared Loss over {unit}s")
            plt.xlabel(f"{unit}")
            plt.ylabel("Mean Squared Loss")
        plt.grid(True, which='both')
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f"{self.name}_mse_plot.png"))
        # plt.show()
        plt.close()


def plot_recovery_rate(our_values, nesyrem_values, domain, type, metric, category):
    pairs = ["20/20", "50/50", "100/100", "250/250", "500/500", "500/20", "20/500"]

    df = pd.DataFrame({
        "pair": pairs * 2,
        "value": np.concatenate([our_values, nesyrem_values]),
        "method": ["Ours"] * len(our_values) + ["NeSymReS"] * len(nesyrem_values),
    })

    colors = sns.color_palette("viridis", 2)

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.lineplot(
        data=df,
        x="pair",
        y="value",
        hue="method",
        style="method",
        markers=True,
        dashes=False,
        palette=colors,
        linewidth=1.8,
        markersize=6,
        ax=ax,
    )

    # Value labels
    for _, row in df.iterrows():
        ax.text(
            row["pair"],
            row["value"] + 0.006,
            f"{row['value']:.3f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )

    ax.set_xlabel("independent / dependent sample count")
    ax.set_ylabel(rf"${metric}^{{{type}}}$")

    y_min = 0.04
    y_max = 0.70
    y_range = y_max - y_min
    margin = max(y_range * 0.15, 0.03)

    ax.set_ylim(max(0, y_min - margin), min(1, y_max + margin))

    if metric == "C":
        ax.set_title(rf"Recovery rate for {domain} domains ({category})")
    else:
        ax.set_title(rf"$R2^{{{type}}}$ score for {domain} domains ({category})")

    ax.legend(frameon=False, loc="upper left")
    # ax.spines["top"].set_visible(False)
    # ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        f"{domain}_{type}_{metric}_{category}",
        dpi=200,
        bbox_inches="tight",
    )
    print("saved")


def get_pair_stats(path, N=150):
    groups_c_iid = []
    groups_c_ood = []
    groups_r2_iid = []
    groups_r2_ood = []

    groups_f_c_iid = []
    groups_f_c_ood = []
    groups_f_r2_iid = []
    groups_f_r2_ood = []
    groups_g_c_iid = []
    groups_g_c_ood = []
    groups_g_r2_iid = []
    groups_g_r2_ood = []

    groups = ['20/20/', '50/50/', '100/100/', '250/250/', '500/500/', '20/500/', '500/20/']
    for g in groups:
        tmp_path_folder = path + g
        pair_c_iid = []
        pair_c_ood = []
        pair_r2_iid = []
        pair_r2_ood = []

        pair_f_c_iid = []
        pair_f_c_ood = []
        pair_f_r2_iid = []
        pair_f_r2_ood = []
        pair_g_c_iid = []
        pair_g_c_ood = []
        pair_g_r2_iid = []
        pair_g_r2_ood = []

        for i in range(N):
            try:
                tmp_path = tmp_path_folder + f'eq_{i}.json'
                stats = read_json(tmp_path)
                pair_c_iid.append(stats[0])
                pair_c_ood.append(stats[1])
                pair_r2_iid.append(stats[2])
                pair_r2_ood.append(stats[3])

                pair_f_c_iid.append(stats[4])
                pair_f_c_ood.append(stats[5])
                pair_g_c_iid.append(stats[6])
                pair_g_c_ood.append(stats[7])
                pair_f_r2_iid.append(stats[8])
                pair_f_r2_ood.append(stats[9])
                pair_g_r2_iid.append(stats[10])
                pair_g_r2_ood.append(stats[11])
            except:
                pair_c_iid.append(0.0)
                pair_c_ood.append(0.0)
                pair_r2_iid.append(0.0)
                pair_r2_ood.append(0.0)

                pair_f_c_iid.append(0.0)
                pair_f_c_ood.append(0.0)
                pair_g_c_iid.append(0.0)
                pair_g_c_ood.append(0.0)
                pair_f_r2_iid.append(0.0)
                pair_f_r2_ood.append(0.0)
                pair_g_r2_iid.append(0.0)
                pair_g_r2_ood.append(0.0)

        pair_c_iid = np.array(pair_c_iid)
        pair_c_ood = np.array(pair_c_ood)
        pair_r2_iid = np.array(pair_r2_iid)
        pair_r2_ood = np.array(pair_r2_ood)

        pair_f_c_iid = np.array(pair_f_c_iid)
        pair_f_c_ood = np.array(pair_f_c_ood)
        pair_g_c_iid = np.array(pair_g_c_iid)
        pair_g_c_ood = np.array(pair_g_c_ood)
        pair_f_r2_iid = np.array(pair_f_r2_iid)
        pair_f_r2_ood = np.array(pair_f_r2_ood)
        pair_g_r2_iid = np.array(pair_g_r2_iid)
        pair_g_r2_ood = np.array(pair_g_r2_ood)

        groups_c_iid.append(pair_c_iid.mean())
        groups_c_ood.append(pair_c_ood.mean())
        groups_r2_iid.append(pair_r2_iid.mean())
        groups_r2_ood.append(pair_r2_ood.mean())

        groups_f_c_iid.append(pair_f_c_iid.mean())
        groups_f_c_ood.append(pair_f_c_ood.mean())
        groups_g_c_iid.append(pair_g_c_iid.mean())
        groups_g_c_ood.append(pair_g_c_ood.mean())
        groups_f_r2_iid.append(pair_f_r2_iid.mean())
        groups_f_r2_ood.append(pair_f_r2_ood.mean())
        groups_g_r2_iid.append(pair_g_r2_iid.mean())
        groups_g_r2_ood.append(pair_g_r2_ood.mean())

    gaps_iid = []
    gaps_ood = []
    for i, o, gi, go in zip(groups_c_iid, groups_c_ood, groups_g_c_iid, groups_g_c_ood):
        gaps_iid.append(abs(i - gi))
        gaps_ood.append(abs(o - go))

    min_iid = np.array(gaps_iid).min()
    min_ood = np.array(gaps_ood).min()
    max_iid = np.array(gaps_iid).max()
    max_ood = np.array(gaps_ood).max()

    return groups_c_iid, groups_c_ood, groups_r2_iid, groups_r2_ood, groups_f_c_iid, groups_f_c_ood, groups_g_c_iid, groups_g_c_ood, groups_f_r2_iid, groups_f_r2_ood, groups_g_r2_iid, groups_g_r2_ood


def read_json(path):
    f = open(path, 'r')
    data = json.load(f)
    f.close()
    f_c_iid = data['f_score_combined_iid']['C']
    f_c_ood = data['f_score_combined_ood']['C']
    g_c_iid = data['g_score_combined_iid']['C']
    g_c_ood = data['g_score_combined_ood']['C']
    f_r2_iid = data['f_score_combined_iid']['R2']
    f_r2_ood = data['f_score_combined_ood']['R2']
    g_r2_iid = data['g_score_combined_iid']['R2']
    g_r2_ood = data['g_score_combined_ood']['R2']

    pair_c_iid = 0
    pair_c_ood = 0
    pair_r2_iid = 0
    pair_r2_ood = 0

    if f_c_iid >= 0.95 and g_c_iid >= 0.95:
        pair_c_iid = 1.0
    if f_c_ood >= 0.95 and g_c_ood >= 0.95:
        pair_c_ood = 1.0
    if f_r2_iid >= 0.95 and g_r2_iid >= 0.95:
        pair_r2_iid = 1.0
    if f_r2_ood >= 0.95 and g_r2_ood >= 0.95:
        pair_r2_ood = 1.0


    f_c_iid = 1.0 if f_c_iid >= 0.95 else 0.0
    g_c_iid = 1.0 if g_c_iid >= 0.95 else 0.0
    f_c_ood = 1.0 if f_c_ood >= 0.95 else 0.0
    g_c_ood = 1.0 if g_c_ood >= 0.95 else 0.0
    f_r2_iid = 1.0 if f_r2_iid >= 0.95 else 0.0
    g_r2_iid = 1.0 if g_r2_iid >= 0.95 else 0.0
    f_r2_ood = 1.0 if f_r2_ood >= 0.95 else 0.0
    g_r2_ood = 1.0 if g_r2_ood >= 0.95 else 0.0

    return pair_c_iid, pair_c_ood, pair_r2_iid, pair_r2_ood, f_c_iid, f_c_ood, g_c_iid, g_c_ood, f_r2_iid, f_r2_ood, g_r2_iid, g_r2_ood


def plot_nn_train(path_ind, path_dep, loss_text):
    ind = pd.read_csv(path_ind)
    dep = pd.read_csv(path_dep)

    xmin = min(ind["epoch"].min(), dep["epoch"].min())
    xmax = max(ind["epoch"].max(), dep["epoch"].max())

    ymin = min(ind["loss"].min(), dep["loss"].min())
    ymax = max(ind["loss"].max(), dep["loss"].max())

    x_buffer = (xmax - xmin) * 0.05
    y_buffer = (ymax - ymin) * 0.05

    xmin -= x_buffer
    xmax += x_buffer
    ymin -= y_buffer
    ymax += y_buffer

    # Plot 1
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=ind, x="epoch", y="loss", hue="Dataset")

    plt.title(f"{loss_text} Loss over Epochs")
    plt.xlabel(f"Epoch")
    plt.ylabel(f"{loss_text} Loss")
    plt.ylim(ymin, ymax)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Plot 2
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=dep, x="epoch", y="loss", hue="Dataset")

    plt.title(f"{loss_text} Loss over Epochs")
    plt.xlabel(f"Epoch")
    plt.ylabel(f"{loss_text} Loss")
    plt.ylim(ymin, ymax)
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_nn_train_shared(path_ind, path_dep, loss_text):
    ind = pd.read_csv(path_ind)
    dep = pd.read_csv(path_dep)

    # Label each data
    ind["Model"] = "Independent"
    dep["Model"] = "Dependent"

    # Combine both DataFrames
    combined = pd.concat([ind, dep], ignore_index=True)

    # Determine axis limits
    xmin = combined["epoch"].min()
    xmax = combined["epoch"].max()
    ymin = combined["loss"].min()
    ymax = combined["loss"].max()

    # Add padding to axes
    x_buffer = (xmax - xmin) * 0.05
    y_buffer = (ymax - ymin) * 0.05

    # Avoid zero-width axis ranges
    if x_buffer == 0:
        x_buffer = 1
    if y_buffer == 0:
        y_buffer = 0.05 * max(abs(ymin), abs(ymax), 1)

    xmin -= x_buffer
    xmax += x_buffer
    ymin -= y_buffer
    ymax += y_buffer

    # Plot both datasets together
    plt.figure(figsize=(10, 6))
    sns.lineplot(
        data=combined,
        x="epoch",
        y="loss",
        hue="Model",
        style="Dataset",
        hue_order=["Independent", "Dependent"],
        style_order=["Train", "Validation"],
        dashes={"Train": "", "Validation": (4, 2)},
        markers={"Train": "o", "Validation": "s"}
    )

    ax = plt.gca()
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, title="")

    plt.title(f"{loss_text} Loss over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel(f"{loss_text} Loss")
    plt.xlim(xmin, xmax)
    plt.ylim(ymin, ymax)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("nn_training_loss.svg", format="svg", bbox_inches="tight")
    plt.show()


def plot_nn_train_shared2(path_ind, path_dep, loss_text, output_name="nn_training_loss", width_mm=190, save_tiff=True):
    # Read data
    ind = pd.read_csv(path_ind)
    dep = pd.read_csv(path_dep)

    # Validate required columns
    required = {"epoch", "loss", "Dataset"}
    for name, df in [("Independent", ind), ("Dependent", dep)]:
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"{name} CSV is missing columns: {sorted(missing)}"
            )

    # Label each model
    ind["Model"] = "Independent"
    dep["Model"] = "Dependent"

    # Combine datasets
    combined = pd.concat([ind, dep], ignore_index=True)

    # Validate data labels
    expected_datasets = {"Train", "Validation"}
    actual_datasets = set(combined["Dataset"].dropna().unique())
    if not actual_datasets.issubset(expected_datasets):
        raise ValueError(
            f"Unexpected Dataset labels: {actual_datasets - expected_datasets}"
        )

    if combined.empty or combined[["epoch", "loss"]].isna().any().any():
        raise ValueError("The data must contain valid epoch and loss values.")

    # Convert target width from mm to inches
    width_in = width_mm / 25.4
    height_in = width_in * 0.62

    # Publication-friendly Matplotlib settings
    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }):
        # Create publication-sized figure
        fig, ax = plt.subplots(
            figsize=(width_in, height_in),
        )

        # Use tight_layout for compatibility with older Matplotlib
        fig.tight_layout()

        # Colorblind-friendly colors; line styles distinguish datasets
        palette = {
            "Independent": "#0072B2",
            "Dependent": "#D55E00",
        }

        sns.lineplot(
            data=combined,
            x="epoch",
            y="loss",
            hue="Model",
            style="Dataset",
            hue_order=["Independent", "Dependent"],
            style_order=["Train", "Validation"],
            palette=palette,
            dashes={
                "Train": "",
                "Validation": (4, 2),
            },
            markers={
                "Train": "o",
                "Validation": "s",
            },
            linewidth=1.4,
            markersize=4,
            ax=ax,
        )

        # Labels
        ax.set_title(f"{loss_text} Loss over Epochs", pad=8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(f"{loss_text} Loss")

        # Axis limits with padding
        xmin = combined["epoch"].min()
        xmax = combined["epoch"].max()
        ymin = combined["loss"].min()
        ymax = combined["loss"].max()

        x_range = xmax - xmin
        y_range = ymax - ymin

        x_buffer = 0.05 * x_range if x_range > 0 else 1
        y_buffer = (
            0.05 * y_range
            if y_range > 0
            else 0.05 * max(abs(ymin), abs(ymax), 1)
        )

        ax.set_xlim(xmin - x_buffer, xmax + x_buffer)
        ax.set_ylim(ymin - y_buffer, ymax + y_buffer)

        # Subtle grid, suitable for print
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)
        ax.set_axisbelow(True)
        sns.despine(ax=ax)

        # Keep the legend readable
        ax.legend(
            title=None,
            frameon=False,
            ncol=2,
            loc="best",
        )

        # Vector PDF: recommended primary submission file
        fig.savefig(
            f"{output_name}.pdf",
            format="pdf",
            bbox_inches="tight",
            pad_inches=0.03,
            facecolor="white",
        )

        # Optional high-resolution TIFF
        if save_tiff:
            fig.savefig(
                f"{output_name}.tif",
                format="tiff",
                dpi=1000,
                bbox_inches="tight",
                pad_inches=0.03,
                facecolor="white",
            )

        plt.show()
        plt.close(fig)


def get_hp_stats(path):
    study = optuna.load_study(
        study_name="mcts_tuning",
        storage=f"sqlite:///{path}my_study.db"
    )

    h_c = h_hr = float("-inf")
    l_c = l_hr = float("inf")
    cs = []
    hrs = []
    params = []
    for i, t in enumerate(study.trials):
        c, hr = t.values

        if c > h_c:
            h_c = c
        if hr > h_hr:
            h_hr = hr
        if c < l_c:
            l_c = c
        if c < l_hr:
            l_hr = hr
        cs.append(c)
        hrs.append(hr)
        params.append(t.params)

    c_range = h_c - l_c
    hr_range = h_hr - l_hr
    c20p = c_range * 0.1
    hr20p = hr_range * 0.1

    cs = np.array(cs)
    hrs = np.array(hrs)
    params = np.array(params)

    mask_c = cs >= (h_c - c20p)
    mask_hr = hrs >= (h_hr - hr20p)
    params_c = params[mask_c | mask_hr]

    e_i = []
    e_d = []
    for p in params_c:
        e_i.append(p['epsilonI'])
        e_d.append(p['epsilonD'])
    return e_i, e_d


def plot_hp(eps_I_20, eps_D_20, eps_I_500, eps_D_500):
    EPS_LOWER_BOUND = 0.005
    EPS_UPPER_BOUND = 0.2  # adjust to your actual search upper bound

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=False)
    fig.subplots_adjust(wspace=0.5, top=0.82)

    def count_plot(ax, values_20, values_500, title, max_count):
        counts_20 = Counter(values_20)
        counts_500 = Counter(values_500)

        norm = mcolors.Normalize(vmin=1, vmax=max_count)
        cmap = plt.get_cmap("viridis")

        # one point per unique value, y fixed per regime, color encodes count
        x_20 = list(counts_20.keys())
        c_20 = [counts_20[v] for v in x_20]
        y_20 = [1] * len(x_20)

        x_500 = list(counts_500.keys())
        c_500 = [counts_500[v] for v in x_500]
        y_500 = [0] * len(x_500)

        sc = ax.scatter(x_20 + x_500, y_20 + y_500, c=c_20 + c_500,
                        cmap=cmap, norm=norm, s=140, edgecolor="black",
                        linewidth=0.6, zorder=3)

        ax.axvline(EPS_LOWER_BOUND, color="gray", linestyle="--", linewidth=1, zorder=1)
        x_range = ax.get_xlim()
        offset = 0.03 * (x_range[1] - x_range[0])
        ax.text(EPS_LOWER_BOUND + offset, 1.35, "lower bound", fontsize=8, color="gray",
                ha="left", va="bottom")

        ax.set_yticks([0, 1])
        ax.set_yticklabels(["500-sample", "20-sample"])
        ax.set_ylim(-0.5, 1.5)
        ax.set_xlabel("value")
        ax.set_title(title)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", alpha=0.3)

        return sc

    # overall max count across BOTH panels, computed per-list and then maxed,
    # so the shared colorbar scale is correct (not mixing epsilonI and epsilonD together)
    max_count = max(
        max(Counter(eps_I_20).values(), default=1),
        max(Counter(eps_I_500).values(), default=1),
        max(Counter(eps_D_20).values(), default=1),
        max(Counter(eps_D_500).values(), default=1),
    )

    sc1 = count_plot(axes[0], eps_I_20, eps_I_500, r"$\varepsilon_I$", max_count)
    sc2 = count_plot(axes[1], eps_D_20, eps_D_500, r"$\varepsilon_D$", max_count)

    cbar = fig.colorbar(sc2, ax=axes, orientation="vertical", fraction=0.03, pad=0.04)
    cbar.set_label("number of top trials with this value")
    cbar.set_ticks(range(1, max_count + 1))

    fig.suptitle("Top 10% trials expansion threshold values by sample regime",
                 y=0.98)
    fig.show()
    print("saved")
