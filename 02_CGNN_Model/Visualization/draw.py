import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import MultipleLocator

# 全局字体设置为 Times New Roman 粗体
mpl.rcParams["font.family"] = "Times New Roman"
mpl.rcParams["font.weight"] = "bold"
mpl.rcParams["mathtext.fontset"] = "stix"
mpl.rcParams["axes.unicode_minus"] = False


def calc_stats(p, t):
    ss_res = np.sum((t - p) ** 2)
    ss_tot = np.sum((t - np.mean(t)) ** 2)
    r2 = 1.0 - ss_res / (ss_tot + 1e-10)
    rmse = np.sqrt(np.mean((t - p) ** 2))
    mae = np.mean(np.abs(t - p))
    return r2, rmse, mae


def plot_single_fit(
    y_true,
    y_pred,
    label: str,
    color: str,
    save_path: str,
    lim=(-2.5, 2.5),
    ticks=None,
):
    r2, rmse, mae = calc_stats(y_pred, y_true)
    vmin, vmax = lim

    fig, ax = plt.subplots(figsize=(12, 10), dpi=300, facecolor="white")
    title_font = {"family": "Times New Roman", "weight": "bold", "size": 40}

    ax.set_facecolor("white")
    ax.scatter(y_true, y_pred, s=90, alpha=0.75, color=color, edgecolors="white", linewidths=0.6, zorder=3)
    ax.plot([vmin, vmax], [vmin, vmax], linestyle="--", color="black", linewidth=2.5, zorder=4)
    ax.set_xlim(vmin, vmax)
    ax.set_ylim(vmin, vmax)
    ax.set_aspect("equal", adjustable="box")

    # 强制 x 轴和 y 轴使用完全相同的刻度（步长为 1）
    if ticks is not None:
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
    else:
        ax.xaxis.set_major_locator(MultipleLocator(1.0))
        ax.yaxis.set_major_locator(MultipleLocator(1.0))

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(3)

    ax.tick_params(
        axis="both",
        which="major",
        direction="in",
        top=False,
        right=False,
        left=True,
        bottom=True,
        width=3,
        length=8,
        labelsize=35,
        pad=10,
    )
    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_family("Times New Roman")
        tick_label.set_weight("bold")

    ax.set_xlabel(f"Calculated {label} (eV)", fontdict=title_font)
    ax.set_ylabel(f"Predicted {label} (eV)", fontdict=title_font)
    ax.text(
        0.05, 0.95,
        f"$R^2$ = {r2:.4f}\nRMSE = {rmse:.4f} eV\nMAE = {mae:.4f} eV",
        transform=ax.transAxes,
        fontsize=32,
        fontweight="bold",
        family="Times New Roman",
        verticalalignment="top",
    )
    ax.grid(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=600, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"已生成：{save_path} | R2={r2:.4f}, RMSE={rmse:.4f} eV, MAE={mae:.4f} eV")


if __name__ == "__main__":
    csv_file = r"/CGNN_Model/Final_Model\all_vbm_cbm_fitting_plot.csv"
    out_dir = os.path.dirname(csv_file)
    df = pd.read_csv(csv_file)

    # 1. ΔVBM1, ΔCBM1, ΔVBM2, ΔCBM2 独立拟合图（x/y 刻度完全一致：[-2, -1, 0, 1, 2]）
    delta_targets = [
        ("True_dVBM1", "Pred_dVBM1", r"$\Delta\mathrm{VBM}_1$", "#1f77b4", "fit_delta_VBM1.png"),
        ("True_dCBM1", "Pred_dCBM1", r"$\Delta\mathrm{CBM}_1$", "#d62728", "fit_delta_CBM1.png"),
        ("True_dVBM2", "Pred_dVBM2", r"$\Delta\mathrm{VBM}_2$", "#2ca02c", "fit_delta_VBM2.png"),
        ("True_dCBM2", "Pred_dCBM2", r"$\Delta\mathrm{CBM}_2$", "#ff7f0e", "fit_delta_CBM2.png"),
    ]
    for col_t, col_p, label, color, fname in delta_targets:
        plot_single_fit(
            df[col_t].values,
            df[col_p].values,
            label=label,
            color=color,
            save_path=os.path.join(out_dir, fname),
            lim=(-2.5, 2.5),
            ticks=[-2, -1, 0, 1, 2],
        )

    # 2. 重构 VBM1, VBM2 独立拟合图（x/y 刻度完全一致：[-8, -7, -6, -5, -4, -3]）
    vbm_targets = [
        ("True_VBM1", "Pred_VBM1", r"$\mathrm{VBM}_1$", "#1f77b4", "fit_VBM1.png"),
        ("True_VBM2", "Pred_VBM2", r"$\mathrm{VBM}_2$", "#2ca02c", "fit_VBM2.png"),
    ]
    for col_t, col_p, label, color, fname in vbm_targets:
        plot_single_fit(
            df[col_t].values,
            df[col_p].values,
            label=label,
            color=color,
            save_path=os.path.join(out_dir, fname),
            lim=(-8.5, -3.0),
            ticks=[-8, -7, -6, -5, -4, -3],
        )

    # 3. 重构 CBM1, CBM2 独立拟合图（x/y 刻度完全一致：[-6, -5, -4, -3, -2, -1]）
    cbm_targets = [
        ("True_CBM1", "Pred_CBM1", r"$\mathrm{CBM}_1$", "#d62728", "fit_CBM1.png"),
        ("True_CBM2", "Pred_CBM2", r"$\mathrm{CBM}_2$", "#ff7f0e", "fit_CBM2.png"),
    ]
    for col_t, col_p, label, color, fname in cbm_targets:
        plot_single_fit(
            df[col_t].values,
            df[col_p].values,
            label=label,
            color=color,
            save_path=os.path.join(out_dir, fname),
            lim=(-6.0, -0.5),
            ticks=[-6, -5, -4, -3, -2, -1],
        )