
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import MultipleLocator

# ==========================================
# 1. 全局绘图设置
# ==========================================

mpl.rcParams["font.family"] = "Times New Roman"
mpl.rcParams["font.weight"] = "bold"
mpl.rcParams["mathtext.fontset"] = "stix"
mpl.rcParams["axes.unicode_minus"] = False


# ==========================================
# 2. 文件路径
# ==========================================

csv_file = r"/CGNN_Model/vbm_cbm_fitting_plot.csv"

out_dir = os.path.dirname(csv_file)

os.makedirs(out_dir, exist_ok=True)


# ==========================================
# 3. 计算评价指标
# ==========================================

def calc_stats(pred, true):

    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)

    ss_res = np.sum((true - pred) ** 2)
    ss_tot = np.sum((true - np.mean(true)) ** 2)

    r2 = 1.0 - ss_res / (ss_tot + 1e-10)

    rmse = np.sqrt(np.mean((true - pred) ** 2))

    mae = np.mean(np.abs(true - pred))

    return r2, rmse, mae


# ==========================================
# 4. 拟合图绘制函数
# ==========================================

def plot_single_fit(
    y_true,
    y_pred,
    label,
    color,
    save_path,
    lim,
    ticks,
    title
):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    # 排除无效数据
    valid = np.isfinite(y_true) & np.isfinite(y_pred)

    y_true = y_true[valid]
    y_pred = y_pred[valid]

    if len(y_true) == 0:
        print(f"[跳过] {title} 没有有效数据")
        return None

    # 计算指标
    r2, rmse, mae = calc_stats(y_pred, y_true)

    vmin, vmax = lim

    # 创建画布
    fig, ax = plt.subplots(
        figsize=(12, 10),
        dpi=300,
        facecolor="white"
    )

    title_font = {
        "family": "Times New Roman",
        "weight": "bold",
        "size": 40
    }

    ax.set_facecolor("white")

    # 散点
    ax.scatter(
        y_true,
        y_pred,
        s=90,
        alpha=0.75,
        color=color,
        edgecolors="white",
        linewidths=0.6,
        zorder=3
    )

    # Ideal line
    ax.plot(
        [vmin, vmax],
        [vmin, vmax],
        linestyle="--",
        color="black",
        linewidth=2.5,
        zorder=4
    )

    # ======================================
    # X、Y轴刻度和范围
    # 先设置刻度，再固定坐标范围
    # ======================================

    ax.set_xticks(ticks)
    ax.set_yticks(ticks)

    ax.set_xlim(left=vmin, right=vmax)
    ax.set_ylim(bottom=vmin, top=vmax)

    ax.set_aspect("equal", adjustable="box")

    # 打印实际坐标范围，方便核查
    print(
        f"{title} 实际坐标范围："
        f"X={ax.get_xlim()}, Y={ax.get_ylim()}"
    )

    # 坐标轴边框
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(3)

    # 刻度设置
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
        pad=10
    )

    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_family("Times New Roman")
        tick_label.set_weight("bold")

    # 坐标轴标题
    ax.set_xlabel(
        f"Calculated {label} (eV)",
        fontdict=title_font
    )

    ax.set_ylabel(
        f"Predicted {label} (eV)",
        fontdict=title_font
    )

    # 图标题
    ax.set_title(
        title,
        fontsize=40,
        fontweight="bold",
        family="Times New Roman",
        pad=15
    )

    # 评价指标保留三位小数
    ax.text(
        0.05,
        0.95,
        f"$R^2$ = {r2:.3f}\n"
        f"RMSE = {rmse:.3f} eV\n"
        f"MAE = {mae:.3f} eV",
        transform=ax.transAxes,
        fontsize=32,
        fontweight="bold",
        family="Times New Roman",
        verticalalignment="top"
    )

    ax.grid(False)

    plt.tight_layout()

    # 保存图片
    plt.savefig(
        save_path,
        dpi=600,
        facecolor="white",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"已生成：{os.path.basename(save_path)} | "
        f"N={len(y_true)} | "
        f"R2={r2:.3f} | "
        f"RMSE={rmse:.3f} eV | "
        f"MAE={mae:.3f} eV"
    )

    return {
        "Figure": title,
        "N": len(y_true),
        "R2": r2,
        "RMSE_eV": rmse,
        "MAE_eV": mae
    }


# ==========================================
# 5. 读取 CSV
# ==========================================

df = pd.read_csv(csv_file, encoding="utf-8-sig")

# 清理列名
df.columns = (
    df.columns.astype(str)
    .str.replace("\ufeff", "", regex=False)
    .str.strip()
)

# 检查数据列
required_columns = [
    "Fold",
    "Sample",
    "Band",
    "Layer",
    "Calculated_eV",
    "Predicted_eV"
]

missing = [
    c for c in required_columns
    if c not in df.columns
]

if missing:
    raise ValueError(
        f"CSV 缺少列：{missing}\n"
        f"实际列名：{df.columns.tolist()}"
    )

# 规范数据格式
df["Band"] = df["Band"].astype(str).str.strip().str.upper()

df["Layer"] = pd.to_numeric(
    df["Layer"],
    errors="coerce"
)

df["Calculated_eV"] = pd.to_numeric(
    df["Calculated_eV"],
    errors="coerce"
)

df["Predicted_eV"] = pd.to_numeric(
    df["Predicted_eV"],
    errors="coerce"
)

df = df.dropna(
    subset=[
        "Band",
        "Layer",
        "Calculated_eV",
        "Predicted_eV"
    ]
)

print("\n========== 数据检查 ==========")
print("总数据量：", len(df))
print("样本数量：", df["Sample"].nunique())
print("Band 分布：")
print(df["Band"].value_counts())
print("Layer 分布：")
print(df["Layer"].value_counts())
print("==============================\n")


# ==========================================
# 6. 绘图参数
# ==========================================

# VBM
VBM_LIM = (-8.75, -3.72)

VBM_TICKS = [
    -8, -7, -6, -5, -4
]

# CBM：-6.75 ~ -0.75 eV
CBM_LIM = (-6.75, -0.75)

CBM_TICKS = [
    -6, -5, -4, -3, -2, -1
]


# 颜色
COLORS = {
    "VBM1": "#1f77b4",
    "VBM2": "#2ca02c",
    "CBM1": "#d62728",
    "CBM2": "#ff7f0e",
    "VBM": "#1f77b4",
    "CBM": "#d62728"
}


# 保存统计指标
metrics_results = []


# ==========================================
# 7. VBM1、VBM2 独立拟合图
# ==========================================

print("\n========== VBM Individual Fitting ==========")

for layer in [1, 2]:

    sub = df[
        (df["Band"] == "VBM") &
        (df["Layer"] == layer)
    ]

    result = plot_single_fit(
        y_true=sub["Calculated_eV"].values,
        y_pred=sub["Predicted_eV"].values,
        label=rf"$\mathrm{{VBM}}_{layer}$",
        color=COLORS[f"VBM{layer}"],
        save_path=os.path.join(
            out_dir,
            f"fit_VBM{layer}.png"
        ),
        lim=VBM_LIM,
        ticks=VBM_TICKS,
        title=f"VBM{layer} Fitting"
    )

    if result is not None:
        result["Group"] = f"VBM{layer}"
        metrics_results.append(result)


# ==========================================
# 8. CBM1、CBM2 独立拟合图
# ==========================================

print("\n========== CBM Individual Fitting ==========")

for layer in [1, 2]:

    sub = df[
        (df["Band"] == "CBM") &
        (df["Layer"] == layer)
    ]

    result = plot_single_fit(
        y_true=sub["Calculated_eV"].values,
        y_pred=sub["Predicted_eV"].values,
        label=rf"$\mathrm{{CBM}}_{layer}$",
        color=COLORS[f"CBM{layer}"],
        save_path=os.path.join(
            out_dir,
            f"fit_CBM{layer}.png"
        ),
        lim=CBM_LIM,
        ticks=CBM_TICKS,
        title=f"CBM{layer} Fitting"
    )

    if result is not None:
        result["Group"] = f"CBM{layer}"
        metrics_results.append(result)


# ==========================================
# 9. VBM 总体拟合图
# 合并 VBM1 + VBM2
# ==========================================

print("\n========== VBM Overall Fitting ==========")

vbm_data = df[
    df["Band"] == "VBM"
]

vbm_true = vbm_data["Calculated_eV"].values

vbm_pred = vbm_data["Predicted_eV"].values

vbm_result = plot_single_fit(
    y_true=vbm_true,
    y_pred=vbm_pred,
    label=r"$\mathrm{VBM}$",
    color=COLORS["VBM"],
    save_path=os.path.join(
        out_dir,
        "Overall_VBM_Fitting.png"
    ),
    lim=VBM_LIM,
    ticks=VBM_TICKS,
    title="VBM Fitting"
)

if vbm_result is not None:
    vbm_result["Group"] = "Overall VBM"
    metrics_results.append(vbm_result)


# ==========================================
# 10. CBM 总体拟合图
# 合并 CBM1 + CBM2
# ==========================================

print("\n========== CBM Overall Fitting ==========")

cbm_data = df[
    df["Band"] == "CBM"
]

cbm_true = cbm_data["Calculated_eV"].values

cbm_pred = cbm_data["Predicted_eV"].values

cbm_result = plot_single_fit(
    y_true=cbm_true,
    y_pred=cbm_pred,
    label=r"$\mathrm{CBM}$",
    color=COLORS["CBM"],
    save_path=os.path.join(
        out_dir,
        "Overall_CBM_Fitting.png"
    ),
    lim=CBM_LIM,
    ticks=CBM_TICKS,
    title="CBM Fitting"
)

if cbm_result is not None:
    cbm_result["Group"] = "Overall CBM"
    metrics_results.append(cbm_result)


# ==========================================
# 11. 导出总体评价指标 CSV
# ==========================================

metrics_df = pd.DataFrame(metrics_results)

metrics_df = metrics_df[
    [
        "Group",
        "N",
        "R2",
        "RMSE_eV",
        "MAE_eV"
    ]
]

metrics_df.to_csv(
    os.path.join(
        out_dir,
        "Overall_Fitting_Metrics.csv"
    ),
    index=False,
    encoding="utf-8-sig",
    float_format="%.6f"
)

print("\n========== 最终评价指标 ==========")

print(
    metrics_df.to_string(
        index=False,
        formatters={
            "R2": "{:.3f}".format,
            "RMSE_eV": "{:.3f}".format,
            "MAE_eV": "{:.3f}".format
        }
    )
)

print("\n======================================")
print("全部 6 张拟合图生成完毕！")
print("统计指标：R2、RMSE、MAE")
print("图中统计值：保留三位小数")
print("图片分辨率：600 DPI")
print("字体：Times New Roman Bold")
print("VBM 坐标范围：-8.75 ~ -3.72 eV")
print("CBM 坐标范围：-6.75 ~ -0.75 eV")
print("CBM 主刻度：-6、-5、-4、-3、-2、-1")
print("X/Y轴范围：完全一致")
print("主刻度间隔：1 eV")
print("======================================")
