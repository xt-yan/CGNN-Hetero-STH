import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl

# ==========================================================
# 1. Global plotting settings (keep original style)
# ==========================================================
mpl.rcParams["font.family"] = "Times New Roman"
mpl.rcParams["font.weight"] = "bold"
mpl.rcParams["mathtext.fontset"] = "stix"
mpl.rcParams["axes.unicode_minus"] = False

# ==========================================================
# 2. CSV path: put the CSV in the same folder as this script
# ==========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(BASE_DIR, r"F:\pythonproject\CGNN_Model\final CGNN_Model\all_vbm_cbm_fitting_plot.csv")
OUT_DIR = BASE_DIR
os.makedirs(OUT_DIR, exist_ok=True)

if not os.path.isfile(CSV_FILE):
    raise FileNotFoundError(
        f"Cannot find CSV file:\n{CSV_FILE}\n"
        "Put all_vbm_cbm_fitting_plot(1).csv in the same folder as this script, "
        "or change CSV_FILE to the actual path."
    )

# ==========================================================
# 3. Read actual uploaded CSV format
# Columns: True_VBM, Pred_VBM, True_CBM, Pred_CBM
# ==========================================================
df = pd.read_csv(CSV_FILE, encoding="utf-8-sig")
df.columns = (
    df.columns.astype(str)
    .str.replace("\ufeff", "", regex=False)
    .str.strip()
)

required_columns = ["True_VBM", "Pred_VBM", "True_CBM", "Pred_CBM"]
missing = [c for c in required_columns if c not in df.columns]
if missing:
    raise ValueError(
        f"CSV is missing columns: {missing}\n"
        f"Actual columns: {df.columns.tolist()}"
    )

for col in required_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("\n========== CSV data check ==========")
print("CSV:", CSV_FILE)
print("Rows:", len(df))
print("Columns:", df.columns.tolist())
for col in required_columns:
    valid = df[col].dropna()
    if len(valid):
        print(f"{col}: valid={len(valid)}, min={valid.min():.4f}, max={valid.max():.4f}")
    else:
        print(f"{col}: no valid values")
print("====================================\n")

# ==========================================================
# 4. Axis limits and TICKS
# IMPORTANT: tick positions are kept exactly as in your
# original plotting code. X and Y use the same tick list.
# ==========================================================

# VBM range: -8.75 to -3.72 eV
VBM_LIM = (-8.75, -3.72)
VBM_TICKS = [-8, -7, -6, -5, -4]

# CBM range: -6.75 to -0.75 eV
# Keep the original tick positions: -6, -5, -4, -3, -2, -1
# Do NOT add 0 and do NOT replace the tick list.
CBM_LIM = (-6.75, -0.75)
CBM_TICKS = [-6, -5, -4, -3, -2, -1]

# ==========================================================
# 5. Metrics
# ==========================================================
def calc_stats(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]

    if len(y_true) == 0:
        raise ValueError("No valid data for metric calculation.")

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - ss_res / (ss_tot + 1e-10)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae = np.mean(np.abs(y_true - y_pred))
    return r2, rmse, mae, len(y_true)


# ==========================================================
# 6. Plotting function
# ==========================================================
def plot_single_fit(
    y_true, y_pred, label, color, save_path,
    lim, ticks, title
):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]

    if len(y_true) == 0:
        print(f"[SKIP] {title}: no valid data.")
        return None

    r2, rmse, mae, n = calc_stats(y_true, y_pred)
    vmin, vmax = lim

    fig, ax = plt.subplots(
        figsize=(12, 10),
        dpi=300,
        facecolor="white"
    )
    ax.set_facecolor("white")

    title_font = {
        "family": "Times New Roman",
        "weight": "bold",
        "size": 40
    }

    # Scatter points
    ax.scatter(
        y_true, y_pred,
        s=90, alpha=0.75, color=color,
        edgecolors="white", linewidths=0.6,
        zorder=3
    )

    # Ideal line
    ax.plot(
        [vmin, vmax], [vmin, vmax],
        linestyle="--", color="black",
        linewidth=2.5, zorder=4
    )

    # Set the original tick positions on BOTH axes.
    # Then set the exact limits last, so ticks cannot expand the axes.
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlim(left=vmin, right=vmax)
    ax.set_ylim(bottom=vmin, top=vmax)

    ax.set_aspect("equal", adjustable="box")

    # Verify that X and Y limits are exactly as requested
    print(f"\n{title}")
    print("  X-axis limits:", ax.get_xlim())
    print("  Y-axis limits:", ax.get_ylim())
    print("  X-axis ticks:", ax.get_xticks().tolist())
    print("  Y-axis ticks:", ax.get_yticks().tolist())

    # Axis borders
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(3)

    # Keep original tick appearance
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

    # Axis labels
    ax.set_xlabel(
        f"Calculated {label} (eV)",
        fontdict=title_font
    )
    ax.set_ylabel(
        f"Predicted {label} (eV)",
        fontdict=title_font
    )

    ax.set_title(
        title,
        fontsize=40,
        fontweight="bold",
        family="Times New Roman",
        pad=15
    )

    # Metrics: three decimal places
    ax.text(
        0.05, 0.95,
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

    fig.savefig(
        save_path,
        dpi=600,
        facecolor="white",
        bbox_inches="tight"
    )
    plt.close(fig)

    print(
        f"Saved: {save_path}\n"
        f"N={n}, R2={r2:.3f}, "
        f"RMSE={rmse:.3f} eV, MAE={mae:.3f} eV"
    )

    return {
        "Group": title,
        "N": n,
        "R2": r2,
        "RMSE_eV": rmse,
        "MAE_eV": mae
    }


# ==========================================================
# 7. Overall VBM plot
# ==========================================================
metrics_results = []

vbm_data = df[["True_VBM", "Pred_VBM"]].dropna()

vbm_result = plot_single_fit(
    y_true=vbm_data["True_VBM"].values,
    y_pred=vbm_data["Pred_VBM"].values,
    label="VBM",
    color="#1f77b4",
    save_path=os.path.join(OUT_DIR, "all_VBM_Fitting.png"),
    lim=VBM_LIM,
    ticks=VBM_TICKS,
    title="VBM Fitting"
)

if vbm_result is not None:
    metrics_results.append(vbm_result)


# ==========================================================
# 8. Overall CBM plot
# ==========================================================
cbm_data = df[["True_CBM", "Pred_CBM"]].dropna()

cbm_result = plot_single_fit(
    y_true=cbm_data["True_CBM"].values,
    y_pred=cbm_data["Pred_CBM"].values,
    label="CBM",
    color="#d62728",
    save_path=os.path.join(OUT_DIR, "all_CBM_Fitting.png"),
    lim=CBM_LIM,
    ticks=CBM_TICKS,
    title="CBM Fitting"
)

if cbm_result is not None:
    metrics_results.append(cbm_result)


# ==========================================================
# 9. Export metrics CSV
# ==========================================================
metrics_df = pd.DataFrame(metrics_results)
metrics_path = os.path.join(OUT_DIR, "Overall_Fitting_Metrics.csv")

metrics_df.to_csv(
    metrics_path,
    index=False,
    encoding="utf-8-sig",
    float_format="%.6f"
)

print("\n========== Final metrics ==========")
if not metrics_df.empty:
    print(metrics_df.to_string(
        index=False,
        formatters={
            "R2": "{:.3f}".format,
            "RMSE_eV": "{:.3f}".format,
            "MAE_eV": "{:.3f}".format
        }
    ))

print("\n====================================")
print("Both fitting plots have been generated.")
print("Output folder:", OUT_DIR)
print("VBM axis limits: -8.75 to -3.72 eV")
print("VBM ticks (X and Y): -8, -7, -6, -5, -4")
print("CBM axis limits: -6.75 to -0.75 eV")
print("CBM ticks (X and Y): -6, -5, -4, -3, -2, -1")
print("The original X/Y tick positions are preserved.")
print("Image resolution: 600 DPI")
print("====================================")
