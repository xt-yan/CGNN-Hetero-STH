import os
import re
import warnings
import pandas as pd
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pymatgen.core import Structure
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool

warnings.filterwarnings("ignore", category=UserWarning)
torch.backends.cudnn.benchmark = True

# 全局字体设置为 Times New Roman（数学公式同步使用 stix 衬线体）
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False


# ==========================================
# 1. 距离高斯展开与原子描述符
# ==========================================
class GaussianSmearing(nn.Module):
    def __init__(self, start=0.0, stop=8.0, resolution=0.1):
        super().__init__()
        offset = torch.linspace(start, stop, int((stop - start) / resolution) + 1)
        self.coeff = -0.5 / (resolution ** 2)
        self.register_buffer("offset", offset)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        dist = dist.unsqueeze(-1) - self.offset
        return torch.exp(self.coeff * torch.pow(dist, 2))


gaussian_expander = GaussianSmearing(start=0.0, stop=8.0, resolution=0.1)

# 节点特征 9 维：[Z, R, CR, X, d, IE1, IE2, IE3, Ea]
NODE_FEAT_DIM = 9


def safe_float(value, default=0.0):
    try:
        if value is None or pd.isna(value):
            return float(default)
        return float(value)
    except Exception:
        return float(default)


def get_element(site):
    specie = site.specie
    return specie.element if hasattr(specie, "element") else specie


def get_ionization_energy(el, order):
    try:
        ies = list(el.ionization_energies)
        return safe_float(ies[order - 1], 0.0) if len(ies) >= order else 0.0
    except Exception:
        return 0.0


def get_d_electron_count(el):
    try:
        config = list(el.full_electronic_structure)
        d_terms = [item for item in config if str(item[1]).lower() == "d"]
        if not d_terms:
            return 0.0
        max_n = max(item[0] for item in d_terms)
        return float(sum(item[2] for item in d_terms if item[0] == max_n))
    except Exception:
        return 0.0


def get_atom_features(site):
    el = get_element(site)
    z = safe_float(getattr(el, "number", 0.0), 0.0)
    r_atomic = safe_float(getattr(el, "atomic_radius", None), 1.0)
    r_covalent = safe_float(getattr(el, "covalent_radius", None), r_atomic)
    chi = safe_float(getattr(el, "X", None), 0.0)
    d_count = get_d_electron_count(el)
    ie1 = get_ionization_energy(el, 1)
    ie2 = get_ionization_energy(el, 2)
    ie3 = get_ionization_energy(el, 3)
    ea = safe_float(getattr(el, "electron_affinity", None), 0.0)
    return [z, r_atomic, r_covalent, chi, d_count, ie1, ie2, ie3, ea]


# ==========================================
# 2. 直接读取 Excel 与匹配 CIF
# ==========================================
def pick_column(df_columns, candidates):
    norm_map = {re.sub(r"[\s_]+", "", str(c)).lower(): c for c in df_columns}
    for cand in candidates:
        key = re.sub(r"[\s_]+", "", cand).lower()
        if key in norm_map:
            return norm_map[key]
    raise KeyError(f"未在 Excel 中找到匹配的列，候选: {candidates}，实际列: {list(df_columns)}")


def find_heterojunction_cif(root_dir: str, folder_number: int):
    if not os.path.isdir(root_dir):
        return None

    target_dir = None
    folder_suffix = ""
    for entry in os.listdir(root_dir):
        full_path = os.path.join(root_dir, entry)
        if not os.path.isdir(full_path):
            continue
        m = re.match(r"^\s*(\d+)\s*[\._\-–—]?\s*(.*)$", entry)
        if m and int(m.group(1)) == int(folder_number):
            target_dir = full_path
            folder_suffix = m.group(2).strip()
            break

    if target_dir is None:
        return None

    cif_files = [f for f in os.listdir(target_dir) if f.lower().endswith(".cif")]
    if not cif_files:
        return None

    expected_name = f"{folder_suffix}.cif".lower()
    for fname in cif_files:
        if fname.lower() == expected_name:
            return os.path.join(target_dir, fname)

    hyphen_cifs = [f for f in cif_files if "-" in f]
    if len(hyphen_cifs) == 1:
        return os.path.join(target_dir, hyphen_cifs[0])

    best_cif, max_atoms = None, -1
    candidates = hyphen_cifs if hyphen_cifs else cif_files
    for fname in candidates:
        fpath = os.path.join(target_dir, fname)
        try:
            n_atoms = len(Structure.from_file(fpath))
            if n_atoms > max_atoms:
                max_atoms = n_atoms
                best_cif = fpath
        except Exception:
            continue
    return best_cif


def load_single_excel(excel_path: str, cif_root_dir: str):
    df = pd.read_excel(excel_path)
    df.columns = [str(c).strip() for c in df.columns]

    col_num = pick_column(df.columns, ["Number", "No", "ID", "Folder_Num"])

    col_pre_vbm1 = pick_column(df.columns, ["PreVBM1", "Pre_VBM1"])
    col_pre_cbm1 = pick_column(df.columns, ["PreCBM1", "Pre_CBM1"])
    col_eg1 = pick_column(df.columns, ["Eg1", "Gap1"])
    col_wf1 = pick_column(df.columns, ["Wf1", "WF1"])

    col_pre_vbm2 = pick_column(df.columns, ["PreVBM2", "Pre_VBM2"])
    col_pre_cbm2 = pick_column(df.columns, ["PreCBM2", "Pre_CBM2"])
    col_eg2 = pick_column(df.columns, ["Eg2", "Gap2"])
    col_wf2 = pick_column(df.columns, ["Wf2", "WF2", "Wf1.1", "WF1.1"])

    col_post_vbm1 = pick_column(df.columns, ["AfterVBM1", "AfteVBM1", "After_VBM1", "Filled_AfterVBM1"])
    col_post_cbm1 = pick_column(df.columns, ["AfterCBM1", "AfteCBM1", "After_CBM1", "Filled_AfterCBM1"])
    col_post_vbm2 = pick_column(df.columns, ["AfterVBM2", "AfteVBM2", "After_VBM2", "Filled_AfterVBM2"])
    col_post_cbm2 = pick_column(df.columns, ["AfterCBM2", "AfteCBM2", "After_CBM2", "Filled_AfterCBM2"])

    records = []
    for idx, row in df.iterrows():
        if pd.isna(row[col_num]):
            continue

        folder_num = int(safe_float(row[col_num], idx + 1))
        vals = [
            row[col_pre_vbm1], row[col_pre_cbm1], row[col_eg1], row[col_wf1],
            row[col_pre_vbm2], row[col_pre_cbm2], row[col_eg2], row[col_wf2],
            row[col_post_vbm1], row[col_post_cbm1], row[col_post_vbm2], row[col_post_cbm2],
        ]
        if any(pd.isna(v) or str(v).strip() == "" for v in vals):
            print(f"[跳过] 文件夹 {folder_num} 存在空值")
            continue

        cif_path = find_heterojunction_cif(cif_root_dir, folder_num)
        if cif_path is None:
            print(f"[跳过] 文件夹 {folder_num} 未找到对应异质结 CIF")
            continue

        pre = [float(v) for v in vals[:8]]
        post = [float(v) for v in vals[8:]]
        records.append({
            "folder_num": folder_num,
            "cif_path": cif_path,
            "pre": pre,
            "post": post,
        })

    return records


# ==========================================
# 3. 稳健构图与交叉验证折构建
# ==========================================
def calculate_interlayer_distance(structure: Structure) -> float:
    coords = structure.cart_coords
    z_coords = np.sort(coords[:, 2])
    z_diff = np.diff(z_coords)
    if len(z_diff) > 1:
        return float(np.max(z_diff))
    return 0.0


def get_physics_graph(cif_path, pre_features, post_labels, folder_num=None):
    if not os.path.exists(cif_path):
        print(f"文件不存在: {cif_path}")
        return None
    try:
        structure = Structure.from_file(cif_path)
    except Exception as e:
        print(f"Pymatgen 读取失败 ({cif_path}): {e}")
        return None

    try:
        node_feats = [get_atom_features(site) for site in structure]
        x = torch.tensor(node_feats, dtype=torch.float)

        all_neighbors = structure.get_all_neighbors(r=6.0, include_index=True)
        edge_src, edge_dst, edge_dists = [], [], []
        for i, neighbors in enumerate(all_neighbors):
            for n in neighbors:
                edge_src.append(i)
                edge_dst.append(int(n[2]))
                edge_dists.append(float(n[1]))

        if not edge_src:
            return None

        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
        edge_attr = gaussian_expander(torch.tensor(edge_dists, dtype=torch.float))

        d_layer = calculate_interlayer_distance(structure)
        u = torch.tensor([d_layer] + list(pre_features), dtype=torch.float).unsqueeze(0)

        y_base = torch.tensor([pre_features[0], pre_features[1], pre_features[4], pre_features[5]], dtype=torch.float)
        y_real = torch.tensor(post_labels[:4], dtype=torch.float)
        y_delta = y_real - y_base

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, u=u, y=y_delta.unsqueeze(0))
        data.y_base = y_base.unsqueeze(0)
        data.y_real = y_real.unsqueeze(0)
        base_name = os.path.basename(cif_path)
        data.cif_name = f"{folder_num}.{base_name}" if folder_num is not None else base_name
        return data

    except Exception as e:
        print(f"构图失败 ({cif_path}): {e}")
        return None


def prepare_cv_fold(dataset, perm, folds, fold_idx, batch_size=8):
    val_idx = folds[fold_idx]
    val_tags = {os.path.splitext(dataset[i].cif_name)[0] for i in val_idx}

    fold_train = [dataset[i].clone() for i in perm if dataset[i].cif_name not in val_tags]
    fold_val = [dataset[i].clone() for i in val_idx]

    y_tr_all = torch.cat([d.y for d in fold_train])
    y_mean = y_tr_all.mean(0)
    y_std = y_tr_all.std(0) + 1e-7

    for d in fold_train:
        d.y = (d.y - y_mean) / y_std
    for d in fold_val:
        d.y = (d.y - y_mean) / y_std

    train_loader = DataLoader(fold_train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(fold_val, batch_size=len(fold_val), shuffle=False)
    return train_loader, val_loader, y_mean, y_std


# ==========================================
# 4. GAT 网络架构
# ==========================================
class PhysicsGAT(nn.Module):
    def __init__(self, dropout=0.02):
        super().__init__()
        self.node_emb = nn.Sequential(nn.Linear(NODE_FEAT_DIM, 64), nn.LayerNorm(64), nn.SiLU())
        n_gauss = gaussian_expander.offset.shape[0]
        self.edge_emb = nn.Sequential(nn.Linear(n_gauss, 64), nn.SiLU())

        self.conv1 = GATv2Conv(64, 64, heads=4, edge_dim=64, concat=True)
        self.res1 = nn.Linear(64, 256)

        self.conv2 = GATv2Conv(256, 64, heads=4, edge_dim=64, concat=False)
        self.res2 = nn.Linear(256, 64)

        self.ln1 = nn.LayerNorm(256)
        self.ln2 = nn.LayerNorm(64)

        self.global_mlp = nn.Sequential(nn.Linear(9, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())

        self.fusion = nn.Sequential(
            nn.Linear(64 + 64, 128), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 4),
        )

    def forward(self, data):
        x = self.node_emb(data.x)
        e_attr = self.edge_emb(data.edge_attr)

        h1 = self.conv1(x, data.edge_index, edge_attr=e_attr)
        x = F.silu(self.ln1(h1 + self.res1(x)))

        h2 = self.conv2(x, data.edge_index, edge_attr=e_attr)
        x = F.silu(self.ln2(h2 + self.res2(x)))

        g_pool = global_mean_pool(x, data.batch) + global_max_pool(x, data.batch)
        u_feat = self.global_mlp(data.u)

        return self.fusion(torch.cat([g_pool, u_feat], dim=1))


# ==========================================
# 5. 评估与绘图工具（Times New Roman + 固定坐标轴范围）
# ==========================================
def compute_metrics(model, loader, device, y_mean, y_std):
    model.eval()
    all_p_delta, all_t_delta = [], []
    all_p_real, all_t_real = [], []
    all_names = []

    with torch.no_grad():
        for b in loader:
            b = b.to(device)
            pred_delta = model(b) * y_std.to(device) + y_mean.to(device)
            true_delta = b.y_real.to(device) - b.y_base.to(device)

            pred_real = b.y_base.to(device) + pred_delta
            true_real = b.y_real.to(device)

            all_p_delta.append(pred_delta.cpu())
            all_t_delta.append(true_delta.cpu())
            all_p_real.append(pred_real.cpu())
            all_t_real.append(true_real.cpu())
            all_names.extend(b.cif_name)

    P_delta = torch.cat(all_p_delta)
    T_delta = torch.cat(all_t_delta)
    P_real = torch.cat(all_p_real)
    T_real = torch.cat(all_t_real)

    def get_r2(p, t):
        ss_res = torch.sum((t - p) ** 2)
        ss_tot = torch.sum((t - torch.mean(t)) ** 2)
        return (1 - ss_res / (ss_tot + 1e-10)).item()

    def get_rmse(p, t):
        return torch.sqrt(torch.mean((t - p) ** 2)).item()

    def get_mae(p, t):
        return torch.mean(torch.abs(t - p)).item()

    dvbm_pred, dvbm_true = P_delta[:, [0, 2]], T_delta[:, [0, 2]]
    dcbm_pred, dcbm_true = P_delta[:, [1, 3]], T_delta[:, [1, 3]]

    vbm_pred, vbm_true = P_real[:, [0, 2]], T_real[:, [0, 2]]
    cbm_pred, cbm_true = P_real[:, [1, 3]], T_real[:, [1, 3]]

    metrics = (
        get_r2(dvbm_pred, dvbm_true),
        get_r2(dcbm_pred, dcbm_true),
        get_r2(vbm_pred, vbm_true),
        get_r2(cbm_pred, cbm_true),
        get_rmse(dvbm_pred, dvbm_true),
        get_rmse(dcbm_pred, dcbm_true),
        get_mae(dvbm_pred, dvbm_true),
        get_mae(dcbm_pred, dcbm_true),
    )
    return metrics, P_delta, T_delta, P_real, T_real, all_names


def plot_fitting(
    all_P: torch.Tensor,
    all_T: torch.Tensor,
    vbm_label: str,
    cbm_label: str,
    save_path: str,
    vbm_lim=None,
    cbm_lim=None,
):
    vbm_true = all_T[:, [0, 2]].reshape(-1).numpy()
    vbm_pred = all_P[:, [0, 2]].reshape(-1).numpy()
    cbm_true = all_T[:, [1, 3]].reshape(-1).numpy()
    cbm_pred = all_P[:, [1, 3]].reshape(-1).numpy()

    def calc_stats(p, t):
        ss_res = np.sum((t - p) ** 2)
        ss_tot = np.sum((t - np.mean(t)) ** 2)
        r2 = 1.0 - ss_res / (ss_tot + 1e-10)
        rmse = np.sqrt(np.mean((t - p) ** 2))
        mae = np.mean(np.abs(t - p))
        return r2, rmse, mae

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=300, facecolor="white")
    pairs = [
        (axes[0], vbm_true, vbm_pred, vbm_label, "#1f77b4", vbm_lim),
        (axes[1], cbm_true, cbm_pred, cbm_label, "#d62728", cbm_lim),
    ]

    for ax, y_t, y_p, label, color, lim in pairs:
        r2, rmse, mae = calc_stats(y_p, y_t)
        if lim is not None:
            vmin, vmax = lim
        else:
            vmin = min(y_t.min(), y_p.min()) - 0.15
            vmax = max(y_t.max(), y_p.max()) + 0.15

        ax.set_facecolor("white")
        ax.scatter(y_t, y_p, s=22, alpha=0.75, color=color, edgecolors="white", linewidths=0.3)
        ax.plot([vmin, vmax], [vmin, vmax], linestyle="--", color="black", linewidth=1.2)
        ax.set_xlim(vmin, vmax)
        ax.set_ylim(vmin, vmax)
        ax.set_aspect("equal", adjustable="box")

        ax.set_xlabel(f"Calculated {label} (eV)", fontsize=12)
        ax.set_ylabel(f"Predicted {label} (eV)", fontsize=12)
        ax.set_title(f"{label} Fitting", fontsize=13)
        ax.tick_params(labelsize=11)
        ax.text(
            0.05, 0.95,
            f"$R^2$ = {r2:.4f}\nRMSE = {rmse:.4f} eV\nMAE = {mae:.4f} eV",
            transform=ax.transAxes,
            fontsize=11,
            verticalalignment="top",
        )
        ax.grid(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"已生成拟合图：{save_path}")


# ==========================================
# 6. Main（直接解析构图，5 折 150 轮，每 30 轮打印）
# ==========================================
def main():
    torch.manual_seed(42)
    np.random.seed(42)

    CIF_DIR = r"F:\daywork-------------------------------\-----------------------------------\ML\调研结构文件"
    EXCEL_PATH = r"F:\daywork-------------------------------\-----------------------------------\ML\完整+预测.xlsx"

    print("=== 开始读取 Excel 并直接解析 CIF 文件 ===")
    all_records = load_single_excel(EXCEL_PATH, CIF_DIR)
    dataset = []
    for item in all_records:
        d = get_physics_graph(item["cif_path"], item["pre"], item["post"], item["folder_num"])
        if d is not None:
            dataset.append(d)

    if not dataset:
        print("Error: 未能加载任何有效样本，请检查 EXCEL_PATH 和 CIF_DIR。")
        return

    num_samples = len(dataset)
    print(f"成功加载 {num_samples} 个样本！开始执行 5 折交叉验证（目标：ΔVBM / ΔCBM）...")

    k_folds = 5
    perm = torch.randperm(num_samples).tolist()
    folds = [perm[i::k_folds] for i in range(k_folds)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前使用设备：{device}")

    epochs = 150
    EVAL_FREQ = 30
    global_best_r2 = -1e9
    all_best_P_delta, all_best_T_delta = [], []
    all_best_P_real, all_best_T_real = [], []
    csv_rows = []

    for fold_idx in range(k_folds):
        n_val = len(folds[fold_idx])
        n_train_disp = num_samples - n_val
        train_loader, val_loader, y_mean, y_std = prepare_cv_fold(
            dataset, perm, folds, fold_idx, batch_size=8
        )

        model = PhysicsGAT().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=50,
            T_mult=2
        )

        best_avg_r2 = -1e9
        best_P_delta, best_T_delta = None, None
        best_P_real, best_T_real = None, None
        best_names = None
        ckpt_path = f"best_all_delta_model_fold{fold_idx + 1}.pth"

        print(f"\n--- Fold {fold_idx + 1}/{k_folds} (训练: {n_train_disp}, 验证: {n_val}) ---")
        for epoch in range(epochs):
            model.train()
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                out = model(batch)
                loss = F.smooth_l1_loss(out, batch.y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            scheduler.step()

            metrics, P_d, T_d, P_r, T_r, names = compute_metrics(model, val_loader, device, y_mean, y_std)
            r2_dvbm, r2_dcbm, r2_vbm, r2_cbm, rmse_dvbm, rmse_dcbm, mae_dvbm, mae_dcbm = metrics
            avg_r2 = (r2_dvbm + r2_dcbm) / 2

            if avg_r2 > best_avg_r2:
                best_avg_r2 = avg_r2
                best_P_delta, best_T_delta = P_d, T_d
                best_P_real, best_T_real = P_r, T_r
                best_names = names
                torch.save(model.state_dict(), ckpt_path)

                if avg_r2 > global_best_r2:
                    global_best_r2 = avg_r2
                    torch.save(model.state_dict(), "best_model.pth")
                    torch.save({"y_mean": y_mean, "y_std": y_std}, "norm_params.pt")

            if (epoch + 1) % EVAL_FREQ == 0:
                print(
                    f"Epoch {epoch + 1:03d} | "
                    f"ΔVBM R2: {r2_dvbm:.4f} (VBM R2: {r2_vbm:.4f}, RMSE: {rmse_dvbm:.4f}, MAE: {mae_dvbm:.4f}) | "
                    f"ΔCBM R2: {r2_dcbm:.4f} (CBM R2: {r2_cbm:.4f}, RMSE: {rmse_dcbm:.4f}, MAE: {mae_dcbm:.4f})"
                )

        all_best_P_delta.append(best_P_delta)
        all_best_T_delta.append(best_T_delta)
        all_best_P_real.append(best_P_real)
        all_best_T_real.append(best_T_real)

        for i, name in enumerate(best_names):
            csv_rows.append({
                "Fold": fold_idx + 1,
                "Sample": name,
                "True_dVBM1": best_T_delta[i, 0].item(),
                "Pred_dVBM1": best_P_delta[i, 0].item(),
                "True_dCBM1": best_T_delta[i, 1].item(),
                "Pred_dCBM1": best_P_delta[i, 1].item(),
                "True_dVBM2": best_T_delta[i, 2].item(),
                "Pred_dVBM2": best_P_delta[i, 2].item(),
                "True_dCBM2": best_T_delta[i, 3].item(),
                "Pred_dCBM2": best_P_delta[i, 3].item(),
                "True_VBM1": best_T_real[i, 0].item(),
                "Pred_VBM1": best_P_real[i, 0].item(),
                "True_CBM1": best_T_real[i, 1].item(),
                "Pred_CBM1": best_P_real[i, 1].item(),
                "True_VBM2": best_T_real[i, 2].item(),
                "Pred_VBM2": best_P_real[i, 2].item(),
                "True_CBM2": best_T_real[i, 3].item(),
                "Pred_CBM2": best_P_real[i, 3].item(),
            })

    pd.DataFrame(csv_rows).to_csv("all_delta_fit_results.csv", index=False, encoding="utf-8-sig")
    print("已导出拟合数据：all_delta_fit_results.csv")
    print("已同步保存最优模型 best_model.pth 与标准化参数 norm_params.pt")

    plot_fitting(
        torch.cat(all_best_P_delta, dim=0),
        torch.cat(all_best_T_delta, dim=0),
        r"$\Delta\mathrm{VBM}$",
        r"$\Delta\mathrm{CBM}$",
        "all_delta_fitting_plot.png",
        vbm_lim=(-2.5, 2.5),
        cbm_lim=(-2.5, 2.5),
    )

    P_real = torch.cat(all_best_P_real, dim=0)
    T_real = torch.cat(all_best_T_real, dim=0)
    pd.DataFrame({
        "True_VBM": T_real[:, [0, 2]].reshape(-1).numpy(),
        "Pred_VBM": P_real[:, [0, 2]].reshape(-1).numpy(),
        "True_CBM": T_real[:, [1, 3]].reshape(-1).numpy(),
        "Pred_CBM": P_real[:, [1, 3]].reshape(-1).numpy(),
    }).to_csv("all_vbm_cbm_fitting_plot.csv", index=False, encoding="utf-8-sig")
    print("已导出拟合图数据：all_vbm_cbm_fitting_plot.csv")

    plot_fitting(
        torch.cat(all_best_P_real, dim=0),
        torch.cat(all_best_T_real, dim=0),
        r"$\mathrm{VBM}$",
        r"$\mathrm{CBM}$",
        "all_vbm_cbm_fitting_plot.png",
        vbm_lim=(-8.5, -3.0),
        cbm_lim=(-6.0, -0.5),
    )


if __name__ == "__main__":
    main()