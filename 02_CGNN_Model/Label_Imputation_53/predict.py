import os
import re
import warnings
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from pymatgen.core import Structure
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool

warnings.filterwarnings("ignore", category=UserWarning)
torch.backends.cudnn.benchmark = True


# ==========================================
# 1. 距离高斯展开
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


# ==========================================
# 2. 原子节点特征（9 维：[Z, R, CR, X, d, IE1, IE2, IE3, Ea]）
# ==========================================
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
# 3. Excel 读取与 CIF 路径匹配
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


def is_missing_label(value):
    if value is None or pd.isna(value):
        return True
    return str(value).strip() == ""


def load_predict_records(excel_path: str, cif_root_dir: str, folder_offset: int = 210):
    """
    读取待补全数据的 Excel：
    Number=1 -> 对应文件夹编号 211（即 Number + folder_offset）
    """
    df = pd.read_excel(excel_path)
    df.columns = [str(c).strip() for c in df.columns]

    col_num = pick_column(df.columns, ["Number", "No", "ID"])
    col_hj = pick_column(df.columns, ["Heterojunction", "System", "Name"])

    col_pre_vbm1 = pick_column(df.columns, ["PreVBM1", "Pre_VBM1"])
    col_pre_cbm1 = pick_column(df.columns, ["PreCBM1", "Pre_CBM1"])
    col_eg1 = pick_column(df.columns, ["Eg1", "Gap1"])
    col_wf1 = pick_column(df.columns, ["Wf1", "WF1"])

    col_pre_vbm2 = pick_column(df.columns, ["PreVBM2", "Pre_VBM2"])
    col_pre_cbm2 = pick_column(df.columns, ["PreCBM2", "Pre_CBM2"])
    col_eg2 = pick_column(df.columns, ["Eg2", "Gap2"])
    col_wf2 = pick_column(df.columns, ["Wf2", "WF2", "Wf1.1", "WF1.1"])

    col_post_vbm1 = pick_column(df.columns, ["AfterVBM1", "AfteVBM1", "After_VBM1"])
    col_post_cbm1 = pick_column(df.columns, ["AfterCBM1", "AfteCBM1", "After_CBM1"])
    col_post_vbm2 = pick_column(df.columns, ["AfterVBM2", "AfteVBM2", "After_VBM2"])
    col_post_cbm2 = pick_column(df.columns, ["AfterCBM2", "AfteCBM2", "After_CBM2"])

    records = []
    for idx, row in df.iterrows():
        if pd.isna(row[col_num]) and pd.isna(row[col_hj]):
            continue

        num_val = int(safe_float(row[col_num], idx + 1))
        folder_num = num_val + folder_offset
        hj_name = str(row[col_hj]).strip()

        pre_vals = [
            row[col_pre_vbm1], row[col_pre_cbm1], row[col_eg1], row[col_wf1],
            row[col_pre_vbm2], row[col_pre_cbm2], row[col_eg2], row[col_wf2],
        ]
        if any(is_missing_label(v) for v in pre_vals):
            print(f"[跳过] Number {num_val} ({hj_name}) 的 Pre 特征存在空值")
            continue

        cif_path = find_heterojunction_cif(cif_root_dir, folder_num)
        if cif_path is None:
            print(f"[跳过] Number {num_val} -> 文件夹 {folder_num} ({hj_name}) 未找到对应 CIF")
            continue

        pre = [float(v) for v in pre_vals]
        post = [
            None if is_missing_label(row[col_post_vbm1]) else float(row[col_post_vbm1]),
            None if is_missing_label(row[col_post_cbm1]) else float(row[col_post_cbm1]),
            None if is_missing_label(row[col_post_vbm2]) else float(row[col_post_vbm2]),
            None if is_missing_label(row[col_post_cbm2]) else float(row[col_post_cbm2]),
        ]

        records.append({
            "number": num_val,
            "folder_num": folder_num,
            "heterojunction": hj_name,
            "cif_path": cif_path,
            "pre": pre,
            "post": post,
        })

    return records


# ==========================================
# 4. 稳健构图逻辑
# ==========================================
def calculate_interlayer_distance(structure: Structure) -> float:
    coords = structure.cart_coords
    z_coords = np.sort(coords[:, 2])
    z_diff = np.diff(z_coords)
    if len(z_diff) > 1:
        return float(np.max(z_diff))
    return 0.0


def get_physics_graph(cif_path, pre_features):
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

        y_base = torch.tensor(
            [pre_features[0], pre_features[1], pre_features[4], pre_features[5]],
            dtype=torch.float,
        )

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, u=u)
        data.y_base = y_base.unsqueeze(0)
        data.cif_name = os.path.basename(cif_path)
        return data

    except Exception as e:
        print(f"构图失败 ({os.path.basename(cif_path)}): {e}")
        return None


# ==========================================
# 5. GAT 网络架构（与训练代码完全一致）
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

        if not hasattr(data, "batch") or data.batch is None:
            data.batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        g_pool = global_mean_pool(x, data.batch) + global_max_pool(x, data.batch)
        u_feat = self.global_mlp(data.u)

        return self.fusion(torch.cat([g_pool, u_feat], dim=1))


# ==========================================
# 6. 模型加载与训练归一化参数恢复
# ==========================================
def load_model_weights(model, model_path, device):
    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    return model


def get_y_norm_params(train_cache_file: str, train_excel_path: str):
    """优先从训练缓存读取 y_mean 和 y_std；若无缓存则直接从训练 Excel 计算"""
    if os.path.exists(train_cache_file):
        print(f"从训练缓存 {train_cache_file} 快速恢复 y_mean 和 y_std...")
        dataset = torch.load(train_cache_file, weights_only=False)
        y_train = torch.cat([d.y for d in dataset], dim=0)
        return y_train.mean(0), y_train.std(0) + 1e-7

    print(f"未找到缓存，正在从 {train_excel_path} 计算 y_mean 和 y_std...")
    df = pd.read_excel(train_excel_path)
    df.columns = [str(c).strip() for c in df.columns]

    c_pre = [
        pick_column(df.columns, ["PreVBM1", "Pre_VBM1"]),
        pick_column(df.columns, ["PreCBM1", "Pre_CBM1"]),
        pick_column(df.columns, ["PreVBM2", "Pre_VBM2"]),
        pick_column(df.columns, ["PreCBM2", "Pre_CBM2"]),
    ]
    c_post = [
        pick_column(df.columns, ["AfterVBM1", "AfteVBM1", "After_VBM1"]),
        pick_column(df.columns, ["AfterCBM1", "AfteCBM1", "After_CBM1"]),
        pick_column(df.columns, ["AfterVBM2", "AfteVBM2", "After_VBM2"]),
        pick_column(df.columns, ["AfterCBM2", "AfteCBM2", "After_CBM2"]),
    ]

    deltas = []
    for _, row in df.iterrows():
        if any(is_missing_label(row[c]) for c in c_pre + c_post):
            continue
        pre_4 = np.array([float(row[c]) for c in c_pre])
        post_4 = np.array([float(row[c]) for c in c_post])
        deltas.append(post_4 - pre_4)

    y_train = torch.tensor(np.array(deltas), dtype=torch.float)
    return y_train.mean(0), y_train.std(0) + 1e-7


# ==========================================
# 7. Main: 加载模型并补全缺失标签
# ==========================================
def main():
    torch.manual_seed(42)

    # 1. 路径配置（请将 PREDICT_EXCEL_PATH 改为你的待补全 Excel 实际文件名）
    CIF_DIR = r"F:\daywork-------------------------------\-----------------------------------\ML\调研结构文件"
    TRAIN_EXCEL_PATH = r"F:\daywork-------------------------------\-----------------------------------\ML\完整数据.xlsx"
    PREDICT_EXCEL_PATH = r"缺失数据.xlsx"
    TRAIN_CACHE_FILE =r" F:\pythonproject\model\graph_dataset_cache_excel_orig.ptr"

    # 若使用 5 折中的某个权重，改为对应文件名（如 "best_delta_model_fold1.pth"）
    MODEL_PATH = r"/CGNN_Model\best_delta_model_fold4.pth"

    # 待预测表 Number=1 对应 211 号文件夹，因此偏移量为 210
    FOLDER_OFFSET = 210

    output_csv = "predictions_filled.csv"
    output_xlsx = "predictions_filled.xlsx"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_mean, y_std = get_y_norm_params(TRAIN_CACHE_FILE, TRAIN_EXCEL_PATH)

    model = PhysicsGAT().to(device)
    model = load_model_weights(model, MODEL_PATH, device)
    model.eval()
    print(f"模型 ({MODEL_PATH}) 加载完成，开始读取待补全数据...")

    records = load_predict_records(PREDICT_EXCEL_PATH, CIF_DIR, folder_offset=FOLDER_OFFSET)
    if not records:
        print("未加载到任何待预测样本，请检查 PREDICT_EXCEL_PATH 和 FOLDER_OFFSET。")
        return

    results = []
    with torch.no_grad():
        for rec in records:
            data = get_physics_graph(rec["cif_path"], rec["pre"])
            if data is None:
                print(f"跳过无法构图的文件: {rec['cif_path']}")
                continue

            data.batch = torch.zeros(data.x.size(0), dtype=torch.long)
            data = data.to(device)

            pred_delta = model(data) * y_std.to(device) + y_mean.to(device)
            pred_real = data.y_base.to(device) + pred_delta
            predicted_post = pred_real.cpu().numpy()[0]

            original_post = rec["post"]
            filled_post = []
            for i in range(4):
                if original_post[i] is None:
                    filled_post.append(round(float(predicted_post[i]), 3))
                else:
                    filled_post.append(float(original_post[i]))

            print(f"[{rec['folder_num']}] {rec['heterojunction']} ({os.path.basename(rec['cif_path'])}) -> {filled_post}")

            results.append({
                "Number": rec["number"],
                "Folder_Num": rec["folder_num"],
                "Heterojunction": rec["heterojunction"],
                "CIF_Name": os.path.basename(rec["cif_path"]),
                "PreVBM1": rec["pre"][0],
                "PreCBM1": rec["pre"][1],
                "Eg1": rec["pre"][2],
                "Wf1": rec["pre"][3],
                "PreVBM2": rec["pre"][4],
                "PreCBM2": rec["pre"][5],
                "Eg2": rec["pre"][6],
                "Wf2": rec["pre"][7],
                "Orig_AfterVBM1": original_post[0],
                "Orig_AfterCBM1": original_post[1],
                "Orig_AfterVBM2": original_post[2],
                "Orig_AfterCBM2": original_post[3],
                "Filled_AfterVBM1": filled_post[0],
                "Filled_AfterCBM1": filled_post[1],
                "Filled_AfterVBM2": filled_post[2],
                "Filled_AfterCBM2": filled_post[3],
                "Pred_AfterVBM1": round(float(predicted_post[0]), 3),
                "Pred_AfterCBM1": round(float(predicted_post[1]), 3),
                "Pred_AfterVBM2": round(float(predicted_post[2]), 3),
                "Pred_AfterCBM2": round(float(predicted_post[3]), 3),
            })

    df_out = pd.DataFrame(results)
    df_out.to_csv(output_csv, index=False, encoding="utf-8-sig")
    df_out.to_excel(output_xlsx, index=False)
    print(f"\n补全完成！共处理 {len(results)} 条数据，已保存至 '{output_csv}' 和 '{output_xlsx}'。")


if __name__ == "__main__":
    main()