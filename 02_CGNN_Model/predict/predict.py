# -*- coding: utf-8 -*-

import os
import warnings
from collections import Counter
from itertools import combinations, permutations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pymatgen.core import Lattice, Structure
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv, global_max_pool, global_mean_pool

warnings.filterwarnings("ignore")


# ============================================================
# 0. 路径与参数设置
# ============================================================

INPUT_EXCEL_PATH          = r"C2DB_HSE06_Data_With_CIF.xlsx"                                    # 单层材料 Excel 路径
SOURCE_CIF_DIR            = r"F:\pythonproject\yxt\heterojunction\cif\cif_files"                # 单层 CIF 文件夹路径
MODEL_PATH                = r"best_model.pth"                                                   # 训练好的模型权重路径
NORM_PATH                 = r"norm_params.pt"                                                   # 标准化参数文件路径

OUTPUT_EXCEL_PATH         = r"C:\Users\xingtaoyan\Desktop\Current_Hetero_BandEdge_Predictions.xlsx"  # 预测结果输出 Excel
OUTPUT_CIF_DIR            = r"C:\Users\xingtaoyan\Desktop\Generated_Current_Hetero_CIFs"             # 异质结 CIF 输出目录

SAVE_CIF                  = True         # 是否保存生成的异质结 CIF 文件
ORDERED_PAIRS             = False        # False: 无序组合 C(60,2)=1770 种；True: 有序排列 P(60,2)=3540 种
FILTER_BY_MISMATCH        = False        # False: 不丢弃超阈值组合，确保完整生成 1770 种；True: 仅保留 <= MAX_MISMATCH 的组合
MAX_MISMATCH              = 0.05         # 晶格失配参考阈值（0.05 表示 5%），用于标记 Mismatch_Pass 或过滤
MAX_SUPERCELL_ATOMS       = 90           # 异质结超胞最大原子数上限（防止扩胞过大，若 1x1 本身超限会自动放行）

XY_ALIGN_MODE             = "AA"         # 层间面内对齐方式: "AA" (高对称位直接对齐) | "AB" (高对称错位对齐) | "min_clash" (高对称最小界面排斥)
LATTICE_MODE              = "average"    # "average": 两层取平均晶格；"strain_top": 顶层匹配底层晶格
INTERLAYER_DISTANCE       = 3.2          # 初始层间距 (Å)
VACUUM_THICKNESS          = 20.0         # 真空层厚度 (Å)

NEIGHBOR_CUTOFF           = 6.0          # 近邻截断半径 (Å)，与训练代码一致
GAUSSIAN_START            = 0.0          # GaussianSmearing 起点
GAUSSIAN_STOP             = 8.0          # GaussianSmearing 终点
GAUSSIAN_RESOLUTION       = 0.1          # GaussianSmearing 分辨率（边特征 81 维）
NODE_FEAT_DIM             = 9            # 原子节点特征维度（9 维）
USE_WORK_FUNCTION_FROM_FERMI = True      # True 表示用 -Fermi 作为功函数特征输入模型

os.makedirs(OUTPUT_CIF_DIR, exist_ok=True)


# ============================================================
# 1. Excel 列名与文件路径处理函数
# ============================================================

def normalize_colname(name):
    name = str(name).strip().lower()
    for ch in (" ", "_", "-", "(", ")"):
        name = name.replace(ch, "")
    return name


def find_column(df, candidates, required=True):
    norm_map = {normalize_colname(c): c for c in df.columns}
    for cand in candidates:
        key = normalize_colname(cand)
        if key in norm_map:
            return norm_map[key]
    if required:
        raise ValueError(f"找不到必需列：{candidates}\n当前 Excel 列名为：{list(df.columns)}")
    return None


def clean_uid(value):
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if text.lower().endswith(".cif"):
        text = text[:-4]
    return text


def safe_float(value, default=0.0):
    try:
        if value is None:
            return float(default)
        val = float(value)
        return float(default) if np.isnan(val) else val
    except Exception:
        return float(default)


def find_cif_path(uid):
    if uid is None:
        return None
    for name in (uid, f"{uid}.cif"):
        path = os.path.join(SOURCE_CIF_DIR, name)
        if os.path.exists(path):
            return path
    return None


# ============================================================
# 2. 与训练代码一致的原子特征函数
# ============================================================

def get_element(site):
    specie = site.specie
    if hasattr(specie, "element"):
        return specie.element
    return specie


def get_ionization_energy(el, order):
    try:
        ies = list(el.ionization_energies)
        if len(ies) >= order:
            return safe_float(ies[order - 1], 0.0)
        return 0.0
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
    el         = get_element(site)
    z          = safe_float(getattr(el, "number", 0.0), 0.0)
    r_atomic   = safe_float(getattr(el, "atomic_radius", None), 1.0)
    r_covalent = safe_float(getattr(el, "covalent_radius", None), r_atomic)
    chi        = safe_float(getattr(el, "X", None), 0.0)
    d_count    = get_d_electron_count(el)
    ie1        = get_ionization_energy(el, 1)
    ie2        = get_ionization_energy(el, 2)
    ie3        = get_ionization_energy(el, 3)
    ea         = safe_float(getattr(el, "electron_affinity", None), 0.0)
    return [z, r_atomic, r_covalent, chi, d_count, ie1, ie2, ie3, ea]


# ============================================================
# 3. 与训练代码一致的 GaussianSmearing
# ============================================================

class GaussianSmearing(nn.Module):
    def __init__(self, start=0.0, stop=8.0, resolution=0.1):
        super().__init__()
        offset = torch.linspace(start, stop, int((stop - start) / resolution) + 1)
        self.coeff = -0.5 / (resolution ** 2)
        self.register_buffer("offset", offset)

    def forward(self, dist):
        dist = dist.unsqueeze(-1) - self.offset
        return torch.exp(self.coeff * torch.pow(dist, 2))


gaussian_expander = GaussianSmearing(
    start=GAUSSIAN_START,
    stop=GAUSSIAN_STOP,
    resolution=GAUSSIAN_RESOLUTION
)


# ============================================================
# 4. 与训练代码完全一致的 PhysicsGAT 模型
# ============================================================

class PhysicsGAT(nn.Module):
    def __init__(self, dropout=0.02):
        super().__init__()
        self.node_emb = nn.Sequential(
            nn.Linear(NODE_FEAT_DIM, 64),
            nn.LayerNorm(64),
            nn.SiLU()
        )

        n_gauss = gaussian_expander.offset.shape[0]
        self.edge_emb = nn.Sequential(
            nn.Linear(n_gauss, 64),
            nn.SiLU()
        )

        self.conv1 = GATv2Conv(64, 64, heads=4, edge_dim=64, concat=True)
        self.res1  = nn.Linear(64, 256)
        self.conv2 = GATv2Conv(256, 64, heads=4, edge_dim=64, concat=False)
        self.res2  = nn.Linear(256, 64)
        self.ln1   = nn.LayerNorm(256)
        self.ln2   = nn.LayerNorm(64)

        self.global_mlp = nn.Sequential(
            nn.Linear(9, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU()
        )

        self.fusion = nn.Sequential(
            nn.Linear(64 + 64, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 4)
        )

    def forward(self, data):
        x      = self.node_emb(data.x)
        e_attr = self.edge_emb(data.edge_attr)
        h1     = self.conv1(x, data.edge_index, edge_attr=e_attr)
        x      = F.silu(self.ln1(h1 + self.res1(x)))
        h2     = self.conv2(x, data.edge_index, edge_attr=e_attr)
        x      = F.silu(self.ln2(h2 + self.res2(x)))
        g_pool = global_mean_pool(x, data.batch) + global_max_pool(x, data.batch)
        u_feat = self.global_mlp(data.u)
        return self.fusion(torch.cat([g_pool, u_feat], dim=1))


# ============================================================
# 5. 高对称对齐异质结构建器
# ============================================================

class CurrentStacker:
    def __init__(
        self,
        max_mismatch=0.05,
        filter_by_mismatch=False,
        max_supercell_atoms=90,
        xy_align_mode="AA"
    ):
        self.max_mismatch        = max_mismatch
        self.filter_by_mismatch  = filter_by_mismatch
        self.max_supercell_atoms = max_supercell_atoms
        self.xy_align_mode       = xy_align_mode
        self._cache              = {}

        # 六方晶系保持 120° 等轴对称的扩胞矩阵
        self.hex_iso_transforms = {
            "1x1":    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "sqrt3":  [[2, 1, 0], [-1, 1, 0], [0, 0, 1]],
            "2x2":    [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
            "sqrt7":  [[3, 1, 0], [-1, 2, 0], [0, 0, 1]],
            "3x3":    [[3, 0, 0], [0, 3, 0], [0, 0, 1]],
            "2sqrt3": [[4, 2, 0], [-2, 2, 0], [0, 0, 1]],
        }

        # 六方晶系 (120°) 精确转为正交矩形晶胞 (90°) 的扩胞矩阵，用于与矩形层无剪切对齐
        self.hex_to_rect_transforms = {
            "rect_1xS3":  [[1, 0, 0], [1, 2, 0], [0, 0, 1]],
            "rect_S3x1":  [[1, 2, 0], [-1, 0, 0], [0, 0, 1]],
            "rect_2xS3":  [[2, 0, 0], [1, 2, 0], [0, 0, 1]],
            "rect_S3x2":  [[1, 2, 0], [-2, 0, 0], [0, 0, 1]],
            "rect_1x2S3": [[1, 0, 0], [2, 4, 0], [0, 0, 1]],
            "rect_2S3x1": [[2, 4, 0], [-1, 0, 0], [0, 0, 1]],
            "rect_3xS3":  [[3, 0, 0], [1, 2, 0], [0, 0, 1]],
            "rect_S3x3":  [[1, 2, 0], [-3, 0, 0], [0, 0, 1]],
            "rect_2x2S3": [[2, 0, 0], [2, 4, 0], [0, 0, 1]],
        }

        # 通用 / 矩形晶系扩胞矩阵
        self.general_transforms = {
            "1x1": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "1x2": [[1, 0, 0], [0, 2, 0], [0, 0, 1]],
            "2x1": [[2, 0, 0], [0, 1, 0], [0, 0, 1]],
            "2x2": [[2, 0, 0], [0, 2, 0], [0, 0, 1]],
            "1x3": [[1, 0, 0], [0, 3, 0], [0, 0, 1]],
            "3x1": [[3, 0, 0], [0, 1, 0], [0, 0, 1]],
            "2x3": [[2, 0, 0], [0, 3, 0], [0, 0, 1]],
            "3x2": [[3, 0, 0], [0, 2, 0], [0, 0, 1]],
            "3x3": [[3, 0, 0], [0, 3, 0], [0, 0, 1]],
        }

        # 近矩形晶系 a/b 轴交换扩胞矩阵（右手旋转 det > 0）
        self.rect_swap_transforms = {
            "swap_1x1": [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
            "swap_1x2": [[0, 1, 0], [-2, 0, 0], [0, 0, 1]],
            "swap_2x1": [[0, 2, 0], [-1, 0, 0], [0, 0, 1]],
            "swap_2x3": [[0, 2, 0], [-3, 0, 0], [0, 0, 1]],
            "swap_3x2": [[0, 3, 0], [-2, 0, 0], [0, 0, 1]],
        }

    @staticmethod
    def wrap_uv(uv, tol=1e-6):
        """将二维分数坐标严格折返并吸附到 [0, 1) 区间，消除 0.0 与 0.999999 边界分裂"""
        wrapped = np.mod(uv, 1.0)
        wrapped[np.isclose(wrapped, 1.0, atol=tol)] = 0.0
        wrapped[np.isclose(wrapped, 0.0, atol=tol)] = 0.0
        return wrapped

    @staticmethod
    def is_hexagonal_2d(lattice):
        a, b, gamma = lattice.a, lattice.b, lattice.gamma
        return (118.0 <= gamma <= 122.0) and (abs(a - b) / ((a + b) / 2.0) < 0.03)

    @staticmethod
    def periodic_hex_dist2(u1, v1, u2, v2):
        du = (u1 - u2 + 0.5) % 1.0 - 0.5
        dv = (v1 - v2 + 0.5) % 1.0 - 0.5
        return float(du * du + dv * dv - du * dv)

    def project_clean_2d(self, struct, unwrap_z=False):
        """将结构刚性正交投影到标准右手二维坐标系 (a || +x, b_y > 0, c || +z)，不改变任何键长键角"""
        fcoords = np.mod(np.array(struct.frac_coords, dtype=float), 1.0)

        if unwrap_z:
            z_frac = fcoords[:, 2]
            if len(z_frac) > 1:
                zs = np.sort(z_frac)
                gaps = np.diff(np.append(zs, zs[0] + 1.0))
                max_idx = int(np.argmax(gaps))
                vac_center = zs[max_idx] + 0.5 * gaps[max_idx]
                fcoords[:, 2] = np.mod(z_frac - vac_center, 1.0)
            else:
                fcoords[:, 2] = 0.5

        mat = np.array(struct.lattice.matrix, dtype=float)
        vec_a, vec_b, vec_c = mat[0].copy(), mat[1].copy(), mat[2].copy()

        # 若原晶胞在 ab 平面为左手系，交换 a/b 以转为右手系，同时保持 z 正方向不变（保护 Janus 极性）
        n_ref = np.array([0.0, 0.0, 1.0 if vec_c[2] >= 0 else -1.0])
        if np.dot(np.cross(vec_a, vec_b), n_ref) < 0:
            vec_a, vec_b = vec_b, vec_a
            fcoords[:, [0, 1]] = fcoords[:, [1, 0]]

        cart = np.dot(fcoords, np.vstack([vec_a, vec_b, vec_c]))
        e_x  = vec_a / np.linalg.norm(vec_a)
        n_z  = np.cross(vec_a, vec_b)
        n_z  = n_z / np.linalg.norm(n_z)
        e_y  = np.cross(n_z, e_x)

        x_new = np.dot(cart, e_x)
        y_new = np.dot(cart, e_y)
        z_new = np.dot(cart, n_z)
        z_new -= z_new.min()

        a_len = float(np.linalg.norm(vec_a))
        b_x   = float(np.dot(vec_b, e_x))
        b_y   = float(np.dot(vec_b, e_y))
        thick = float(z_new.max())
        c_len = max(thick + 20.0, 25.0)

        new_lat  = Lattice([[a_len, 0.0, 0.0], [b_x, b_y, 0.0], [0.0, 0.0, c_len]])
        cart_new = np.column_stack([x_new, y_new, z_new + 0.5 * (c_len - thick)])
        new_frac = np.linalg.solve(new_lat.matrix.T, cart_new.T).T
        new_frac[:, :2] = self.wrap_uv(new_frac[:, :2])

        return Structure(new_lat, struct.species, new_frac, coords_are_cartesian=False)

    def anchor_high_symmetry_origin(self, struct):
        """将单层主对称位/中心阳离子锚定到 (0, 0)，并统一六方副晶格朝向至 (1/3, 2/3)"""
        fcoords = np.array(struct.frac_coords, dtype=float)
        fcoords[:, :2] = self.wrap_uv(fcoords[:, :2])
        z_cart = np.array(struct.cart_coords, dtype=float)[:, 2]
        z_mid  = 0.5 * (float(z_cart.min()) + float(z_cart.max()))

        symbols = [get_element(site).symbol for site in struct]
        counts  = Counter(symbols)

        # 优先级：最靠近厚度中心面 -> 原胞占位最少元素 -> 电负性更低(阳离子) -> 靠近当前原点
        best_idx = 0
        best_key = None
        for idx, site in enumerate(struct):
            el    = get_element(site)
            dz    = round(abs(float(z_cart[idx]) - z_mid), 2)
            cnt   = counts[el.symbol]
            chi   = safe_float(getattr(el, "X", None), 9.9)
            dist0 = float(fcoords[idx, 0] ** 2 + fcoords[idx, 1] ** 2)
            key   = (dz, cnt, chi, dist0)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = idx

        anchor_uv = fcoords[best_idx, :2].copy()
        fcoords[:, :2] = self.wrap_uv(fcoords[:, :2] - anchor_uv)

        # 六方结构统一副晶格朝向，消除 (1/3, 2/3) 与 (2/3, 1/3) 之间的 60°/180° 反相错位
        if self.is_hexagonal_2d(struct.lattice):
            non_origin = [
                idx for idx in range(len(struct))
                if (min(fcoords[idx, 0], 1.0 - fcoords[idx, 0]) ** 2
                    + min(fcoords[idx, 1], 1.0 - fcoords[idx, 1]) ** 2) > 1e-3
            ]
            if non_origin:
                top_idx = max(non_origin, key=lambda k: (round(float(z_cart[k]), 3), -counts[symbols[k]]))
                u_t, v_t = fcoords[top_idx, 0], fcoords[top_idx, 1]
                d_13_23  = self.periodic_hex_dist2(u_t, v_t, 1.0 / 3.0, 2.0 / 3.0)
                d_23_13  = self.periodic_hex_dist2(u_t, v_t, 2.0 / 3.0, 1.0 / 3.0)
                if d_23_13 + 1e-4 < d_13_23:
                    fcoords[:, :2] = self.wrap_uv(-fcoords[:, :2])

        return Structure(struct.lattice, struct.species, fcoords, coords_are_cartesian=False)

    def standardize_monolayer(self, struct):
        """单层标准化：Z 解缠绕 + 右手正交化 + 60°->120° 角度规约 + 高对称原点锚定"""
        s = self.project_clean_2d(struct, unwrap_z=True)

        a, b, gamma = s.lattice.a, s.lattice.b, s.lattice.gamma
        if 58.0 <= gamma <= 62.0 and abs(a - b) / ((a + b) / 2.0) < 0.03:
            s.make_supercell([[1, 0, 0], [-1, 1, 0], [0, 0, 1]])
            s = self.project_clean_2d(s, unwrap_z=False)
        elif 88.0 <= gamma <= 92.0 and a > b + 1e-4:
            s.make_supercell([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
            s = self.project_clean_2d(s, unwrap_z=False)

        s = self.anchor_high_symmetry_origin(s)
        return s

    def build_candidate_supercells(self, s_raw, cache_key=None):
        """生成并缓存单个单层材料的候选扩胞集合"""
        if cache_key is not None and cache_key in self._cache:
            return self._cache[cache_key]

        s_base = self.standardize_monolayer(s_raw)
        candidates = []

        if self.is_hexagonal_2d(s_base.lattice):
            transform_map = {}
            transform_map.update(self.hex_iso_transforms)
            transform_map.update(self.hex_to_rect_transforms)
        else:
            transform_map = dict(self.general_transforms)
            if 85.0 <= s_base.lattice.gamma <= 95.0:
                transform_map.update(self.rect_swap_transforms)

        for name, mat in transform_map.items():
            sc = s_base.copy()
            sc.make_supercell(mat)
            sc = self.project_clean_2d(sc, unwrap_z=False)
            candidates.append((
                name,
                float(sc.lattice.a),
                float(sc.lattice.b),
                float(sc.lattice.gamma),
                len(sc),
                sc
            ))

        if cache_key is not None:
            self._cache[cache_key] = candidates
        return candidates

    @staticmethod
    def mismatch_metrics(a1, b1, g1, a2, b2, g2):
        da = abs(a1 - a2) / ((a1 + a2) / 2.0)
        db = abs(b1 - b2) / ((b1 + b2) / 2.0)
        dg = abs(g1 - g2) / 180.0
        # 弧度剪切应变用于内部优选扩胞，避免选中大角度剪切组合
        shear_strain = abs(g1 - g2) * (np.pi / 180.0)
        report_score = max(da, db, dg)
        rank_strain  = max(da, db, shear_strain)
        return report_score, rank_strain, da, db, dg

    def find_best_match(self, s1_raw, s2_raw, key1=None, key2=None):
        cands1 = self.build_candidate_supercells(s1_raw, cache_key=key1)
        cands2 = self.build_candidate_supercells(s2_raw, cache_key=key2)

        best_within_cap = None
        best_cost_cap   = 1e9
        best_fallback   = None
        best_cost_fb    = 1e9

        for name1, a1, b1, g1, n1, sc1 in cands1:
            for name2, a2, b2, g2, n2, sc2 in cands2:
                report_score, rank_strain, da, db, dg = self.mismatch_metrics(a1, b1, g1, a2, b2, g2)
                total_atoms = n1 + n2
                # 微小原子数权重用于在同失配率下优先选择最小原胞（如优先 1x1/1x1 而非 2x2/2x2）
                cost = rank_strain + 1e-5 * total_atoms

                if total_atoms <= self.max_supercell_atoms:
                    if cost < best_cost_cap:
                        best_cost_cap   = cost
                        best_within_cap = (report_score, name1, name2, sc1, sc2, da, db, dg)

                if name1 == "1x1" and name2 == "1x1":
                    if cost < best_cost_fb:
                        best_cost_fb  = cost
                        best_fallback = (report_score, name1, name2, sc1, sc2, da, db, dg)

        chosen = best_within_cap if best_within_cap is not None else best_fallback
        if chosen is None:
            return 999.0, None
        return chosen[0], chosen[1:]

    def choose_lateral_shift(self, uv1, z1, uv2, z2, final_lattice):
        """根据设定的面内对齐方式返回第二层的高对称分数平移矢量"""
        gamma = final_lattice.gamma
        is_hex = (118.0 <= gamma <= 122.0) and (abs(final_lattice.a - final_lattice.b) / ((final_lattice.a + final_lattice.b) / 2.0) < 0.03)

        if self.xy_align_mode == "AB":
            return np.array([1.0 / 3.0, 2.0 / 3.0]) if is_hex else np.array([0.5, 0.5])

        if self.xy_align_mode == "min_clash":
            shifts = (
                [np.array([0.0, 0.0]), np.array([1.0 / 3.0, 2.0 / 3.0]), np.array([2.0 / 3.0, 1.0 / 3.0])]
                if is_hex else
                [np.array([0.0, 0.0]), np.array([0.5, 0.0]), np.array([0.0, 0.5]), np.array([0.5, 0.5])]
            )
            # 取第一层顶部界面原子与第二层底部界面原子评估横向排斥距离
            top_mask = z1 >= (z1.max() - 0.8)
            bot_mask = z2 <= (z2.min() + 0.8)
            p1 = uv1[top_mask]
            p2 = uv2[bot_mask]
            lat_xy = final_lattice.matrix[:2, :2]

            best_shift = shifts[0]
            best_min_d = -1.0
            for sh in shifts:
                p2_s = self.wrap_uv(p2 + sh)
                diff = p1[:, None, :] - p2_s[None, :, :]
                diff = (diff + 0.5) % 1.0 - 0.5
                cart_diff = np.dot(diff, lat_xy)
                min_d = float(np.sqrt(np.sum(cart_diff ** 2, axis=-1)).min())
                if min_d > best_min_d + 1e-4:
                    best_min_d = min_d
                    best_shift = sh
            return best_shift

        # 默认 "AA"：两层高对称锚点直接对齐在 (0, 0)
        return np.array([0.0, 0.0])

    def build(self, s1_raw, s2_raw, distance=3.2, vacuum=20.0, key1=None, key2=None):
        best_score, best = self.find_best_match(s1_raw, s2_raw, key1=key1, key2=key2)
        if best is None:
            return None, None

        if self.filter_by_mismatch and best_score > self.max_mismatch:
            return None, None

        name1, name2, s1, s2, da, db, dg = best

        if LATTICE_MODE == "strain_top":
            final_a     = float(s1.lattice.a)
            final_b     = float(s1.lattice.b)
            final_gamma = float(s1.lattice.gamma)
        else:
            final_a     = float((s1.lattice.a + s2.lattice.a) / 2.0)
            final_b     = float((s1.lattice.b + s2.lattice.b) / 2.0)
            final_gamma = float((s1.lattice.gamma + s2.lattice.gamma) / 2.0)

        z1 = np.array(s1.cart_coords, dtype=float)[:, 2]
        z2 = np.array(s2.cart_coords, dtype=float)[:, 2]
        z1 = z1 - z1.min()
        z2 = z2 - z2.min()

        thick1  = float(z1.max())
        thick2  = float(z2.max())
        final_c = float(vacuum + thick1 + distance + thick2)

        final_lattice = Lattice.from_parameters(
            final_a, final_b, final_c, 90.0, 90.0, final_gamma
        )

        uv1 = self.wrap_uv(np.array(s1.frac_coords, dtype=float)[:, :2])
        uv2 = self.wrap_uv(np.array(s2.frac_coords, dtype=float)[:, :2])

        shift_uv = self.choose_lateral_shift(uv1, z1, uv2, z2, final_lattice)
        uv2 = self.wrap_uv(uv2 + shift_uv)

        z1_frac = (z1 + vacuum / 2.0) / final_c
        z2_frac = (z2 + vacuum / 2.0 + thick1 + distance) / final_c

        frac1 = np.column_stack([uv1, z1_frac])
        frac2 = np.column_stack([uv2, z2_frac])

        hetero = Structure(
            final_lattice,
            list(s1.species) + list(s2.species),
            np.vstack([frac1, frac2]),
            coords_are_cartesian=False
        )

        info = {
            "mode":           f"{name1}/{name2}",
            "mismatch_max":   float(best_score),
            "mismatch_a":     float(da),
            "mismatch_b":     float(db),
            "mismatch_gamma": float(dg),
            "mismatch_pass":  bool(best_score <= self.max_mismatch),
            "total_atoms":    int(len(hetero)),
        }
        return hetero, info


# ============================================================
# 6. 构图函数（与训练代码严格一致）
# ============================================================

def calculate_interlayer_distance(structure):
    coords   = structure.cart_coords
    z_coords = np.sort(coords[:, 2])
    z_diff   = np.diff(z_coords)
    if len(z_diff) > 1:
        return float(np.max(z_diff))
    return 0.0


def build_graph_data(structure, pre_features):
    try:
        node_feats = [get_atom_features(site) for site in structure]
        x = torch.tensor(node_feats, dtype=torch.float)

        all_neighbors = structure.get_all_neighbors(r=NEIGHBOR_CUTOFF, include_index=True)
        edge_src, edge_dst, edge_dists = [], [], []

        for i, neighbors in enumerate(all_neighbors):
            for n in neighbors:
                edge_src.append(i)
                edge_dst.append(int(n[2]))
                edge_dists.append(float(n[1]))

        if not edge_src:
            return None

        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
        edge_attr  = gaussian_expander(torch.tensor(edge_dists, dtype=torch.float))
        d_layer    = calculate_interlayer_distance(structure)
        u          = torch.tensor([d_layer] + list(pre_features), dtype=torch.float).unsqueeze(0)
        batch      = torch.zeros(x.size(0), dtype=torch.long)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, u=u, batch=batch)
    except Exception as e:
        print(f"构图失败：{e}")
        return None


# ============================================================
# 7. 模型与标准化参数加载
# ============================================================

def strip_module_prefix(state_dict):
    return {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}


def load_model(model_path, device):
    try:
        state = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(model_path, map_location=device)

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    state = strip_module_prefix(state)
    model = PhysicsGAT().to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def load_norm_params(norm_path, device):
    if not os.path.exists(norm_path):
        raise FileNotFoundError(
            f"找不到标准化参数文件：{norm_path}\n"
            f"请先在训练代码中计算 y_mean, y_std 后使用 torch.save 保存。"
        )
    try:
        obj = torch.load(norm_path, map_location=device, weights_only=True)
    except TypeError:
        obj = torch.load(norm_path, map_location=device)

    y_mean = obj["y_mean"].to(device).float()
    y_std  = obj["y_std"].to(device).float()
    return y_mean, y_std


# ============================================================
# 8. 带边排列类型与水分解粗筛函数
# ============================================================

def determine_band_alignment(v1, c1, v2, c2, f1=np.nan, f2=np.nan):
    if (v1 > v2 and c1 < c2) or (v2 > v1 and c2 < c1):
        return "Type-I"
    if v1 > v2 and c1 > c2:
        if not np.isnan(f1) and not np.isnan(f2):
            return "Z-scheme" if f2 < f1 else "Type-II"
        return "Type-II_or_Z-scheme"
    if v2 > v1 and c2 > c1:
        if not np.isnan(f1) and not np.isnan(f2):
            return "Z-scheme" if f1 < f2 else "Type-II"
        return "Type-II_or_Z-scheme"
    return "Others"


def water_splitting_flag(vbm, cbm):
    h2_level = -4.44  # pH=0 下 H+/H2 电位 (eV vs vacuum)
    o2_level = -5.67  # pH=0 下 O2/H2O 电位 (eV vs vacuum)
    gap      = cbm - vbm
    return bool((cbm > h2_level) and (vbm < o2_level) and (gap > 1.23))


# ============================================================
# 9. 主程序
# ============================================================

def main():
    print("=" * 80)
    print("Current Monolayer -> Heterostructure Band Edge Prediction")
    print("Model: PhysicsGAT | node=9 | edge=81 | global=9 | output=standardized delta")
    print("=" * 80)

    if not os.path.exists(INPUT_EXCEL_PATH):
        raise FileNotFoundError(f"找不到 Excel 文件：{INPUT_EXCEL_PATH}")
    if not os.path.isdir(SOURCE_CIF_DIR):
        raise FileNotFoundError(f"找不到 CIF 文件夹：{SOURCE_CIF_DIR}")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"找不到模型文件：{MODEL_PATH}")

    df = pd.read_excel(INPUT_EXCEL_PATH)

    uid_col   = find_column(df, ["UID", "uid", "System", "system", "Material", "material", "Name", "name"], required=True)
    vbm_col   = find_column(df, ["VBM_HSE06 (eV)", "VBM_HSE06", "VBM", "VBM (eV)", "vbm"], required=True)
    cbm_col   = find_column(df, ["CBM_HSE06 (eV)", "CBM_HSE06", "CBM", "CBM (eV)", "cbm"], required=True)
    fermi_col = find_column(df, ["Fermi_Level_HSE06 (eV)", "Fermi_Level_HSE06", "Fermi_Level", "Fermi", "EFermi", "E_Fermi"], required=True)

    print(f"识别到 UID 列  ：{uid_col}")
    print(f"识别到 VBM 列  ：{vbm_col}")
    print(f"识别到 CBM 列  ：{cbm_col}")
    print(f"识别到 Fermi 列：{fermi_col}")

    df = df.dropna(subset=[uid_col, vbm_col, cbm_col, fermi_col]).copy()
    df[uid_col]   = df[uid_col].apply(clean_uid)
    df[vbm_col]   = pd.to_numeric(df[vbm_col], errors="coerce")
    df[cbm_col]   = pd.to_numeric(df[cbm_col], errors="coerce")
    df[fermi_col] = pd.to_numeric(df[fermi_col], errors="coerce")
    df = df.dropna(subset=[uid_col, vbm_col, cbm_col, fermi_col]).copy()
    df = df.drop_duplicates(subset=[uid_col], keep="first").copy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前使用设备   ：{device}")

    model         = load_model(MODEL_PATH, device)
    y_mean, y_std = load_norm_params(NORM_PATH, device)

    print("模型与标准化参数加载成功")
    print(f"y_mean = {y_mean.detach().cpu().numpy()}")
    print(f"y_std  = {y_std.detach().cpu().numpy()}")

    stacker = CurrentStacker(
        max_mismatch=MAX_MISMATCH,
        filter_by_mismatch=FILTER_BY_MISMATCH,
        max_supercell_atoms=MAX_SUPERCELL_ATOMS,
        xy_align_mode=XY_ALIGN_MODE
    )

    valid_rows = []
    for _, row in df.iterrows():
        uid      = clean_uid(row[uid_col])
        cif_path = find_cif_path(uid)
        if cif_path is None:
            print(f"跳过 {uid}：找不到对应 CIF 文件")
            continue

        try:
            struct_raw = Structure.from_file(cif_path)
            stacker.build_candidate_supercells(struct_raw, cache_key=uid)
        except Exception as e:
            print(f"跳过 {uid}：读取或标准化 CIF 失败 ({e})")
            continue

        vbm   = float(row[vbm_col])
        cbm   = float(row[cbm_col])
        fermi = float(row[fermi_col])
        gap   = cbm - vbm
        wf    = -fermi if USE_WORK_FUNCTION_FROM_FERMI else fermi

        valid_rows.append({
            "uid":      uid,
            "vbm":      vbm,
            "cbm":      cbm,
            "gap":      gap,
            "fermi":    fermi,
            "wf":       wf,
            "cif_path": cif_path,
            "struct":   struct_raw,
        })

    n_valid = len(valid_rows)
    if n_valid < 2:
        raise ValueError("有效单层材料少于 2 个，无法构建异质结。")

    if ORDERED_PAIRS:
        pair_list = list(permutations(range(n_valid), 2))
    else:
        pair_list = list(combinations(range(n_valid), 2))

    print(f"有效单层材料数 ：{n_valid}")
    print(f"异质结组合总数 ：{len(pair_list)} (ORDERED_PAIRS={ORDERED_PAIRS}, FILTER_BY_MISMATCH={FILTER_BY_MISMATCH})")
    print(f"面内对齐模式   ：{XY_ALIGN_MODE}")

    results = []
    for count, (i, j) in enumerate(pair_list, start=1):
        r1, r2 = valid_rows[i], valid_rows[j]

        uid1, uid2     = r1["uid"], r2["uid"]
        hetero_name    = f"{uid1}__{uid2}"
        vbm1, cbm1     = r1["vbm"], r1["cbm"]
        gap1, fermi1   = r1["gap"], r1["fermi"]
        wf1            = r1["wf"]
        vbm2, cbm2     = r2["vbm"], r2["cbm"]
        gap2, fermi2   = r2["gap"], r2["fermi"]
        wf2            = r2["wf"]

        pre_features = [vbm1, cbm1, gap1, wf1, vbm2, cbm2, gap2, wf2]

        try:
            hetero, info = stacker.build(
                r1["struct"],
                r2["struct"],
                distance=INTERLAYER_DISTANCE,
                vacuum=VACUUM_THICKNESS,
                key1=uid1,
                key2=uid2
            )

            if hetero is None:
                continue

            out_cif_name = f"{hetero_name}_best.cif"
            out_cif_path = os.path.join(OUTPUT_CIF_DIR, out_cif_name)
            if SAVE_CIF:
                hetero.to(filename=out_cif_path)

            data = build_graph_data(hetero, pre_features)
            if data is None:
                print(f"跳过 {hetero_name}：图数据构建失败")
                continue

            data = data.to(device)
            with torch.no_grad():
                pred_scaled_delta = model(data)
                pred_delta        = pred_scaled_delta * y_std + y_mean
                pred_delta        = pred_delta.detach().cpu().numpy()[0]

            y_base    = np.array([vbm1, cbm1, vbm2, cbm2], dtype=float)
            pred_real = y_base + pred_delta

            l1_vbm_pred = float(pred_real[0])
            l1_cbm_pred = float(pred_real[1])
            l2_vbm_pred = float(pred_real[2])
            l2_cbm_pred = float(pred_real[3])

            system_vbm = max(l1_vbm_pred, l2_vbm_pred)
            system_cbm = min(l1_cbm_pred, l2_cbm_pred)
            system_gap = max(0.0, system_cbm - system_vbm)

            alignment = determine_band_alignment(l1_vbm_pred, l1_cbm_pred, l2_vbm_pred, l2_cbm_pred, fermi1, fermi2)
            water_ok  = water_splitting_flag(system_vbm, system_cbm)

            results.append({
                "Hetero_Name":              hetero_name,
                "Layer1_UID":               uid1,
                "Layer2_UID":               uid2,
                "Layer1_CIF":               os.path.basename(r1["cif_path"]),
                "Layer2_CIF":               os.path.basename(r2["cif_path"]),

                "Layer1_VBM_Input":         round(vbm1, 4),
                "Layer1_CBM_Input":         round(cbm1, 4),
                "Layer1_Gap_Input":         round(gap1, 4),
                "Layer1_Fermi_Input":       round(fermi1, 4),
                "Layer1_WF_Used":           round(wf1, 4),

                "Layer2_VBM_Input":         round(vbm2, 4),
                "Layer2_CBM_Input":         round(cbm2, 4),
                "Layer2_Gap_Input":         round(gap2, 4),
                "Layer2_Fermi_Input":       round(fermi2, 4),
                "Layer2_WF_Used":           round(wf2, 4),

                "Delta_L1_VBM":             round(float(pred_delta[0]), 4),
                "Delta_L1_CBM":             round(float(pred_delta[1]), 4),
                "Delta_L2_VBM":             round(float(pred_delta[2]), 4),
                "Delta_L2_CBM":             round(float(pred_delta[3]), 4),

                "Layer1_VBM_Pred":          round(l1_vbm_pred, 4),
                "Layer1_CBM_Pred":          round(l1_cbm_pred, 4),
                "Layer2_VBM_Pred":          round(l2_vbm_pred, 4),
                "Layer2_CBM_Pred":          round(l2_cbm_pred, 4),

                "System_VBM":               round(system_vbm, 4),
                "System_CBM":               round(system_cbm, 4),
                "System_Gap":               round(system_gap, 4),

                "Alignment":                alignment,
                "Water_Splitting_Rough_OK": water_ok,

                "Stacking_Mode":            info["mode"],
                "Total_Atoms":              info["total_atoms"],
                "Mismatch_Pass":            info["mismatch_pass"],
                "Mismatch_Max":             round(info["mismatch_max"], 6),
                "Mismatch_a":               round(info["mismatch_a"], 6),
                "Mismatch_b":               round(info["mismatch_b"], 6),
                "Mismatch_gamma":           round(info["mismatch_gamma"], 6),

                "CIF_File":                 out_cif_name if SAVE_CIF else "",
            })

            if count % 100 == 0 or count == len(pair_list):
                print(f"已处理 {count}/{len(pair_list)} 个组合，当前有效结果 {len(results)} 个")

        except Exception as e:
            print(f"处理 {hetero_name} 出错：{e}")
            continue

    if not results:
        print("没有生成有效异质结结果，请检查 CIF 文件名、Excel 列名、best_model.pth 和 norm_params.pt。")
        return

    res_df = pd.DataFrame(results)
    res_df = res_df.sort_values(
        by=["Mismatch_Pass", "Water_Splitting_Rough_OK", "System_Gap", "Mismatch_Max"],
        ascending=[False, False, False, True]
    )
    res_df.to_excel(OUTPUT_EXCEL_PATH, index=False)

    n_pass = int(res_df["Mismatch_Pass"].sum())
    print("=" * 80)
    print(f"预测完成，共生成 {len(results)} 条异质结结果（其中失配率 <= {MAX_MISMATCH:.0%} 的组合共 {n_pass} 条）。")
    print(f"结果 Excel        ：{OUTPUT_EXCEL_PATH}")
    print(f"异质结 CIF 文件夹 ：{OUTPUT_CIF_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()