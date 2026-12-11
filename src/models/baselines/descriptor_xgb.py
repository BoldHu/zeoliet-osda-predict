"""手工描述符 + XGBoost 传统机器学习基线（XGBoost-Desc）。

特征构成（对应技术方案实验 1）：
1. OSDA 分子 2D/3D 理化与形状描述符：RDKit 2D 理化属性、3D 惯性主轴/WHIM 形状统计量
   及复合物内真实三维客体坐标主轴包围盒、回转半径、电性分布；
2. 分子筛孔道几何描述符：Zeo++ 标准孔道指标（Di, Df, Dif, ASA, AV，内置 IZA 常见拓扑查表并
   支持传入自定义 Zeo++ 预计算表）与单胞骨架密度、装载度、主客体跨界距离分位数。
"""

from __future__ import annotations

from functools import lru_cache
import math
import pickle
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from ...utils.colab_sync import atomic_write_bytes

PathLike = Union[str, Path]

# IZA 常见分子筛拓扑 Zeo++ 参考几何描述符：(Di [Å], Df [Å], Dif [Å], ASA [m²/cm³], AV [cm³/g])
IZA_ZEOPP_REFERENCE: Dict[str, Tuple[float, float, float, float, float]] = {
    "CHA": (7.37, 3.72, 7.37, 1340.0, 0.28),
    "AEI": (7.33, 3.84, 7.33, 1310.0, 0.27),
    "MFI": (6.36, 4.70, 6.36, 980.0, 0.19),
    "BEA": (6.68, 5.95, 6.68, 1290.0, 0.27),
    "FAU": (11.24, 7.35, 11.24, 1520.0, 0.36),
    "LTA": (11.05, 4.21, 11.05, 1480.0, 0.34),
    "MOR": (6.70, 6.45, 6.70, 1020.0, 0.21),
    "FER": (6.31, 4.69, 6.31, 890.0, 0.17),
    "STT": (6.95, 3.65, 6.95, 1120.0, 0.23),
    "AFX": (7.74, 3.73, 7.74, 1360.0, 0.29),
    "ERI": (7.04, 3.42, 7.04, 1210.0, 0.25),
    "LEV": (7.10, 3.53, 7.10, 1190.0, 0.24),
    "DDR": (7.66, 3.65, 7.66, 1040.0, 0.20),
    "RTH": (8.18, 4.14, 8.18, 1250.0, 0.26),
    "GME": (7.78, 6.80, 7.78, 1380.0, 0.30),
    "KFI": (10.67, 4.04, 10.67, 1410.0, 0.31),
}


def _to_np(val: Any) -> np.ndarray:
    if hasattr(val, "detach") and hasattr(val, "cpu"):
        return val.detach().cpu().numpy()
    return np.asarray(val)


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


@lru_cache(maxsize=16384)
def _rdkit_osda_descriptors_cached(smiles: str) -> Tuple[float, ...]:
    """按规范 SMILES 缓存 16 维 RDKit 2D + 3D WHIM/PMI 描述符（全量 OSDB 加速 >100x 且逐位等价）。"""
    out = np.zeros(16, dtype=np.float32)
    if not smiles:
        return tuple(float(v) for v in out)
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
    except ImportError:
        return tuple(float(v) for v in out)

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return tuple(float(v) for v in out)

    n_c = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)
    n_n = max(1, sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 7))
    out[0] = float(Descriptors.MolWt(mol)) / 200.0
    out[1] = float(mol.GetNumHeavyAtoms())
    out[2] = float(rdMolDescriptors.CalcNumRotatableBonds(mol))
    out[3] = float(rdMolDescriptors.CalcNumRings(mol))
    out[4] = float(rdMolDescriptors.CalcNumAromaticRings(mol))
    out[5] = float(rdMolDescriptors.CalcTPSA(mol)) / 50.0
    out[6] = float(Descriptors.MolLogP(mol))
    out[7] = float(rdMolDescriptors.CalcFractionCSP3(mol))
    out[8] = float(Chem.GetFormalCharge(mol))
    out[9] = float(n_c) / float(n_n)
    out[10] = float(rdMolDescriptors.CalcLabuteASA(mol)) / 100.0

    # 3D 构象主轴与 WHIM 形状摘要（快速单构象 ETKDGv3）
    try:
        mol3d = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol3d, params) == 0:
            out[11] = float(rdMolDescriptors.CalcRadiusOfGyration(mol3d))
            out[12] = float(rdMolDescriptors.CalcNPR1(mol3d))
            out[13] = float(rdMolDescriptors.CalcNPR2(mol3d))
            out[14] = float(rdMolDescriptors.CalcAsphericity(mol3d))
            try:
                whim = rdMolDescriptors.CalcWHIM(mol3d)
                out[15] = float(np.mean(whim[:3])) if len(whim) >= 3 else 0.0
            except Exception:
                out[15] = float(rdMolDescriptors.CalcSpherocityIndex(mol3d))
    except Exception:
        pass

    clean = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return tuple(float(v) for v in clean)


def _rdkit_osda_descriptors(smiles: str) -> np.ndarray:
    """提取 16 维 RDKit 2D + 3D WHIM/PMI 描述符（带 LRU 缓存，未安装 RDKit 时返回全零）。"""
    return np.asarray(_rdkit_osda_descriptors_cached(str(smiles).strip()), dtype=np.float32)


def extract_complex_descriptors(
    graph: Any,
    zeopp_table: Optional[Dict[str, Tuple[float, float, float, float, float]]] = None,
) -> np.ndarray:
    """从单个复合物图字典或 GraphData/PyG Data 对象提取固定长度 44 维手工特征向量。"""
    z = _to_np(_get_field(graph, "z")).astype(np.int64).reshape(-1)
    is_guest = _to_np(_get_field(graph, "is_guest")).astype(bool).reshape(-1)
    pos = _to_np(_get_field(graph, "pos")).astype(np.float64)
    cell = _to_np(_get_field(graph, "cell")).astype(np.float64).reshape(3, 3)
    chem_feat = _to_np(_get_field(graph, "chem_feat")).astype(np.float64)
    edge_dist = _to_np(_get_field(graph, "edge_dist")).astype(np.float64).reshape(-1)
    edge_regime = _to_np(_get_field(graph, "edge_regime")).astype(np.int64).reshape(-1)
    xi_clash = _to_np(_get_field(graph, "xi_clash")).astype(np.float64).reshape(-1)

    n_osda = float(_to_np(_get_field(graph, "n_osda", 1.0)).reshape(-1)[0])
    n_si = float(_to_np(_get_field(graph, "n_si", 1.0)).reshape(-1)[0])
    zeo_code = str(_get_field(graph, "zeolite_code", "UNK")).strip().upper()
    smiles = str(_get_field(graph, "smiles", "")).strip()

    # 1. RDKit 2D / 3D WHIM 描述符 (16 维)
    rdkit_vec = _rdkit_osda_descriptors(smiles)

    # 2. 复合物内部真实客体几何与电性统计量 (14 维)
    guest_geom = np.zeros(14, dtype=np.float32)
    g_z = z[is_guest]
    g_pos = pos[is_guest]
    g_chem = chem_feat[is_guest]
    if g_z.size > 0:
        n_g_c = float(np.sum(g_z == 6))
        n_g_n = float(np.sum(g_z == 7))
        n_g_o = float(np.sum(g_z == 8))
        n_g_h = float(np.sum(g_z == 1))
        guest_geom[0] = float(g_z.size) / max(n_osda, 1.0)
        guest_geom[1] = n_g_c / max(n_osda, 1.0)
        guest_geom[2] = n_g_n / max(n_osda, 1.0)
        guest_geom[3] = n_g_o / max(n_osda, 1.0)
        guest_geom[4] = n_g_h / max(n_osda, 1.0)
        guest_geom[5] = n_g_c / max(n_g_n, 1.0)

        # 主轴惯性矩与包围盒三轴尺度
        centered = g_pos - g_pos.mean(axis=0, keepdims=True)
        rg = float(np.sqrt(np.mean(np.sum(centered * centered, axis=1))))
        if centered.shape[0] >= 3:
            cov = np.cov(centered.T)
            eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))[::-1]
            axes = 2.0 * np.sqrt(eigvals + 1e-8)
        else:
            axes = np.array([rg, rg, rg], dtype=np.float64)
        guest_geom[6] = rg
        guest_geom[7:10] = axes.astype(np.float32)
        guest_geom[10] = float(np.mean(g_chem[:, 0]))
        guest_geom[11] = float(np.std(g_chem[:, 0]))
        guest_geom[12] = float(np.sum(g_chem[:, 1])) / max(n_osda, 1.0)
        guest_geom[13] = float(np.mean(g_chem[:, 4]))  # 成环原子比例

    # 3. 分子筛孔道 Zeo++ 与晶胞/跨界几何描述符 (14 维)
    pore_vec = np.zeros(14, dtype=np.float32)
    vol = abs(float(np.linalg.det(cell)))
    lookup = zeopp_table if zeopp_table is not None else IZA_ZEOPP_REFERENCE
    if zeo_code in lookup:
        di, df, dif, asa, av = lookup[zeo_code]
    else:
        # 未知拓扑由单胞体积与骨架密度给出平滑几何估计
        fd_tmp = n_si / max(vol, 1.0) * 1000.0  # T-atoms / 1000 Å^3
        di = float(np.clip(12.5 - 0.30 * fd_tmp, 4.5, 12.0))
        df = float(np.clip(di * 0.58, 2.8, 8.0))
        dif = di
        asa = float(np.clip(2200.0 - 60.0 * fd_tmp, 400.0, 1800.0))
        av = float(np.clip(0.55 - 0.018 * fd_tmp, 0.10, 0.45))

    pore_vec[0:5] = np.array([di, df, dif, asa / 1000.0, av], dtype=np.float32)
    pore_vec[5] = vol / 1000.0
    pore_vec[6] = n_si
    pore_vec[7] = n_osda
    pore_vec[8] = n_osda / max(n_si, 1.0)
    pore_vec[9] = n_si / max(vol, 1.0) * 1000.0  # 骨架密度 FD_Si

    cross_d = edge_dist[edge_regime >= 2]
    pore_vec[10] = float(xi_clash[0]) if xi_clash.size >= 1 else 8.0
    pore_vec[11] = float(xi_clash[1]) if xi_clash.size >= 2 else 8.0
    if cross_d.size > 0:
        pore_vec[12] = float(np.median(cross_d))
        pore_vec[13] = float(np.mean(cross_d))
    else:
        pore_vec[12] = 8.0
        pore_vec[13] = 8.0

    feat = np.concatenate([rdkit_vec, guest_geom, pore_vec], axis=0)
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class XGBoostDescBaseline:
    """手工描述符 + XGBoost 回归基线（统一预测接口返回 y_osda 与 y_si）。"""

    def __init__(
        self,
        params: Optional[Dict[str, Any]] = None,
        zeopp_table: Optional[Dict[str, Tuple[float, float, float, float, float]]] = None,
        seed: int = 42,
    ) -> None:
        self.params = dict(params or {})
        self.zeopp_table = zeopp_table
        self.seed = int(seed)
        self.model: Any = None
        self.backend_name: str = "unfitted"

    def featurize(self, graphs: Iterable[Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        feat_list: List[np.ndarray] = []
        n_osda_list: List[float] = []
        n_si_list: List[float] = []
        for g in graphs:
            feat_list.append(extract_complex_descriptors(g, zeopp_table=self.zeopp_table))
            n_osda_list.append(float(_to_np(_get_field(g, "n_osda", 1.0)).reshape(-1)[0]))
            n_si_list.append(float(_to_np(_get_field(g, "n_si", 1.0)).reshape(-1)[0]))
        feats = np.stack(feat_list, axis=0)
        return (
            feats,
            np.asarray(n_osda_list, dtype=np.float64),
            np.asarray(n_si_list, dtype=np.float64),
        )

    def featurize_with_targets(
        self, graphs: Iterable[Any]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """单遍流式提取 44 维特征与双单位标签（支持生成器输入，避免全量图字典常驻内存）。"""
        feat_list: List[np.ndarray] = []
        y_osda_list: List[float] = []
        y_si_list: List[float] = []
        n_osda_list: List[float] = []
        n_si_list: List[float] = []
        for g in graphs:
            feat_list.append(extract_complex_descriptors(g, zeopp_table=self.zeopp_table))
            y_osda_list.append(float(_to_np(_get_field(g, "y_osda", 0.0)).reshape(-1)[0]))
            y_si_list.append(float(_to_np(_get_field(g, "y_si", 0.0)).reshape(-1)[0]))
            n_osda_list.append(float(_to_np(_get_field(g, "n_osda", 1.0)).reshape(-1)[0]))
            n_si_list.append(float(_to_np(_get_field(g, "n_si", 1.0)).reshape(-1)[0]))
        return (
            np.stack(feat_list, axis=0),
            np.asarray(y_osda_list, dtype=np.float64),
            np.asarray(y_si_list, dtype=np.float64),
            np.asarray(n_osda_list, dtype=np.float64),
            np.asarray(n_si_list, dtype=np.float64),
        )

    def _build_estimator(self, smoke: bool = False) -> Any:
        n_est = int(
            self.params.get("n_estimators_smoke", 200)
            if smoke
            else self.params.get("n_estimators", 1200)
        )
        try:
            import xgboost as xgb  # type: ignore

            self.backend_name = "xgboost"
            return xgb.XGBRegressor(
                n_estimators=n_est,
                max_depth=int(self.params.get("max_depth", 7)),
                learning_rate=float(self.params.get("learning_rate", 0.04)),
                subsample=float(self.params.get("subsample", 0.85)),
                colsample_bytree=float(self.params.get("colsample_bytree", 0.85)),
                reg_alpha=float(self.params.get("reg_alpha", 0.1)),
                reg_lambda=float(self.params.get("reg_lambda", 2.0)),
                tree_method=str(self.params.get("tree_method", "hist")),
                random_state=self.seed,
                n_jobs=int(self.params.get("n_jobs", -1)),
            )
        except ImportError:
            pass

        try:
            from sklearn.ensemble import HistGradientBoostingRegressor  # type: ignore

            self.backend_name = "sklearn_hgb_fallback"
            return HistGradientBoostingRegressor(
                max_iter=min(n_est, 300),
                max_depth=int(self.params.get("max_depth", 7)),
                learning_rate=float(self.params.get("learning_rate", 0.05)),
                l2_regularization=float(self.params.get("reg_lambda", 2.0)),
                random_state=self.seed,
            )
        except ImportError:
            # 极简本地无 xgboost/sklearn 环境回退：岭回归闭式解
            self.backend_name = "numpy_ridge_fallback"
            return _NumpyRidgeRegressor(alpha=float(self.params.get("reg_lambda", 2.0)))

    def fit(
        self,
        train_graphs: Iterable[Any],
        val_graphs: Optional[Iterable[Any]] = None,
        smoke: bool = False,
    ) -> "XGBoostDescBaseline":
        x_tr, y_tr, _, _, _ = self.featurize_with_targets(train_graphs)
        self.model = self._build_estimator(smoke=smoke)

        if self.backend_name == "xgboost" and val_graphs is not None:
            x_va, y_va, _, _, _ = self.featurize_with_targets(val_graphs)
            if x_va.shape[0] > 0:
                try:
                    self.model.set_params(
                        early_stopping_rounds=int(self.params.get("early_stopping_rounds", 50))
                    )
                    self.model.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
                except TypeError:
                    self.model.fit(x_tr, y_tr)
            else:
                self.model.fit(x_tr, y_tr)
        else:
            self.model.fit(x_tr, y_tr)
        return self

    def predict(self, graphs: Iterable[Any]) -> Dict[str, np.ndarray]:
        if self.model is None:
            raise RuntimeError("XGBoostDescBaseline 尚未调用 fit() 训练。")
        x, n_osda, n_si = self.featurize(graphs)
        y_osda = np.asarray(self.model.predict(x), dtype=np.float64).reshape(-1)
        y_si = (n_osda / np.maximum(n_si, 1.0)) * y_osda
        return {"y_osda": y_osda, "y_si": y_si}

    def save(self, path: PathLike) -> Path:
        payload = pickle.dumps(
            {"model": self.model, "params": self.params, "backend": self.backend_name},
            protocol=4,
        )
        return atomic_write_bytes(path, payload)

    @classmethod
    def load(cls, path: PathLike) -> "XGBoostDescBaseline":
        with Path(path).open("rb") as fh:
            data = pickle.load(fh)
        obj = cls(params=data.get("params", {}))
        obj.model = data["model"]
        obj.backend_name = data.get("backend", "loaded")
        return obj


class _NumpyRidgeRegressor:
    """极简岭回归闭式求解器（仅当本地既无 xgboost 也无 scikit-learn 时用于单测）。"""

    def __init__(self, alpha: float = 2.0) -> None:
        self.alpha = float(alpha)
        self.w: Optional[np.ndarray] = None
        self.bias: float = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray) -> "_NumpyRidgeRegressor":
        x64 = np.asarray(x, dtype=np.float64)
        y64 = np.asarray(y, dtype=np.float64)
        x_mean = x64.mean(axis=0, keepdims=True)
        y_mean = float(y64.mean())
        xc = x64 - x_mean
        yc = y64 - y_mean
        a_mat = xc.T @ xc + self.alpha * np.eye(xc.shape[1])
        self.w = np.linalg.solve(a_mat, xc.T @ yc)
        self.bias = y_mean - float((x_mean @ self.w).item())
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        assert self.w is not None
        return np.asarray(x, dtype=np.float64) @ self.w + self.bias
