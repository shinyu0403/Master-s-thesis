from typing import List, Tuple, Optional, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import distance_matrix
from sklearn.decomposition import PCA
import anndata as ad
import matplotlib.pyplot as plt
import pandas as pd


# ========== 1. 下游基因分數 ==========

def compute_downstream_score(
    adata: ad.AnnData,
    receiver_index,
    gene_list: List[str],
    agg: str = "mean",
) -> torch.Tensor:
    """
    給定 adata、receiver 的 index（通常是 receiver_df.index）、
    和 downstream gene list，回傳每個 spot 的下游活性 (torch.Tensor, shape: (n,))

    agg: "mean" 或 "sum"
    """
    genes_in_data = [g for g in gene_list if g in adata.var_names]
    print("[compute_downstream_score] 實際使用到的下游基因：", genes_in_data)

    if len(genes_in_data) == 0:
        raise ValueError("gene_list 中沒有任何基因出現在 adata.var_names 裡")

    # cells x genes
    expr_down = adata[:, genes_in_data].to_df()
    expr_down = expr_down.loc[receiver_index]

    if agg == "sum":
        g_series = expr_down.sum(axis=1)
    else:
        g_series = expr_down.mean(axis=1)

    g_tensor = torch.tensor(g_series.astype("float32").tolist())  # (n,)
    return g_tensor
# ========== new. 計算 Receiver 周圍的下游基因 =====================================

def spatial_aggregate_downstream(
    g_cell: torch.Tensor,        # (n,)
    coords,                      # (n,2)  可是 numpy / list / torch 都行
    radius: float,
    agg: str = "mean",
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    將每個 spot 的 downstream score (g_cell)
    用空間鄰域半徑 radius 進行 aggregation
    *完全不使用 numpy*
    回傳: g_spatial (n,)
    """
    # 1) g_cell -> (n,)
    g_cell = g_cell.detach().flatten()
    n = g_cell.numel()

    # 2) coords -> torch (n,2)
    if torch.is_tensor(coords):
        XY = coords.detach()
    else:
        # coords 可能是 adata.obsm["spatial"] (numpy array) 或 list
        XY = torch.tensor(coords, dtype=torch.float32)

    if XY.ndim != 2 or XY.size(1) < 2:
        raise ValueError(f"coords shape 不合理：{tuple(XY.shape)}，預期 (n,2+)")

    XY = XY[:, :2].to(torch.float32)

    # 3) device 對齊
    if device is None:
        device = g_cell.device
    g_cell = g_cell.to(device)
    XY = XY.to(device)

    # 4) pairwise distance: (n,n)
    dist = torch.cdist(XY, XY)  # (n,n)

    # 5) adjacency mask by radius: (n,n) bool
    nbr = dist <= float(radius)

    # (可選) 不包含自己：若你想排除自己，把下一行打開
    # nbr.fill_diagonal_(False)

    # 6) aggregation
    # sums: (n,) = sum_k nbr[j,k] * g_cell[k]
    sums = (nbr.to(g_cell.dtype) @ g_cell)

    if agg == "sum":
        return sums

    # mean: sums / counts
    counts = nbr.sum(dim=1).clamp_min(1).to(g_cell.dtype)  # (n,)
    return sums / counts


# ========== 2. 建圖：W_prior, W_final, edge_index, edge_attr, node_feat ==========

def build_graph(
    adata: ad.AnnData,
    sender_mod_all,
    receiver_mod_all,
    downstream_genes: Optional[List[str]],
    max_cutoff: float = 500.0,
    k: int = 12,
    receiver_feature_cols: Optional[List[str]] = None,
    add_edge_downstream: bool = False,
    add_edge_pca: bool = False,
    add_edge_deg: bool = False,
    deg_scores: Optional[np.ndarray] = None,
    pca_components: int = 16,
    downstream_radius: float = 500.0,
    include_wfinal_in_edge_attr: bool = False,
    topology_source: str = "w_final",
) -> Dict[str, torch.Tensor]:

    # ---- 2.1 對齊 index ----
    common = (
        adata.obs_names
        .intersection(sender_mod_all.index)
        .intersection(receiver_mod_all.index)
    )
    adata = adata[common].copy()
    sender_df = sender_mod_all.loc[common]
    receiver_df = receiver_mod_all.loc[common]

    # ✅ 修正：避免 sender_df / receiver_df 變成 Series（1D）
    try:
        import pandas as pd
        if isinstance(sender_df, pd.Series):
            sender_df = sender_df.to_frame()
        if isinstance(receiver_df, pd.Series):
            receiver_df = receiver_df.to_frame()
    except Exception:
        # 若 pandas import 失敗，至少用 ndim 判斷
        if hasattr(sender_df, "ndim") and sender_df.ndim == 1 and hasattr(sender_df, "to_frame"):
            sender_df = sender_df.to_frame()
        if hasattr(receiver_df, "ndim") and receiver_df.ndim == 1 and hasattr(receiver_df, "to_frame"):
            receiver_df = receiver_df.to_frame()

    n = len(common)
    print(f"[build_graph] 對齊後 spot 數: {n}")

    # ---- 2.2 W_prior: S @ R^T (用 sender, receiver 全向量) ----
    S = sender_df.to_numpy()
    R = receiver_df.to_numpy()

    # ✅ 修正：保證 S/R 至少是 2D，避免 W_prior 變成 1D 或 scalar
    if S.ndim == 1:
        S = S.reshape(-1, 1)
    if R.ndim == 1:
        R = R.reshape(-1, 1)

    W_prior = S @ R.T  # (n,n) 理論上一定成立

    # ---- 2.3 距離矩陣 + 門檻 ----
    XY = adata.obsm["spatial"]
    # ✅ 修正：保證 XY 是 (n,2)
    if hasattr(XY, "shape") and len(XY.shape) == 2 and XY.shape[1] >= 2:
        XY = XY[:, :2]
    else:
        raise ValueError(f"adata.obsm['spatial'] shape 不合理：{getattr(XY, 'shape', None)}，預期 (n,2)")

    dis_mat = distance_matrix(XY, XY)  # (n,n)

    mask_comm = (dis_mat <= max_cutoff)
    np.fill_diagonal(mask_comm, False)
    W_prior = np.where(mask_comm, W_prior, 0.0)

    # ✅ 防呆：確認 shape 正確，避免後面 D[i,j]/W_prior[i,j] 爆 IndexError
    if not (hasattr(W_prior, "shape") and len(W_prior.shape) == 2 and W_prior.shape[0] == n and W_prior.shape[1] == n):
        raise ValueError(f"W_prior shape 不對：{getattr(W_prior, 'shape', None)}，預期是 ({n},{n})")
    if not (hasattr(dis_mat, "shape") and len(dis_mat.shape) == 2 and dis_mat.shape[0] == n and dis_mat.shape[1] == n):
        raise ValueError(f"dis_mat shape 不對：{getattr(dis_mat, 'shape', None)}，預期是 ({n},{n})")

    W_prior_t = torch.tensor(W_prior, dtype=torch.float32)

    # ---- 2.4 downstream gene -> gain -> W_final ----
    g_tensor = None
    use_downstream = downstream_genes is not None and len(downstream_genes) > 0

    if not use_downstream:
        print("[build_graph] downstream_genes is None/empty -> 不做 gain 調權，W_final = W_prior")
        W_final_t = W_prior_t.clone()
    else:
        g_cell = compute_downstream_score(
            adata,
            receiver_df.index,
            downstream_genes,
            agg="mean",
        )

        g_tensor = spatial_aggregate_downstream(
            g_cell=g_cell,
            coords=adata.obsm["spatial"],
            radius=downstream_radius,
            agg="mean",
            device=None,
        )

        g_mean = g_tensor.mean()
        g_std = g_tensor.std(unbiased=False)
        g_z = (g_tensor - g_mean) / (g_std + 1e-8)

        beta = 1.0
        gain = 1.0 / (1.0 + torch.exp(-beta * g_z))

        gain_row = gain.unsqueeze(0)
        W_final_t = W_prior_t * gain_row

    if add_edge_downstream and g_tensor is None:
        raise ValueError("add_edge_downstream=True 時，downstream_genes 不能是 None 或空 list")

    if add_edge_deg:
        if deg_scores is None:
            raise ValueError("add_edge_deg=True 時，deg_scores 不可為 None")
        deg_scores = np.asarray(deg_scores, dtype=float)
        if deg_scores.shape[0] != n:
            raise ValueError(f"deg_scores 長度 {deg_scores.shape[0]} 與 spot 數 {n} 不符")

    # ---- PCA (可選) ----
    X_pca = None
    if add_edge_pca:
        X = adata.X
        if not isinstance(X, np.ndarray):
            X = X.toarray()
        pca = PCA(n_components=min(pca_components, X.shape[1]))
        X_pca = pca.fit_transform(X).astype("float32")
        print(f"[build_graph] PCA 完成, dim = {X_pca.shape[1]}")

    # ---- 2.5 用哪個矩陣決定 topology ----
    if topology_source == "w_final":
        W_for_topology = W_final_t
    elif topology_source == "w_prior":
        W_for_topology = W_prior_t
    else:
        raise ValueError("topology_source 只能是 'w_final' 或 'w_prior'")

    edge_i, edge_j = [], []
    for i in range(n):
        row = W_for_topology[i]
        vals, idx = torch.topk(row, min(k, n))
        mask = vals > 0
        idx = idx[mask]
        edge_i.extend([i] * idx.numel())
        edge_j.extend(idx.tolist())

    edge_index = torch.stack(
        [
            torch.tensor(edge_i, dtype=torch.long),
            torch.tensor(edge_j, dtype=torch.long),
        ],
        dim=0
    )

    # ---- 2.6 edge_attr（乾淨版：預設不放 W_final，避免 leakage）----
    D = dis_mat

    s_path = sender_df[[c for c in sender_df.columns if c.endswith("signaling")]].sum(axis=1).values
    r_path = receiver_df[[c for c in receiver_df.columns if c.endswith("signaling")]].sum(axis=1).values

    edge_feats: List[List[float]] = []
    for (i, j) in edge_index.T.tolist():
        feats = [
            float(D[i, j]),
            float(W_prior[i, j]),
        ]

        # ⚠️ 預設不放 W_final，避免把答案塞回 input
        if include_wfinal_in_edge_attr:
            feats.append(float(W_final_t[i, j]))

        feats.extend([
            float(s_path[i]),
            float(r_path[j]),
        ])

        if add_edge_downstream and g_tensor is not None:
            feats.append(float(g_tensor[j]))

        if add_edge_pca and X_pca is not None:
            diff = X_pca[i] - X_pca[j]
            pca_dist = float(np.sqrt((diff * diff).sum()))
            feats.append(pca_dist)

        if add_edge_deg and deg_scores is not None:
            feats.append(float(abs(deg_scores[i] - deg_scores[j])))

        edge_feats.append(feats)

    edge_attr_np = np.array(edge_feats, dtype=float)
    edge_attr = torch.tensor(edge_attr_np, dtype=torch.float32)

    # ===== edge feature names =====
    edge_feature_names = [
        "distance",
        "W_prior",
    ]

    if include_wfinal_in_edge_attr:
        edge_feature_names.append("W_final")

    edge_feature_names.extend([
        "sender_pathway_sum",
        "receiver_pathway_sum",
    ])

    if add_edge_downstream and g_tensor is not None:
        edge_feature_names.append("receiver_downstream_score")

    if add_edge_pca and X_pca is not None:
        edge_feature_names.append("pca_distance")

    if add_edge_deg and deg_scores is not None:
        edge_feature_names.append("deg_difference")

    print("edge_attr dim:", edge_attr.shape[1])
    print("edge_feature_names:", edge_feature_names)

    assert len(edge_feature_names) == edge_attr.shape[1], \
        f"feature_names 數量 {len(edge_feature_names)} != edge_attr dim {edge_attr.shape[1]}"

    # ---- 2.7 node_feat ----
    sender_tot = sender_df[[c for c in sender_df.columns if "total" in c]].sum(axis=1)
    receiver_tot = receiver_df[[c for c in receiver_df.columns if "total" in c]].sum(axis=1)

    sender_tot_t = torch.tensor(sender_tot.astype("float32").tolist()).unsqueeze(1)
    receiver_tot_t = torch.tensor(receiver_tot.astype("float32").tolist()).unsqueeze(1)
    node_scalar_feat = torch.cat([sender_tot_t, receiver_tot_t], dim=1)

    if receiver_feature_cols is None:
        receiver_feature_cols = [
            c for c in receiver_df.columns
            if c.startswith("r-") and ("total" not in c) and ("signaling" not in c)
        ]
        print("[build_graph] 自動選用 receiver_feature_cols 數量:", len(receiver_feature_cols))
    else:
        missing = [c for c in receiver_feature_cols if c not in receiver_df.columns]
        if len(missing) > 0:
            raise ValueError(f"receiver_feature_cols 中有欄位不在 receiver_df：{missing}")

    if len(receiver_feature_cols) > 0:
        receiver_feat_np = receiver_df[receiver_feature_cols].astype("float32").values
        receiver_feat = torch.tensor(receiver_feat_np, dtype=torch.float32)
    else:
        receiver_feat = torch.zeros((n, 0), dtype=torch.float32)

    node_feat = torch.cat([node_scalar_feat, receiver_feat], dim=1)
    node_feature_names = ["sender_total", "receiver_total"] + list(receiver_feature_cols)

    # ---- 2.8 y_edge：仍然用 W_final，讓模型學會從其他特徵重建它 ----
    y_edge = W_final_t[edge_index[0], edge_index[1]].detach().cpu().to(torch.float32)

    return {
        "adata": adata,
        "sender_df": sender_df,
        "receiver_df": receiver_df,
        "x": node_feat,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "y_edge": y_edge,
        "W_prior": W_prior_t,
        "W_final": W_final_t,
        "receiver_feat": receiver_feat,
        "receiver_feature_cols": receiver_feature_cols,

        # 新增
        "edge_feature_names": edge_feature_names,
        "node_feature_names": node_feature_names,
    }


# ========== 3. Edge-aware GAT 模型 ==========

class EdgeAwareGATLayer(nn.Module):
    def __init__(self, in_dim, edge_dim, out_dim, attn_dim=64):
        super().__init__()
        self.lin_src = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_edge = nn.Linear(edge_dim, out_dim, bias=False)
        self.attn = nn.Linear(3 * out_dim, attn_dim, bias=True)
        self.attn_out = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index
        h_src_all = self.lin_src(x)
        h_dst_all = self.lin_dst(x)
        h_i = h_src_all[src]
        h_j = h_dst_all[dst]
        h_e = self.lin_edge(edge_attr)

        z = torch.cat([h_i, h_j, h_e], dim=-1)
        a = torch.tanh(self.attn(z))
        alpha_raw = self.attn_out(a).squeeze(-1)   # (E,)

        msg = h_j * alpha_raw.unsqueeze(-1)        # (E,d)
        out = x.new_zeros(x.size(0), h_j.size(1))  # (n,d)
        out.index_add_(0, dst, msg)                # 聚合到 receiver 端

        return out, alpha_raw


class EdgeAwareGAT(nn.Module):
    def __init__(self, in_dim, edge_dim, hid=64, out=64):
        super().__init__()
        self.g1 = EdgeAwareGATLayer(in_dim, edge_dim, hid)
        self.g2 = EdgeAwareGATLayer(hid, edge_dim, out)
        self.readout = nn.Linear(out, out)

    def forward(self, x, edge_index, edge_attr):
        h1, a1 = self.g1(x, edge_index, edge_attr)
        h1 = F.elu(h1)
        h2, a2 = self.g2(h1, edge_index, edge_attr)
        h2 = F.elu(h2)
        g = self.readout(h2).mean(0)
        return h2, (a1, a2), g


# ========== 4. 訓練函式 ==========

def train_edge_aware_gat(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    y_edge: torch.Tensor,
    hid: int = 64,
    out: int = 64,
    epochs: int = 800,
    lr: float = 1e-5,
    weight_decay: float = 1e-4,
    device: Optional[torch.device] = None,
) -> Tuple[EdgeAwareGAT, torch.Tensor]:
    """
    用弱監督 (用 W_final 對應的 y_edge) 訓練 EdgeAwareGAT，
    回傳 (model, edge_score_t)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x = x.to(device)
    ei = edge_index.to(device)
    ea = edge_attr.to(device)
    y = y_edge.to(device)

    # 0-1 normalize target
    y = (y - y.min()) / (y.max() - y.min() + 1e-8)

    model = EdgeAwareGAT(
        in_dim=x.shape[1],
        edge_dim=ea.shape[1],
        hid=hid,
        out=out
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    for step in range(epochs):
        model.train()
        opt.zero_grad()
        _, (a1, a2), _ = model(x, ei, ea)
        pred = (a2 - a2.min()) / (a2.max() - a2.min() + 1e-8)
        loss = F.mse_loss(pred, y)
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"[train_edge_aware_gat] step {step}, loss {loss.item():.4f}")

    # 推論得到最終 edge_score
    with torch.no_grad():
        _, (a1, a2), _ = model(x, ei, ea)
        edge_score_t = (a2 - a2.min()) / (a2.max() - a2.min() + 1e-8)
        edge_score_t = edge_score_t.detach().cpu()

    return model, edge_score_t


# ========== 5. 一行就能跑完的高階 API ==========

def run_graph_attention_gnn(
    adata: ad.AnnData,
    sender_mod_all,
    receiver_mod_all,
    downstream_genes: Optional[List[str]],
    max_cutoff: float = 500.0,
    k: int = 12,
    hid: int = 64,
    out: int = 64,
    epochs: int = 800,
    lr: float = 1e-5,
    weight_decay: float = 1e-4,
    save_path: Optional[str] = None,
    receiver_feature_cols: Optional[List[str]] = None,
    add_edge_downstream: bool = False,
    add_edge_pca: bool = False,
    add_edge_deg: bool = False,
    deg_scores: Optional[np.ndarray] = None,
    pca_components: int = 16,
    downstream_radius: float = 100.0,
    include_wfinal_in_edge_attr: bool = False,
    topology_source: str = "w_final",
) -> Dict[str, object]:
    """
    高階 API：
      直接輸入 adata / sender_mod_all / receiver_mod_all / downstream_genes
      就會：
        1. 建圖 (W_prior, W_final, edge_index, edge_attr, node_feat)
           - node_feat: [sender_total, receiver_total, 各 Receiver 分數向量]
           - edge_attr: 基本 5 維 + (可選) downstream / PCA / DEG
        2. 訓練 EdgeAwareGAT
        3. 輸出 edge_score_t 等
    """

    graph = build_graph(
        adata=adata,
        sender_mod_all=sender_mod_all,
        receiver_mod_all=receiver_mod_all,
        downstream_genes=downstream_genes,
        max_cutoff=max_cutoff,
        k=k,
        receiver_feature_cols=receiver_feature_cols,
        add_edge_downstream=add_edge_downstream,
        add_edge_pca=add_edge_pca,
        add_edge_deg=add_edge_deg,
        deg_scores=deg_scores,
        pca_components=pca_components,
        downstream_radius=downstream_radius,
        include_wfinal_in_edge_attr=include_wfinal_in_edge_attr,
        topology_source=topology_source,
    )

    model, edge_score_t = train_edge_aware_gat(
        x=graph["x"],
        edge_index=graph["edge_index"],
        edge_attr=graph["edge_attr"],
        y_edge=graph["y_edge"],
        hid=hid,
        out=out,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
    )

    if save_path is not None:
        torch.save(
            {
                "edge_index": graph["edge_index"].detach().cpu(),
                "edge_score": edge_score_t,
            },
            save_path,
        )
        print(f"[run_graph_attention_gnn] edge scores saved to {save_path}")

    return {
        "model": model,
        "edge_index": graph["edge_index"],
        "edge_attr": graph["edge_attr"],
        "node_feat": graph["x"],
        "edge_score": edge_score_t,
        "adata": graph["adata"],
        "sender_df": graph["sender_df"],
        "receiver_df": graph["receiver_df"],
        "receiver_feat": graph["receiver_feat"],
        "receiver_feature_cols": graph["receiver_feature_cols"],
        "edge_feature_names": graph["edge_feature_names"],
        "node_feature_names": graph["node_feature_names"],
        "y_edge": graph["y_edge"],
    }
# =============================重要性分析=====================================

def summarize_top_edges(result, topk=20):
    edge_index = result["edge_index"].cpu()
    edge_attr = result["edge_attr"].cpu()
    edge_score = result["edge_score"].cpu()
    adata = result["adata"]
    edge_feature_names = result.get("edge_feature_names", [])

    src = edge_index[0]
    dst = edge_index[1]
    scores = edge_score

    _, sorted_idx = torch.sort(scores, descending=True)

    topk = min(topk, scores.size(0))
    order = sorted_idx[:topk]

    # 建立 feature name -> column index 對照
    feat_idx = {name: i for i, name in enumerate(edge_feature_names)}

    rows = []
    for rank, idx in enumerate(order):
        idx = int(idx)
        i = int(src[idx])
        j = int(dst[idx])

        row = {
            "edge_rank": rank + 1,
            "sender_idx": i,
            "receiver_idx": j,
            "sender_spot": adata.obs_names[i],
            "receiver_spot": adata.obs_names[j],
            "edge_score": float(scores[idx]),
        }

        # 只有存在的 feature 才加進來
        for feat_name in edge_feature_names:
            row[feat_name] = float(edge_attr[idx, feat_idx[feat_name]])

        # 額外補一個真正的 W_final（從 y_edge 取，比較安全）
        if "y_edge" in result:
            row["W_final_target"] = float(result["y_edge"][idx])

        rows.append(row)

    return pd.DataFrame(rows)

def evaluate_edge_prediction(
    model,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    y_edge: torch.Tensor,
    device: Optional[torch.device] = None,
) -> float:
    """
    評估模型對 edge target 的重建 loss
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    x = x.to(device)
    edge_index = edge_index.to(device)
    edge_attr = edge_attr.to(device)
    y = y_edge.to(device)

    y = (y - y.min()) / (y.max() - y.min() + 1e-8)

    with torch.no_grad():
        _, (_, a2), _ = model(x, edge_index, edge_attr)
        pred = (a2 - a2.min()) / (a2.max() - a2.min() + 1e-8)
        loss = F.mse_loss(pred, y).item()

    return loss


def permutation_importance_edge_attr(
    model,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    y_edge: torch.Tensor,
    feature_names: Optional[List[str]] = None,
    n_repeat: int = 10,
    device: Optional[torch.device] = None,
) -> pd.DataFrame:
    """
    對 edge_attr 每一維做 permutation importance
    """
    if device is None:
        device = next(model.parameters()).device

    base_loss = evaluate_edge_prediction(
        model=model,
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y_edge=y_edge,
        device=device,
    )

    edge_attr_cpu = edge_attr.detach().cpu()
    n_feat = edge_attr_cpu.size(1)

    if feature_names is None:
        feature_names = [f"edge_attr_{i}" for i in range(n_feat)]

    if len(feature_names) != n_feat:
        raise ValueError(
            f"feature_names 長度 {len(feature_names)} 與 edge_attr 維度 {n_feat} 不一致"
        )

    rows = []

    for f in range(n_feat):
        perm_losses = []

        for _ in range(n_repeat):
            perm_attr = edge_attr_cpu.clone()
            perm_idx = torch.randperm(perm_attr.size(0))
            perm_attr[:, f] = perm_attr[perm_idx, f]

            loss_perm = evaluate_edge_prediction(
                model=model,
                x=x,
                edge_index=edge_index,
                edge_attr=perm_attr,
                y_edge=y_edge,
                device=device,
            )
            perm_losses.append(loss_perm)

        perm_losses_t = torch.tensor(perm_losses, dtype=torch.float32)

        rows.append({
            "feature": feature_names[f],
            "base_loss": float(base_loss),
            "perm_loss_mean": float(perm_losses_t.mean()),
            "perm_loss_std": float(perm_losses_t.std(unbiased=False)),
            "importance_gain": float(perm_losses_t.mean() - base_loss),
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("importance_gain", ascending=False).reset_index(drop=True)
    return df


def permutation_importance_node_feat(
    model,
    x: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    y_edge: torch.Tensor,
    feature_names: Optional[List[str]] = None,
    n_repeat: int = 10,
    device: Optional[torch.device] = None,
) -> pd.DataFrame:
    """
    對 node feature 每一維做 permutation importance
    """
    if device is None:
        device = next(model.parameters()).device

    base_loss = evaluate_edge_prediction(
        model=model,
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y_edge=y_edge,
        device=device,
    )

    x_cpu = x.detach().cpu()
    n_feat = x_cpu.size(1)

    if feature_names is None:
        feature_names = [f"node_feat_{i}" for i in range(n_feat)]

    if len(feature_names) != n_feat:
        raise ValueError(
            f"feature_names 長度 {len(feature_names)} 與 node feature 維度 {n_feat} 不一致"
        )

    rows = []

    for f in range(n_feat):
        perm_losses = []

        for _ in range(n_repeat):
            x_perm = x_cpu.clone()
            perm_idx = torch.randperm(x_perm.size(0))
            x_perm[:, f] = x_perm[perm_idx, f]

            loss_perm = evaluate_edge_prediction(
                model=model,
                x=x_perm,
                edge_index=edge_index,
                edge_attr=edge_attr,
                y_edge=y_edge,
                device=device,
            )
            perm_losses.append(loss_perm)

        perm_losses_t = torch.tensor(perm_losses, dtype=torch.float32)

        rows.append({
            "feature": feature_names[f],
            "base_loss": float(base_loss),
            "perm_loss_mean": float(perm_losses_t.mean()),
            "perm_loss_std": float(perm_losses_t.std(unbiased=False)),
            "importance_gain": float(perm_losses_t.mean() - base_loss),
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("importance_gain", ascending=False).reset_index(drop=True)
    return df


def plot_permutation_importance(
    df: pd.DataFrame,
    topk: int = 10,
    title: str = "Permutation Importance",
    figsize=(8, 5),
    save_path: Optional[str] = None,
):
    """
    畫單張 permutation importance bar plot
    """
    plot_df = df.head(topk).copy()
    plot_df = plot_df.iloc[::-1]

    plt.figure(figsize=figsize)
    plt.barh(
        plot_df["feature"],
        plot_df["importance_gain"],
        xerr=plot_df["perm_loss_std"],
    )
    plt.xlabel("Increase in MSE after permutation")
    plt.ylabel("Feature")
    plt.title(title)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


def plot_edge_node_importance_figure(
    edge_df: pd.DataFrame,
    node_df: pd.DataFrame,
    edge_topk: int = 8,
    node_topk: int = 8,
    figsize=(12, 5),
    save_path: Optional[str] = None,
):
    """
    左圖: edge_attr importance
    右圖: node_feat importance
    """
    edge_plot_df = edge_df.head(edge_topk).copy().iloc[::-1]
    node_plot_df = node_df.head(node_topk).copy().iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    axes[0].barh(
        edge_plot_df["feature"],
        edge_plot_df["importance_gain"],
        xerr=edge_plot_df["perm_loss_std"],
    )
    axes[0].set_xlabel("Increase in MSE")
    axes[0].set_ylabel("Edge features")
    axes[0].set_title("Edge Attribute Importance")

    axes[1].barh(
        node_plot_df["feature"],
        node_plot_df["importance_gain"],
        xerr=node_plot_df["perm_loss_std"],
    )
    axes[1].set_xlabel("Increase in MSE")
    axes[1].set_ylabel("Node features")
    axes[1].set_title("Node Feature Importance")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


def run_permutation_importance_analysis(
    result: Dict[str, object],
    edge_n_repeat: int = 10,
    node_n_repeat: int = 10,
    edge_topk_plot: int = 8,
    node_topk_plot: int = 8,
    csv_prefix: Optional[str] = None,
    fig_prefix: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """
    一次完成：
      1. edge_attr permutation importance
      2. node_feat permutation importance
      3. 畫圖
      4. 存 csv / png
    """
    model = result["model"]
    x = result["node_feat"]
    edge_index = result["edge_index"]
    edge_attr = result["edge_attr"]
    y_edge = result["y_edge"]

    edge_feature_names = result.get("edge_feature_names", None)
    node_feature_names = result.get("node_feature_names", None)

    edge_df = permutation_importance_edge_attr(
        model=model,
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y_edge=y_edge,
        feature_names=edge_feature_names,
        n_repeat=edge_n_repeat,
    )

    node_df = permutation_importance_node_feat(
        model=model,
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y_edge=y_edge,
        feature_names=node_feature_names,
        n_repeat=node_n_repeat,
    )

    print("\n[Edge Attribute Importance]")
    print(edge_df)

    print("\n[Node Feature Importance]")
    print(node_df)

    plot_permutation_importance(
        edge_df,
        topk=edge_topk_plot,
        title="Edge Attribute Permutation Importance",
        save_path=None if fig_prefix is None else f"{fig_prefix}_edge_importance.png",
    )

    plot_permutation_importance(
        node_df,
        topk=node_topk_plot,
        title="Node Feature Permutation Importance",
        save_path=None if fig_prefix is None else f"{fig_prefix}_node_importance.png",
    )

    plot_edge_node_importance_figure(
        edge_df=edge_df,
        node_df=node_df,
        edge_topk=edge_topk_plot,
        node_topk=node_topk_plot,
        save_path=None if fig_prefix is None else f"{fig_prefix}_combined_importance.png",
    )

    if csv_prefix is not None:
        edge_df.to_csv(f"{csv_prefix}_edge_importance.csv", index=False)
        node_df.to_csv(f"{csv_prefix}_node_importance.csv", index=False)

    return {
        "edge_importance_df": edge_df,
        "node_importance_df": node_df,
    }
    
# =============================接力網路=======================================

def compute_lr_relay(res, lr_A: str, lr_B: str, top_k: int = 200):
    """
    計算兩個 LR 的兩跳接力 (i->j->k) 分數
    回傳 top_k 個最高的 relay 路徑
    """

    edge_ix = res["edge_index"]
    edge_sc = res["edge_score"]
    sender_df   = res["sender_df"]
    receiver_df = res["receiver_df"]

    # 欄位名稱
    sA = "s-" + lr_A
    rA = "r-" + lr_A
    sB = "s-" + lr_B
    rB = "r-" + lr_B

    for col in [sA, rA, sB, rB]:
        if col not in sender_df.columns and col not in receiver_df.columns:
            raise ValueError(f"找不到欄位：{col}")

    # 取出 sender/receiver 分數 (torch)
    sA_val = torch.tensor(sender_df[sA].astype("float32").tolist())
    rA_val = torch.tensor(receiver_df[rA].astype("float32").tolist())
    sB_val = torch.tensor(sender_df[sB].astype("float32").tolist())
    rB_val = torch.tensor(receiver_df[rB].astype("float32").tolist())

    src = edge_ix[0]
    dst = edge_ix[1]
    w   = edge_sc

    # 每條邊對應的 LR_A 和 LR_B 權重
    wA = w * sA_val[src] * rA_val[dst]   # 第一段 A
    wB = w * sB_val[src] * rB_val[dst]   # 第二段 B

    # 建立 j 的 in/out edge map
    E = src.size(0)
    in_edges  = [[] for _ in range(len(sA_val))]
    out_edges = [[] for _ in range(len(sA_val))]

    for e in range(E):
        i = src[e].item()
        j = dst[e].item()
        out_edges[i].append(e)
        in_edges[j].append(e)

    # 計算 i→j→k
    relay_list = []

    for j in range(len(in_edges)):
        for e1 in in_edges[j]:
            i = src[e1].item()
            for e2 in out_edges[j]:
                k = dst[e2].item()

                score = wA[e1] * wB[e2]
                if score > 0:
                    relay_list.append((i, j, k, score.item()))

    # 依 relay_score 排序並取 top_k
    relay_list.sort(key=lambda x: x[3], reverse=True)
    return relay_list[:top_k]

def find_topk_relay_pairs(
    res,
    k_pairs: int = 10,
    paths_per_pair: int = 50,
):
    """
    維持舊版暴力作法：
      對所有 (LR_A, LR_B) 呼叫 compute_lr_relay，
      只是把「只留一個最佳 pair」改成「留前 k_pairs 名」。

    回傳：
      List[{
        "lr_A": str,
        "lr_B": str,
        "best_score": float,        # 這組 LR 的最大 relay score
        "relay_paths": List[(i,j,k,score)]  # compute_lr_relay 回傳的 paths_per_pair 條路徑
      }]  依 best_score 由大到小排序
    """
    sender_df = res["sender_df"]

    # 所有 LR 名稱（去掉 's-'）
    lr_names = [c[2:] for c in sender_df.columns if c.startswith("s-")]

    top_list = []  # 會存成 [(best_score, lr_A, lr_B, relay_paths), ...]

    for A in lr_names:
        for B in lr_names:
            if A == B:
                continue

            # 計算這一組的所有接力路徑（最多 paths_per_pair 條）
            relay_paths = compute_lr_relay(res, A, B, top_k=paths_per_pair)

            if not relay_paths:
                continue

            best_score = relay_paths[0][3]  # 第一個就是最大分數

            # 放進排行榜
            top_list.append((best_score, A, B, relay_paths))

            # 若超過 k_pairs，就砍掉目前分數最小的一個
            if len(top_list) > k_pairs:
                top_list.sort(key=lambda x: x[0], reverse=True)
                top_list = top_list[:k_pairs]

    # 最終依分數排好並轉成比較好讀的 dict 格式
    top_list.sort(key=lambda x: x[0], reverse=True)

    results = []
    for score, A, B, paths in top_list:
        results.append({
            "lr_A": A,
            "lr_B": B,
            "best_score": score,
            "relay_paths": paths,  # [(i,j,k,score), ...]
        })

    return results


# ======================= 畫圖 ====================================


def plot_relay_pair(res, relay_entry, max_paths: int = 500):
    """
    res          : 你的 result / res_no_total
    relay_entry  : top_relays 裡的一個元素
                   { "lr_A", "lr_B", "best_score", "relay_paths" }
    max_paths    : 最多畫多少條接力路徑
    """
    adata = res["adata"]
    coords = torch.tensor(adata.obsm["spatial"], dtype=torch.float32)

    lr_A = relay_entry["lr_A"]
    lr_B = relay_entry["lr_B"]
    paths = relay_entry["relay_paths"][:max_paths]  # 只取前幾條

    # 先把所有 score 拿出來做 0–1 正規化，調整線寬/透明度
    scores = torch.tensor([p[3] for p in paths], dtype=torch.float32)
    s_min, s_max = scores.min(), scores.max()
    s_norm = (scores - s_min) / (s_max - s_min + 1e-8)

    plt.figure(figsize=(6, 6))

    # 背景：所有 spot
    plt.scatter(
        coords[:, 0].tolist(),
        coords[:, 1].tolist(),
        s=5,
        alpha=0.15,
        color="gray"
    )

    # 逐條畫接力路徑
    for (i, j, k, score), s in zip(paths, s_norm.tolist()):
        x1, y1 = coords[i].tolist()
        x2, y2 = coords[j].tolist()
        x3, y3 = coords[k].tolist()

        # 第一段：上游 LR_A，藍色
        plt.annotate(
            "",
            xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>",
                lw=0.5 + 2.5 * s,
                alpha=0.2 + 0.6 * s,
                color="blue"
            )
        )

        # 第二段：下游 LR_B，紅色
        plt.annotate(
            "",
            xy=(x3, y3), xytext=(x2, y2),
            arrowprops=dict(
                arrowstyle="-|>",
                lw=0.5 + 2.5 * s,
                alpha=0.2 + 0.6 * s,
                color="red"
            )
        )

    plt.gca().set_aspect("equal")
    plt.title(f"{lr_A} → {lr_B} relay (top {len(paths)} paths)")
    plt.tight_layout()
    plt.show()



    
def plot_global_network(res, top_frac: float = 0.2):
    adata   = res["adata"]
    edge_ix = res["edge_index"]
    edge_sc = res["edge_score"]

    # 座標 (n,2) 轉成 torch
    coords = torch.tensor(adata.obsm["spatial"], dtype=torch.float32)

    src = edge_ix[0]
    dst = edge_ix[1]
    w   = edge_sc

    # 只畫 top_frac 最強的邊
    thr = torch.quantile(w, 1 - top_frac)
    mask = w >= thr

    src_sel = src[mask]
    dst_sel = dst[mask]
    w_sel   = w[mask]
    w_norm  = (w_sel - w_sel.min()) / (w_sel.max() - w_sel.min() + 1e-8)

    plt.figure(figsize=(6, 6))
    plt.scatter(
        coords[:, 0].tolist(), coords[:, 1].tolist(),
        s=5, alpha=0.15
    )

    for i, j, s in zip(src_sel.tolist(), dst_sel.tolist(), w_norm.tolist()):
        x1, y1 = coords[i].tolist()
        x2, y2 = coords[j].tolist()
        plt.annotate(
            "",
            xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", lw=0.4 + 2.6 * s, alpha=0.15 + 0.7 * s)
        )

    plt.gca().set_aspect("equal")
    plt.title("Global MuSIC–GNN communication (top {:.0%} edges)".format(top_frac))
    plt.gca().invert_yaxis()
    plt.show()




def _to_list(x):
    """把 tensor / numpy array / list 統一轉成 Python list。"""
    if torch.is_tensor(x):
        return x.detach().cpu().tolist()
    if hasattr(x, "tolist"):
        return x.tolist()
    return list(x)


def _to_tensor1d(x):
    """確保是一維 torch.Tensor，方便做 quantile / 遮罩。"""
    if torch.is_tensor(x):
        return x.detach().flatten()
    return torch.tensor(x).flatten()


def plot_topk_edges_spatial_from_result(
    res,
    top_k: int = 500,
    top_frac: float = 1.0,
    title: str = "Top communication edges (spatial)",
):
    """
    直接吃 run_graph_attention_gnn 的 result，畫出空間上的最強邊。

    參數
    ----
    res      : run_graph_attention_gnn(...) 的回傳 dict（或 res_no_total）
    top_k    : 先取 edge_score 前 top_k 條邊
    top_frac : 在 top_k 之中再取分數前 top_frac（0~1），預設 1.0 表示全畫
    title    : 圖片標題
    """

    adata = res["adata"]
    ei = res["edge_index"]           # (2, E)
    edge_score = res["edge_score"]   # (E,)

    # 1) 先取 top_k
    E = edge_score.numel()
    k = min(top_k, E)
    values, indices = torch.topk(edge_score, k)

    ei_k = ei[:, indices]           # (2, k)
    score_k = edge_score[indices]   # (k,)

    # 2) 再依 top_frac 做一次分位數門檻
    src = _to_list(ei_k[0])
    dst = _to_list(ei_k[1])
    score_t = _to_tensor1d(score_k)

    if top_frac < 1.0:
        thr = torch.quantile(score_t, torch.tensor(1.0 - top_frac))
        mask = (score_t >= thr)
        src = [s for s, m in zip(src, _to_list(mask)) if m]
        dst = [d for d, m in zip(dst, _to_list(mask)) if m]
        score_t = score_t[mask]

    # 3) 正規化分數 0–1 → 畫線寬/透明度
    smin = float(score_t.min())
    smax = float(score_t.max())
    sco_n = [
        (float(v) - smin) / (smax - smin + 1e-8)
        for v in _to_list(score_t)
    ]

    # 4) 轉座標為 list
    XY_list = _to_list(adata.obsm["spatial"])

    # 5) 畫圖
    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(
        [p[0] for p in XY_list],
        [p[1] for p in XY_list],
        s=6,
        alpha=0.35
    )
    ax.invert_yaxis()  # 與你之前的空間圖座標一致（向下為正）

    for i, j, s in zip(src, dst, sco_n):
        x1, y1 = XY_list[i]
        x2, y2 = XY_list[j]
        ax.annotate(
            "",
            xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>",
                lw=0.6 + 2.8 * s,
                alpha=0.8 + 0.2 * s
            )
        )

    ax.set_aspect("equal")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()




