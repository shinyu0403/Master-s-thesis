import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import numpy as np
import textwrap

def aggregate_spot_to_celltype_communication(
    result,
    cluster_col="cluster",
    score_col_name="edge_score",
    agg="sum",
):
    """
    將 GNN 的 spot-level edges 聚合成 cluster-level communication matrix.

    result:
        run_graph_attention_gnn(...) 回傳的 dict

    cluster_col:
        adata.obs 中的 cluster/celltype 欄位名稱

    agg:
        "sum"  : cluster間總通訊量
        "mean" : cluster間平均通訊量
        "count": cluster間edge數量
    """

    adata = result["adata"]
    edge_index = result["edge_index"].cpu()
    edge_score = result["edge_score"].cpu()

    if cluster_col not in adata.obs.columns:
        raise ValueError(f"{cluster_col} 不在 adata.obs 中，目前欄位有：{list(adata.obs.columns)}")

    cluster_labels = adata.obs[cluster_col].astype(str).values

    src = edge_index[0]
    dst = edge_index[1]

    rows = []
    for e in range(edge_index.shape[1]):
        i = int(src[e])
        j = int(dst[e])

        rows.append({
            "sender_cluster": cluster_labels[i],
            "receiver_cluster": cluster_labels[j],
            score_col_name: float(edge_score[e]),
        })

    edge_df = pd.DataFrame(rows)

    if agg == "sum":
        comm_df = edge_df.groupby(
            ["sender_cluster", "receiver_cluster"]
        )[score_col_name].sum().reset_index()
    elif agg == "mean":
        comm_df = edge_df.groupby(
            ["sender_cluster", "receiver_cluster"]
        )[score_col_name].mean().reset_index()
    elif agg == "count":
        comm_df = edge_df.groupby(
            ["sender_cluster", "receiver_cluster"]
        )[score_col_name].count().reset_index()
    else:
        raise ValueError("agg 只能是 'sum', 'mean', 或 'count'")

    clusters = sorted(np.unique(cluster_labels))

    mat = pd.DataFrame(
        0.0,
        index=clusters,
        columns=clusters,
    )

    for _, row in comm_df.iterrows():
        s = row["sender_cluster"]
        r = row["receiver_cluster"]
        mat.loc[s, r] = row[score_col_name]

    return mat, edge_df


def plot_cluster_communication_circle(
    comm_mat,
    top_frac=0.3,
    title="Cell-type communication",
    self_loop=True,
    figsize=(11, 11),          # 稍微放大畫布，給長文字留出空間
    node_size_scale=5000,      # 基礎最大節點大小
    font_size=14,
    edge_alpha=0.8,
    layout_k=0.5,              # 控制節點圓圈的半徑大小
    seed=42,
):
    # ---- 1. 建 graph ----
    G = nx.DiGraph()
    for i in comm_mat.index:
        for j in comm_mat.columns:
            w = comm_mat.loc[i, j]
            if w > 0:
                if (i != j) or self_loop:
                    G.add_edge(i, j, weight=w)

    # ---- 2. 取 top edges ----
    weights = np.array([d["weight"] for _, _, d in G.edges(data=True)])
    if len(weights) == 0:
        print("No edges to plot")
        return G

    threshold = np.quantile(weights, 1 - top_frac)

    G2 = nx.DiGraph()
    for u, v, d in G.edges(data=True):
        if d["weight"] >= threshold:
            G2.add_edge(u, v, weight=d["weight"])

    # ---- 3. 畫圖與佈局設定 ----
    fig, ax = plt.subplots(figsize=figsize)

    # 圓形佈局
    pos = nx.circular_layout(G2)
    for k in pos:
        pos[k] = pos[k] * layout_k

    # ---- 🌟 優化一：明顯的大小的差距（線性縮放 + 設定最小下限值） 🌟 ----
    node_strength = dict(G2.degree(weight="weight"))
    max_strength = max(node_strength.values()) if len(node_strength) > 0 else 1
    min_strength = min(node_strength.values()) if len(node_strength) > 0 else 0
    strength_range = max_strength - min_strength if (max_strength - min_strength) > 0 else 1
    
    node_sizes = []
    node_size_dict = {}
    
    for n in G2.nodes():
        # 線性映射比例：讓它在 0.25 ~ 1.0 之間延伸，既有明顯差距，小的又不會太小
        ratio = (node_strength.get(n, 0) - min_strength) / strength_range
        scaled_ratio = 0.25 + 0.75 * ratio 
        
        size = node_size_scale * scaled_ratio
        node_sizes.append(size)
        node_size_dict[n] = size

    # 配色維持低飽和度的優雅粉蠟色 (Set2)
    cmap = plt.cm.get_cmap("Set2", 10)
    nodes = list(G2.nodes())
    color_map = {n: cmap(i % 10) for i, n in enumerate(nodes)}

    # 畫 nodes
    nx.draw_networkx_nodes(
        G2,
        pos,
        node_size=node_sizes,
        node_color=[color_map[n] for n in nodes],
        edgecolors="#333333",
        linewidths=1.5,
        ax=ax
    )

    # ---- 🌟 優化二：分開畫自環與一般邊，根據大節點動態外推自環 🌟 ----
    edge_weights = np.array([d["weight"] for _, _, d in G2.edges(data=True)])
    max_edge_w = edge_weights.max() if len(edge_weights) > 0 else 1

    for u, v, d in G2.edges(data=True):
        w = d["weight"]
        edge_width = 1 + 6 * (w / max_edge_w)
        
        if u != v:
            # 一般通訊邊
            nx.draw_networkx_edges(
                G2,
                pos,
                edgelist=[(u, v)],
                width=edge_width,
                alpha=edge_alpha,
                arrows=True,
                arrowsize=20,
                connectionstyle="arc3,rad=0.15",
                edge_color="#2B2B2B",
                ax=ax
            )
        else:
            # 自環 (Self-loop) 
            current_node_size = node_size_dict[u]
            # 💡 關鍵點：節點越大，自環的弧度半徑（rad）就必須等比例暴力拉大！
            dynamic_rad = 0.3 + (current_node_size / node_size_scale) * 0.4
            
            nx.draw_networkx_edges(
                G2,
                pos,
                edgelist=[(u, v)],
                width=edge_width,
                alpha=edge_alpha,
                arrows=True,
                arrowsize=18,
                connectionstyle=f"arc3,rad={dynamic_rad}", 
                edge_color="#2B2B2B",
                ax=ax
            )

    # ---- 🌟 優化三：文字自動換行 + 防止文字被切邊 🌟 ----
    # 建立一個換行後的標籤字典，例如 "Lymphocyte (strong)" -> "Lymphocyte\n(strong)"
    wrapped_labels = {}
    for n in G2.nodes():
        # 如果長度超過 12 個字元，自動換行
        wrapped_labels[n] = "\n".join(textwrap.wrap(n, width=12))

    # 畫標籤
    nx.draw_networkx_labels(
        G2,
        pos,
        labels=wrapped_labels,
        font_size=font_size,
        font_weight="bold",
        font_color="#1A1A1A",
        ax=ax
    )

    # 💡 核心：手動增加畫布邊緣的留白 (Margins)，這是防止左右兩側文字被切掉的特效藥！
    ax.margins(0.25)  # 預設是 0.05，改成 0.25 可以硬生生逼系統往內縮，兩邊留出大量空間

    plt.title(title, fontsize=16, pad=20)
    plt.axis("off")
    plt.tight_layout()
    plt.show()

    return G2

def run_celltype_communication_api(
    result,
    celltype_col="cell_type",
    agg="sum",
    score_col_name="edge_score",
    top_frac=0.3,
    title="Cell-type level EMO-GNN communication",
    self_loop=True,
    figsize=(12, 12),           # ⭐ 原圖大小
    node_size_scale=3000,      # ⭐ 原節點比例
    font_size=14,              # ⭐ 原字體
    edge_alpha=0.9,
    layout_k=0.4,              # ⭐ 控制聚集程度（越小越集中）
    seed=42,
):
    """
    高階 API：
    將 MuSIC-GNN 的 spot-level communication 結果
    聚合成 cell-type level communication network 並畫圖。

    Parameters
    ----------
    result : dict
        run_graph_attention_gnn(...) 回傳的 result

    celltype_col : str
        result["adata"].obs 中的 cell type 欄位名稱，例如 "cell_type"

    agg : str
        "sum"  : cell type 間總通訊量
        "mean" : cell type 間平均通訊強度
        "count": cell type 間 edge 數量

    top_frac : float
        只畫前 top_frac 比例的 strongest cell-type edges

    Returns
    -------
    dict
        {
            "comm_mat": cell-type communication matrix,
            "edge_df": spot-level edge dataframe with cell type labels,
            "G": plotted networkx graph
        }
    """

    comm_mat, edge_df = aggregate_spot_to_celltype_communication(
        result=result,
        cluster_col=celltype_col,
        score_col_name=score_col_name,
        agg=agg,
    )

    G = plot_cluster_communication_circle(
        comm_mat=comm_mat,
        top_frac=top_frac,
        title=title,
        self_loop=self_loop,
        # 將以下參數替換為新的建議值：
        figsize=(8, 8),            # ⭐ 建議：縮小畫面，使其更緊湊
        node_size_scale=8000,      # ⭐ 建議：显著增加節點大小 (例如 3000 -> 8000)
        font_size=20,              # ⭐ 建議：显著增加字體大小 (例如 14 -> 20)
        edge_alpha=1.0,            # ⭐ 建議：全透明度，使邊緣清晰
        layout_k=0.25,             # ⭐ 建議：更小的值 (例如 0.4 -> 0.25) 使佈局更集中
        seed=seed,
    )

    return {
        "comm_mat": comm_mat,
        "edge_df": edge_df,
        "G": G,
    }