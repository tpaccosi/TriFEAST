"""Food network: which foods occur together in the same sentences.

Pure numpy/pandas (no extra dependencies): co-occurrence counts, association measures, edge selection,
a force-directed layout and a simple clustering, plus the plotly figure.
"""
import numpy as np
import pandas as pd

MEASURES = {
    "association (PMI)": "pmi",
    "overlap (Jaccard)": "jaccard",
    "raw co-occurrences": "count",
}

PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#65a30d",
           "#ea580c", "#4f46e5", "#0d9488", "#b91c1c", "#a16207", "#9333ea", "#0284c7", "#be185d"]


def cooc(row_lists):
    """row_lists: one array of sentence indices per term (already restricted to the selection).
    Returns (n, C): sentences per term and the term x term matrix of shared sentences (diagonal = 0)."""
    nonempty = [np.asarray(r) for r in row_lists if len(r)]
    k = len(row_lists)
    if not nonempty:
        return np.zeros(k), np.zeros((k, k))
    allr = np.unique(np.concatenate(nonempty))
    M = np.zeros((len(allr), k), dtype=np.float32)
    for j, r in enumerate(row_lists):
        if len(r):
            M[np.searchsorted(allr, np.unique(r)), j] = 1
    C = (M.T @ M).astype(float)
    n = np.diag(C).copy()
    np.fill_diagonal(C, 0)
    return n, C


def weights(n, C, total, measure):
    """Edge strength. pmi = log(observed / expected co-occurrences): > 0 means more often together than chance."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if measure == "pmi":
            W = np.log(C * total / np.outer(n, n))
        elif measure == "jaccard":
            W = C / (n[:, None] + n[None, :] - C)
        else:
            W = C.copy()
    W[~np.isfinite(W) | (C == 0)] = 0
    return W


def select_edges(terms, C, W, min_co, per_node):
    """Keep, for each food, its `per_node` strongest links (with at least `min_co` shared sentences and W > 0)."""
    terms = np.asarray(terms)
    ok = (C >= min_co) & (W > 0)
    keep = np.zeros_like(ok)
    for i in range(len(terms)):
        cand = np.flatnonzero(ok[i])
        if len(cand):
            keep[i, cand[np.argsort(-W[i, cand])[:per_node]]] = True
    keep |= keep.T
    i, j = np.nonzero(np.triu(keep, 1))
    return (pd.DataFrame({"food A": terms[i], "food B": terms[j], "together": C[i, j].astype(int),
                          "strength": W[i, j].round(3), "ia": i, "ib": j})
            .sort_values("strength", ascending=False).reset_index(drop=True))


def layout(n_nodes, edges, iters=300, seed=0):
    """Fruchterman-Reingold force layout: linked foods attract (more if the link is stronger), all foods repel."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-1, 1, (n_nodes, 2))
    if n_nodes < 2:
        return pos
    A = np.zeros((n_nodes, n_nodes))
    if len(edges):
        w = edges["strength"].to_numpy(float)
        w = 0.3 + 0.7 * (w - w.min()) / (np.ptp(w) or 1)
        A[edges.ia, edges.ib] = A[edges.ib, edges.ia] = w
    k = np.sqrt(4.0 / n_nodes)
    t0 = t = 0.2
    for _ in range(iters):
        d = pos[:, None, :] - pos[None, :, :]
        dist = np.maximum(np.linalg.norm(d, axis=-1), 0.01)
        f = k * k / dist ** 2 - A * dist / k
        np.fill_diagonal(f, 0)
        disp = (d * f[:, :, None]).sum(1)
        ln = np.maximum(np.linalg.norm(disp, axis=1), 1e-9)
        pos += disp / ln[:, None] * np.minimum(ln, t)[:, None]
        t -= t0 / (iters + 1)
    return pos


def clusters(n_nodes, edges, seed=0, rounds=30):
    """Weighted label propagation: each food takes the group most strongly linked to it. Returns group ids 0..k
    (largest group first); foods without links get their own group."""
    lab = np.arange(n_nodes)
    if not len(edges):
        return lab
    nb = [[] for _ in range(n_nodes)]
    for a, b, w in zip(edges.ia, edges.ib, edges.strength):
        nb[a].append((b, w))
        nb[b].append((a, w))
    rng = np.random.default_rng(seed)
    for _ in range(rounds):
        changed = False
        for i in rng.permutation(n_nodes):
            if not nb[i]:
                continue
            score = {}
            for j, w in nb[i]:
                score[lab[j]] = score.get(lab[j], 0) + w
            best = max(score.items(), key=lambda kv: (kv[1], -kv[0]))[0]
            if best != lab[i]:
                lab[i], changed = best, True
        if not changed:
            break
    order = pd.Series(lab).value_counts().index
    return pd.Series(lab).map({g: r for r, g in enumerate(order)}).to_numpy()


def figure(terms, n, edges, pos, groups, colors, title, labels=True, height=750):
    """Plotly figure: one trace per group (for the legend), edges in three widths by strength."""
    import plotly.graph_objects as go
    terms = np.asarray(terms)
    fig = go.Figure()
    if len(edges):
        q = edges["strength"].rank(pct=True).to_numpy()
        for lo, hi, width, alpha in [(0, 1 / 3, 0.6, .25), (1 / 3, 2 / 3, 1.4, .35), (2 / 3, 1.01, 2.6, .5)]:
            sel = edges[(q > lo) & (q <= hi)] if lo else edges[q <= hi]
            xs, ys = [], []
            for a, b in zip(sel.ia, sel.ib):
                xs += [pos[a, 0], pos[b, 0], None]
                ys += [pos[a, 1], pos[b, 1], None]
            fig.add_scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                            line=dict(width=width, color=f"rgba(100,116,139,{alpha})"))
    neigh = {i: [] for i in range(len(terms))}
    for a, b, w in zip(edges.ia, edges.ib, edges.strength) if len(edges) else []:
        neigh[a].append((w, terms[b]))
        neigh[b].append((w, terms[a]))
    hover = [f"<b>{t}</b><br>{int(n[i]):,} sentences<br>linked to: "
             + ", ".join(x for _, x in sorted(neigh[i], reverse=True)[:6]) for i, t in enumerate(terms)]
    size = 10 + 30 * np.sqrt(n / max(n.max(), 1))
    groups = pd.Series(groups)
    for g in pd.unique(groups):
        idx = np.flatnonzero(groups.to_numpy() == g)
        fig.add_scatter(x=pos[idx, 0], y=pos[idx, 1], mode="markers+text" if labels else "markers",
                        text=terms[idx], textposition="top center", textfont=dict(size=11),
                        hovertext=[hover[i] for i in idx], hoverinfo="text", name=str(g),
                        marker=dict(size=size[idx], color=colors.get(g, "#64748b"), opacity=.85,
                                    line=dict(width=1, color="white")))
    fig.update_layout(title=title, height=height, margin=dict(l=0, r=0, t=40, b=0), plot_bgcolor="white",
                      xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                      legend=dict(orientation="h", y=-.05, itemsizing="constant"))
    return fig
