"""Long tail of the labels, split into head, mid and tail (used by the Long tail tab of app.py).

Same ideas as notebooks/long_tail_exploration.ipynb, on the sentences of the current selection:
- counts are sentences (a term counts once per sentence), as everywhere in the app;
- zones by cumulative share of the occurrences, most frequent terms first:
    head = the terms that cover the first `head_share` of the occurrences,
    mid  = the next ones, up to `mid_share`,
    tail = the rest; terms with fewer than `min_occ` sentences are always tail.
  With head_share = 0.8 and no mid this is the notebook's definition (HEAD_SHARE = 0.8, HEAD_MIN_OCC = 5).
"""
import numpy as np
import pandas as pd

ZONES = ["head", "mid", "tail"]
ZONE_COLORS = {"head": "#24493F", "mid": "#6E9C8C", "tail": "#C08A2D"}   # dark to light green, ochre for the tail

# isolated adjectives and extraction fragments left out of the "rare in general, common in a role" table
FRAGMENTS = {"good", "small", "large", "cold", "hot", "warm", "fresh", "new", "best", "fine", "whole",
             "sweet", "red", "white", "brown", "green", "common", "thick", "thin", "most", "double",
             "top", "bottom", "cut", "chop", "ground", "strong", "little", "great", "dry", "raw", "ripe"}


def occurrences(corpus, col):
    """(terms, term index of each occurrence, sentence row of each occurrence) for a label; cached."""
    cache = corpus.__dict__.setdefault("_longtail_cache", {})
    if col not in cache:
        idx = corpus.index.get(col, {})
        terms = np.array(list(idx.keys()), dtype=object)
        lens = [len(idx[t]) for t in terms]
        tid = np.repeat(np.arange(len(terms)), lens)
        row = np.concatenate([idx[t] for t in terms]) if len(terms) else np.empty(0, dtype=np.int64)
        cache[col] = (terms, tid, row)
    return cache[col]


def zones(counts, head_share=0.5, mid_share=0.8, min_occ=5):
    """zone of each term, from its counts (Series term -> sentences)."""
    c = counts.sort_values(ascending=False)
    if not len(c):
        return pd.Series(dtype=object)
    cum = (c.cumsum() / c.sum()).to_numpy()
    n_head = int((cum < head_share).sum()) + 1
    n_mid = max(n_head, int((cum < mid_share).sum()) + 1)
    z = np.full(len(c), "tail", dtype=object)
    z[:n_mid] = "mid"
    z[:n_head] = "head"
    z[c.to_numpy() < min_occ] = "tail"
    return pd.Series(z, index=c.index)


def item_table(corpus, col, mask, head_share=0.5, mid_share=0.8, min_occ=5):
    """One row per term of `col` in the sentences of `mask`: sentences, books, genres, first and last year,
    main book and its share, dispersion (Juilland's D over the books of the selection, corrected for their
    size: 1 = evenly spread, 0 = all in one book), zone and hapax."""
    terms, tid, row = occurrences(corpus, col)
    keep = mask[row]
    tid, row = tid[keep], row[keep]
    cols = ["sentences", "books", "genres", "first_year", "last_year", "main_book", "main_book_share",
            "dispersion", "zone", "hapax"]
    if not len(row):
        return pd.DataFrame(columns=cols)
    d = pd.DataFrame({"t": tid, "book": corpus.book_code[row], "genre": corpus.genre_code[row],
                      "year": corpus.year[row]})
    g = d.groupby("t")
    out = pd.DataFrame({"sentences": g.size(), "books": g["book"].nunique(), "genres": g["genre"].nunique(),
                        "first_year": g["year"].min(), "last_year": g["year"].max()})
    bt = d.groupby(["t", "book"]).size()
    top = bt.groupby(level=0).idxmax()
    out["main_book"] = [corpus.book_names[b] for _, b in top.reindex(out.index)]
    out["main_book_share"] = (bt.groupby(level=0).max() / out["sentences"]).round(2)
    # Juilland's D: relative frequency in each book of the selection (zeros included)
    sizes = np.bincount(corpus.book_code[mask], minlength=len(corpus.book_names)).astype(float)
    nb = int((sizes > 0).sum())
    if nb > 1:
        rel = bt.to_numpy() / sizes[bt.index.get_level_values(1)]
        rel = pd.Series(rel, index=bt.index)
        s1 = rel.groupby(level=0).sum()
        s2 = (rel ** 2).groupby(level=0).sum()
        mean = s1 / nb
        sd = np.sqrt((s2 / nb - mean ** 2).clip(lower=0))
        out["dispersion"] = (1 - (sd / mean) / np.sqrt(nb - 1)).clip(lower=0).round(2)
    else:
        out["dispersion"] = np.nan
    out.index = terms[out.index]
    out.index.name = "term"
    out = out.sort_values(["sentences", "books"], ascending=False)
    out["zone"] = zones(out["sentences"], head_share, mid_share, min_occ)
    out["hapax"] = out["sentences"] == 1
    return out[cols]


def profile(items):
    """terms and occurrences per zone."""
    if not len(items):
        return pd.DataFrame()
    g = items.groupby("zone")
    p = pd.DataFrame({"terms": g.size(), "sentences": g["sentences"].sum(), "hapax": g["hapax"].sum(),
                      "median_books": g["books"].median(),
                      "one_book_terms": g["main_book_share"].apply(lambda s: int((s >= 1).sum()))})
    p = p.reindex(ZONES).fillna(0)
    p["% of terms"] = (p["terms"] / p["terms"].sum() * 100).round(1)
    p["% of occurrences"] = (p["sentences"] / p["sentences"].sum() * 100).round(1)
    return p[["terms", "% of terms", "sentences", "% of occurrences", "hapax", "one_book_terms", "median_books"]]


def zone_shares(corpus, col, mask, items, by, width=None, min_total=1):
    """% of the occurrences of `col` that fall in each zone, by period (by='period') or genre (by='genre')."""
    terms, tid, row = occurrences(corpus, col)
    keep = mask[row]
    tid, row = tid[keep], row[keep]
    if not len(row):
        return pd.DataFrame(columns=ZONES)
    zmap = items["zone"]
    z = zmap.reindex(terms[tid]).to_numpy()
    if by == "period":
        key = corpus.bins(width)[row]
        ok = ~np.isnan(key)
        z, key = z[ok], key[ok].astype(int)
    else:
        key = np.array([corpus.genres[g] for g in corpus.genre_code[row]], dtype=object)
    tab = pd.crosstab(key, z).reindex(columns=ZONES, fill_value=0)
    tab = tab[tab.sum(axis=1) >= min_total]
    return tab.div(tab.sum(axis=1), axis=0) * 100


def role_jumps(corpus, base_col, role_cols, mask, head_share=0.5, mid_share=0.8, min_occ=5):
    """terms in the tail of the general mentions (base_col) that are head or mid in a role.
    role_cols: {role name: column}."""
    base_items = item_table(corpus, base_col, mask, head_share, mid_share, min_occ)
    out = []
    for name, c in role_cols.items():
        it = item_table(corpus, c, mask, head_share, mid_share, min_occ)
        sel = it[it["zone"].isin(["head", "mid"])]
        for t, r in sel.iterrows():
            bz = base_items["zone"].get(t, "absent")
            if bz in ("tail", "absent") and t not in FRAGMENTS and not t.endswith((" of", " the", " a", " an")):
                out.append({"role": name, "term": t, "zone in role": r["zone"], "sentences in role": int(r["sentences"]),
                            "zone as mention": bz, "sentences as mention": int(base_items["sentences"].get(t, 0)),
                            "books": int(r["books"])})
    cols = ["role", "term", "zone in role", "sentences in role", "zone as mention", "sentences as mention", "books"]
    return pd.DataFrame(out, columns=cols).sort_values(["role", "sentences in role"], ascending=[True, False])
