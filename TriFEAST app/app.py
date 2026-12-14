"""Food Explorer — interactive version of food_genre_exploration_real.ipynb

Run with:   streamlit run app.py
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import core
import longtail as lt
import network as nw
import style
from core import (ASSOC, FOOD_ROLES, ROLE_COLORS, ROLE_NAMES, CAT_COLORS, gcolor, gname,
                  label_color, label_name)
from normalization import norm

st.set_page_config(page_title="Food Explorer", page_icon="🍲", layout="wide")

# ---------------------------------------------------------------- look and header
# Colors, fonts and chart style are in style.py (widget colors in .streamlit/config.toml).
# Logos: put the files (png, jpg, svg, webp) in the "assets" folder next to app.py. They go side by side
# at the top right, in alphabetical order: name them e.g. 1_university.png, 2_project.png
LOGO_HEIGHT = 110   # pixels


def logo_files():
    folder = Path(__file__).parent / "assets"
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in style.LOGO_MIME) if folder.exists() else []


LOGOS = logo_files()
st.markdown(style.CSS, unsafe_allow_html=True)
style.register_plotly_template()
header = st.empty()
header.markdown(style.header_html("", LOGOS, LOGO_HEIGHT), unsafe_allow_html=True)


def chart(fig):
    """every chart in the app's own style (style.py), not Streamlit's."""
    st.plotly_chart(fig, width="stretch", theme=None, config=style.PLOTLY_CONFIG)


HERE = Path(__file__).parent
DATA_NAMES = "df_food_lemm.tsv"  # the first one found is loaded
DEFAULT_META = "metadata.tsv"
DEFAULT_CATS = "food_categories_mapping.tsv"


def find(name):
    for p in (Path(name), HERE / name, HERE.parent / name):
        if p.exists():
            return p
    return None


DEFAULT_DATA = DATA_NAMES


# ================================================================ data
@st.cache_resource(show_spinner="Loading and indexing the corpus (first time only)…")
def get_corpus(data_key, data_src, meta_src, use_lemma):
    df = core.load_frame(data_src, meta_src)
    all_labels = core.label_columns(df)
    if use_lemma:
        labels = [c for c in all_labels if c.endswith("_lemma")]
    else:
        labels = [c for c in all_labels if not c.endswith("_lemma")]
    return core.Corpus(df, labels or all_labels)


@st.cache_data(show_spinner=False)
def get_categories(path):
    return core.load_categories(path)


with st.sidebar:
    with st.expander("Data", expanded=find(DEFAULT_DATA) is None):
        up = st.file_uploader("Sentence file (.tsv)", type=["tsv", "txt", "csv"])
        data_path = st.text_input("…or file path", str(find(DEFAULT_DATA) or DEFAULT_DATA))
        meta_up = st.file_uploader("Book metadata (optional)", type=["tsv", "txt"])
        meta_path = st.text_input("…or metadata path", str(find(DEFAULT_META) or DEFAULT_META))
        cat_up = st.file_uploader("Category map (optional)", type=["tsv", "txt"],
                                  help="exploration/food_categories_mapping.tsv exported by the notebook (section 10)")
        cat_path = st.text_input("…or category map path", str(find(DEFAULT_CATS) or DEFAULT_CATS))
        use_lemma = st.toggle("Use the _lemma columns", value=False)

    if up is not None:
        data_src, data_key = up, f"upload:{up.name}:{up.size}"
    elif Path(data_path).exists():
        data_src, data_key = data_path, f"path:{Path(data_path).resolve()}"
    else:
        st.error("Data file not found. Upload it above or enter its path.")
        st.stop()
    meta_src = meta_up if meta_up is not None else (meta_path if Path(meta_path).exists() else None)

corpus = get_corpus(data_key, data_src, meta_src, use_lemma)

# Switching between the normal and the _lemma columns changes the column names (FOOD_LU ↔ FOOD_LU_lemma)
# and the terms: forget the choices made in the tabs, otherwise they point to columns/terms that no longer exist.
if st.session_state.get("_use_lemma_prev", use_lemma) != use_lemma:
    for k in list(st.session_state.keys()):
        if not k.startswith("_"):
            del st.session_state[k]
st.session_state["_use_lemma_prev"] = use_lemma
df = corpus.df
L = {(c[:-6] if c.endswith("_lemma") else c): c for c in corpus.labels}   # base name -> column in use


def col(base):
    return L.get(base)


ROLES = [col(r) for r in FOOD_ROLES if col(r)]

# ================================================================ filters
years_avail = df["year"].dropna()
ymin, ymax = int(years_avail.min()), int(years_avail.max())
header.markdown(style.header_html(
    f"How food is cooked, preserved, used as a medicine and described in {df['Book'].nunique()} English books, "
    f"{ymin}–{ymax}.", LOGOS, LOGO_HEIGHT), unsafe_allow_html=True)
with st.sidebar:
    st.subheader("Filters")
    years = st.slider("Years", ymin, ymax, (ymin, ymax))
    genres = st.multiselect("Genres", corpus.genres, default=corpus.genres, format_func=gname)
    cap = st.number_input("Max. sentences per book", 0, 100000, 0, step=500,
                          help="Keep at most this many sentences of each book (a fixed random sample), so that "
                               "a few long books do not dominate. 0 = all sentences. Applies to every tab.")
    st.subheader("Charts over time")
    width = st.select_slider("Period width (years)", [1, 5, 10, 25, 50, 100], value=10)
    measure = st.radio("Measure", ["per 1000 sentences", "per 1000, books weighted equally", "raw counts"],
                       help="'books weighted equally': the rate is computed in each book and then averaged over "
                            f"the books (books with fewer than {core.MIN_BOOK_SENTS} sentences in the period or "
                            "genre are left out), so a long book counts as much as a short one.")
    relative = measure != "raw counts"
    books_equal = measure == "per 1000, books weighted equally"
    smooth = st.slider("Moving average (periods)", 1, 7, 1)
    min_sents = st.number_input("Min. sentences per period", 0, 5000, 30, step=10,
                                help="Periods with fewer annotated sentences are dropped (too noisy).")
    min_books = st.number_input("Min. books per period", 1, 20, 1,
                                help="Periods with fewer books are dropped: with one or two books, a 'trend' is "
                                     "the habit of an author.")

if not genres:
    st.warning("Select at least one genre.")
    st.stop()

base = corpus.base_mask(years, genres) & corpus.cap_mask(cap)
ylab = ("per 1000 sentences (book average)" if books_equal else "per 1000 sentences") if relative else "sentences"
st.sidebar.caption(f"**{base.sum():,}** sentences · **{df.loc[base, 'Book'].nunique()}** books selected "
                   f"out of {corpus.n:,}" + (f" · max {cap:,} per book" if cap else ""))


def tr(mask, b=None, pooled=False):
    """trend of `mask` within `base` (or `b`). pooled=True ignores the 'books weighted equally' measure
    (for corpus composition, where it has no meaning)."""
    return corpus.trend(mask, base if b is None else b, width, relative, min_sents, smooth,
                        books_equal=books_equal and not pooled, min_books=min_books)


def pg_(mask, b=None):
    return corpus.per_genre(mask, base if b is None else b, relative, books_equal)


def hbar(t, value="sentences", color="#64748b", title="", height=None, hover=("books",)):
    if t is None or not len(t):
        st.caption(f"*{title}: no occurrences*")
        return
    fig = px.bar(t.iloc[::-1], x=value, y="term", orientation="h", title=title, text=value,
                 hover_data=list(hover))
    fig.update_traces(marker_color=color, texttemplate="%{text:.3~g}", textposition="outside", cliponaxis=False)
    fig.update_layout(height=height or 26 * len(t) + 90, margin=dict(l=0, r=30, t=40, b=0),
                      yaxis_title=None, xaxis_title=None, title_font_size=14)
    chart(fig)


def lines(series, title, colors=None, ytitle=ylab):
    fig = go.Figure()
    for i, (name, s) in enumerate(series.items()):
        nb = s.attrs.get("books", {})
        nt = s.attrs.get("books_total", {})
        custom = [[nb.get(x, ""), nt.get(x, "")] for x in s.index] if nb else None
        fig.add_scatter(x=s.index, y=s.values, mode="lines+markers", name=name, customdata=custom,
                        hovertemplate=("%{y:.3~g} · in %{customdata[0]} of %{customdata[1]} books"
                                       if nb else None),
                        line=dict(width=2.2, color=(colors or {}).get(name)), marker=dict(size=5))
    fig.update_layout(title=title, height=380, margin=dict(l=0, r=0, t=40, b=0), yaxis_title=ytitle,
                      xaxis_title=f"period (start, {width} years)", legend=dict(orientation="h", y=-.2),
                      hovermode="x unified")
    chart(fig)


def heatmap(mat, title, scale="Blues", fmt=".0f", height=None):
    fig = px.imshow(mat, text_auto=fmt, color_continuous_scale=scale, aspect="auto", title=title)
    fig.update_layout(height=height or 120 + 30 * mat.shape[0], margin=dict(l=0, r=0, t=40, b=0))
    fig.update_xaxes(side="bottom", tickangle=-35)
    chart(fig)


def food_picker(label, key, default="salt", voc=None,
                help="Type to search. In brackets: sentences where it occurs (in any role)."):
    voc = corpus.food_vocab if voc is None else voc
    opts = [t for t, _ in voc.most_common(8000)]
    if default not in opts and opts:
        default = opts[0]
    return st.selectbox(label, opts, index=opts.index(default) if default in opts else 0, key=key,
                        format_func=lambda t: f"{t}  ({voc[t]:,})",
                        help=help)


def term_by_period(colname, mask, n_terms, share, terms=None, exclude=None, min_tot=1):
    """matrix term × period: sentences of `mask` with the term (or % of the `mask` sentences of the period).
    Periods with fewer than `min_tot` sentences of `mask` are dropped."""
    per = corpus.bins(width)
    ok = mask & ~np.isnan(per)
    tot = pd.Series(per[ok]).value_counts().sort_index()
    tot = tot[tot >= min_tot]
    if not len(tot):
        return pd.DataFrame()
    ok = ok & np.isin(per, tot.index)
    if terms is None:
        t = corpus.top(colname, ok, n_terms, exclude=exclude) if exclude else corpus.top(colname, ok, n_terms)
        terms = t["term"].tolist() if t is not None and len(t) else []
    if not terms:
        return pd.DataFrame()
    out = {}
    for t in terms:
        r = np.asarray(corpus.rows(colname, t))
        r = r[ok[r]]
        out[t] = pd.Series(per[r]).value_counts().reindex(tot.index, fill_value=0)
    mat = pd.DataFrame(out, index=tot.index).T
    if share:
        mat = mat.div(tot, axis=1) * 100
    mat.columns = [f"{int(p)}–{int(p) + width - 1}" if width > 1 else str(int(p)) for p in mat.columns]
    return mat


# ================================================================ tabs
t_food, t_cmp, t_net, t_rank, t_cure, t_cook, t_pres, t_gen, t_cat, t_tail = st.tabs(
    ["Explore a Food", "Compare foods", "Food network", "Food Distribution", "Food in Cure", "Food in Cooking",
     "Food in Preservation", "Genres Distribution", "Food Categories", "Long tail"])

# ---------------------------------------------------------------- 1. one food
with t_food:
    c1, c2 = st.columns([2, 3])
    with c1:
        food = food_picker("Food", "food1")
        free = st.text_input("…or type any term", "", key="free1",
                             help="Normalized as in the notebook (plurals, historical spellings).")
        if free.strip():
            food = norm(free)
    with c2:
        role_sel = st.multiselect("Roles included", ROLES, default=ROLES, format_func=lambda c: ROLE_NAMES.get(
            c.replace("_lemma", ""), c))
    m_food = corpus.term_mask(food, role_sel or ROLES) & base
    n_food = int(m_food.sum())

    k = st.columns(5)
    k[0].metric("Sentences", f"{n_food:,}")
    k[1].metric("Books", df.loc[m_food, "Book"].nunique())
    k[2].metric("Per 1000 sentences", f"{n_food / max(base.sum(), 1) * 1000:.1f}")
    for i, r in enumerate([col("CURE_Food_Treatment"), col("PR_Food_Patient")]):
        if r:
            share = (corpus.term_mask(food, [r]) & m_food).sum() / max(n_food, 1) * 100
            k[3 + i].metric(f"as {ROLE_NAMES[r.replace('_lemma', '')]}", f"{share:.0f}%")
    if not n_food:
        st.info(f"'{food}' does not occur in the current selection.")
    else:
        a, b = st.columns(2)
        with a:
            lines({ROLE_NAMES[r.replace("_lemma", "")]: tr(corpus.term_mask(food, [r])) for r in ROLES},
                  f"'{food}' over time, by role",
                  colors={ROLE_NAMES[r.replace("_lemma", "")]: ROLE_COLORS[r.replace("_lemma", "")] for r in ROLES})
        with b:
            series = {}
            for g in genres:
                bg = base & corpus.base_mask(genres=[g])
                s = tr(m_food, bg)
                if len(s):
                    series[gname(g)] = s
            lines(series, f"'{food}' over time, by genre", colors={gname(g): gcolor(g) for g in genres})

        pg = pd.DataFrame({ROLE_NAMES[r.replace("_lemma", "")]: pg_(corpus.term_mask(food, [r])) for r in ROLES})
        pg = pg.loc[[g for g in corpus.genres if g in genres]]
        pg.index = [gname(g) for g in pg.index]
        heatmap(pg, f"'{food}' by genre and role ({ylab})", "Reds", ".1f")

        st.markdown("#### What it occurs with")
        measure = st.radio("Measure", ["frequency", "specificity (log-odds vs rest of the selection)"],
                           horizontal=True, key="assoc_m")
        topn = st.slider("Number of terms", 5, 30, 12, key="assoc_n")
        cols_assoc = [col(c) for c in ASSOC if col(c)]
        grid = st.columns(2)
        for i, c in enumerate(cols_assoc):
            with grid[i % 2]:
                ex = norm(food) if c == col("FOOD_LU") else None
                if measure == "frequency":
                    t = corpus.top(c, m_food, topn, exclude=ex)
                    hbar(t, "sentences", label_color(c), label_name(c))
                else:
                    t = corpus.log_odds(c, m_food, base & ~m_food, topn, min_count=3, min_books=1, exclude=ex)
                    hbar(t, "log_odds", label_color(c), label_name(c), hover=("here", "reference", "books"))

        st.markdown("#### How it is described over time")
        st.caption("For each period: the descriptors / verbs / other terms found in the sentences with this food. "
                   "As a %: share of the food's sentences in that period that contain the term.")
        d1, d2, d3, d4 = st.columns([2, 1, 1, 1])
        dlab = d1.selectbox("Label", cols_assoc, format_func=lambda c: f"{label_name(c)} — {c}", key="desc_l")
        dn_ = d2.slider("Number of terms", 5, 30, 12, key="desc_n")
        dmin = d3.number_input("Min. sentences of the food per period", 1, 500, 5, key="desc_min",
                               help="Periods where the food occurs less often are dropped (percentages too noisy).")
        dshare = d4.toggle("As % of the period", True, key="desc_share")
        dmat = term_by_period(dlab, m_food, dn_, dshare, exclude=norm(food) if dlab == col("FOOD_LU") else None,
                              min_tot=int(dmin))
        if len(dmat):
            heatmap(dmat.round(1), f"'{food}' — {label_name(dlab)} by period ("
                    + ("% of its sentences in the period)" if dshare else "sentences)"),
                    "Purples", ".0f", height=140 + 28 * len(dmat))
            st.download_button("⬇️ Download the table", dmat.round(2).to_csv(sep="\t").encode(),
                               f"description_{food}.tsv", key="dl_desc")
        else:
            st.caption("*No period with enough sentences: lower the minimum or widen the period.*")

        st.markdown("#### Sentences")
        has_lemma = "Sentence_lemma" in df.columns
        s1, s2, s3, s4 = st.columns([1, 1, 2, 1])
        n_show = s1.number_input("How many", 5, 500, 25, step=5)
        order = s2.selectbox("Order", ["random", "year ↑", "year ↓"])
        grep = s3.text_input("Filter text (regex)", "",
                             help="Searched in the original sentence and in its lemmatized form, so 'leaf' also "
                                  "finds 'leaves'.")
        show_lemma = s4.toggle("Lemmatized text", value=has_lemma, disabled=not has_lemma,
                               help="Show the lemmatized sentence (lowercase, no punctuation) instead of the "
                                    "original one.")
        sent_col = "Sentence_lemma" if show_lemma and has_lemma else "Sentence"
        sub = df.loc[m_food]
        if grep:
            hit = sub["Sentence"].astype(str).str.contains(grep, case=False, regex=True, na=False)
            if has_lemma:
                hit |= sub["Sentence_lemma"].astype(str).str.contains(grep, case=False, regex=True, na=False)
            sub = sub[hit]
        if order == "random":
            sub = sub.sample(min(int(n_show), len(sub)), random_state=0)
        else:
            sub = sub.sort_values("year", ascending=order == "year ↑").head(int(n_show))
        show = ["Book", "genre", "year", sent_col] + [c for c in (col("CURE_Food_Treatment"),
                                                                col("CURE_Affliction"),
                                                                col("PR_Food_Patient")) if c]
        if "title" in df.columns:
            show.insert(1, "title")
        st.dataframe(sub[show], width="stretch", hide_index=True,
                     column_config={sent_col: st.column_config.TextColumn(width="large"),
                                    "year": st.column_config.NumberColumn(format="%d")})
        st.download_button("⬇️ Download all sentences (TSV)",
                           df.loc[m_food, show].to_csv(sep="\t", index=False).encode(),
                           f"sentences_{food}.tsv", "text/tab-separated-values")

# ---------------------------------------------------------------- 2. compare
with t_cmp:
    voc = corpus.food_vocab
    opts = [t for t, _ in voc.most_common(8000)]
    dflt = [f for f in ["meat", "sugar", "salt", "pepper", "oil", "vinegar", "ginger"] if f in opts]
    c1, c2 = st.columns([3, 1])
    foods = c1.multiselect("Foods to compare", opts, default=dflt, format_func=lambda t: f"{t} ({voc[t]:,})")
    role = c2.selectbox("Role", ROLES, format_func=lambda c: ROLE_NAMES.get(c.replace("_lemma", ""), c))
    if foods:
        masks = {f: corpus.term_mask(f, [role]) for f in foods}
        lines({f: tr(m) for f, m in masks.items()}, f"Over time — {ROLE_NAMES.get(role.replace('_lemma', ''))}")
        pg = pd.DataFrame({f: pg_(m) for f, m in masks.items()})
        pg = pg.loc[[g for g in corpus.genres if g in genres]]
        pg.index = [gname(g) for g in pg.index]
        heatmap(pg, f"By genre ({ylab})", "Reds", ".1f")

        st.markdown("#### Frequency vs use as a remedy")
        if col("CURE_Food_Treatment") and col("FOOD_LU"):
            grid = st.columns(2)
            for i, f in enumerate(foods):
                with grid[i % 2]:
                    lines({"frequency (FOOD_LU)": tr(corpus.term_mask(f, [col("FOOD_LU")])),
                           "as remedy": tr(corpus.term_mask(f, [col("CURE_Food_Treatment")]))},
                          f, colors={"frequency (FOOD_LU)": "#be123c", "as remedy": "#15803d"})
        tab = pd.DataFrame({f: tr(m) for f, m in masks.items()}).round(2)
        st.download_button("⬇️ Download the table", tab.to_csv(sep="\t").encode(), "comparison.tsv")

# ---------------------------------------------------------------- 2b. food network
def cat_source():
    return cat_up if cat_up is not None else (cat_path if Path(cat_path).exists() else None)


with t_net:
    st.caption("Which foods occur together in the same sentences. Each dot is a food (size = how often it occurs), "
               "each line a strong link; foods that are often used together end up close to each other.")
    c1, c2, c3, c4 = st.columns([2, 1, 2, 1])
    nrole = c1.selectbox("Role", ROLES, index=ROLES.index(col("FOOD_LU")) if col("FOOD_LU") in ROLES else 0,
                         format_func=lambda c: ROLE_NAMES.get(c.replace("_lemma", ""), c), key="net_role")
    nn = c2.slider("Foods", 15, 150, 60, step=5, key="net_n",
                   help="The most frequent foods of the selection (in this role).")
    meas = c3.radio("Link strength", list(nw.MEASURES), horizontal=True, key="net_m",
                    help="PMI: how much more often two foods occur together than expected by chance (best for "
                         "finding groups). Jaccard: share of sentences they have in common. Raw co-occurrences: "
                         "favours the most frequent foods (salt, water…), which end up linked to everything.")
    per_node = c4.slider("Links per food", 1, 10, 4, key="net_k",
                         help="Each food keeps only its strongest links: fewer = clearer picture.")
    c1, c2, c3, c4 = st.columns([1, 2, 2, 1])
    min_co = c1.number_input("Min. sentences together", 1, 500, 5, key="net_min",
                             help="Pairs that occur together less often than this are ignored (too unreliable).")
    color_opts = ["groups (automatic)", "most typical genre"] + (["food category"] if cat_source() else [])
    color_by = c2.radio("Color by", color_opts, horizontal=True, key="net_col")
    voc_n = corpus.term_count[nrole]
    focus = c3.selectbox("Focus on one food", ["(whole network)"] + [t for t, _ in voc_n.most_common(5000)],
                         key="net_focus", help="Shows only that food, its closest companions and the links among them.")
    labels = c4.toggle("Labels", True, key="net_lab")

    top = corpus.top(nrole, base, nn)
    terms = top["term"].tolist() if top is not None and len(top) else []
    if focus != "(whole network)" and focus not in terms:
        terms.append(focus)
    rows_ = [np.asarray(corpus.rows(nrole, t)) for t in terms]
    rows_ = [r[base[r]] for r in rows_]
    n_t, C = nw.cooc(rows_)
    W = nw.weights(n_t, C, int(base.sum()), nw.MEASURES[meas])
    terms = np.array(terms)

    if focus != "(whole network)":
        f = int(np.flatnonzero(terms == focus)[0])
        cand = np.flatnonzero((C[f] >= min_co) & (W[f] > 0))
        sub = np.r_[f, cand[np.argsort(-W[f, cand])[:20]]]
        terms, n_t, C, W = terms[sub], n_t[sub], C[np.ix_(sub, sub)], W[np.ix_(sub, sub)]
        edges = nw.select_edges(terms, C, W, min_co, max(per_node, 3))
        star = nw.select_edges(terms, C, W, min_co, len(terms))          # all links of the focus food
        star = star[(star.ia == 0) | (star.ib == 0)]
        edges = (pd.concat([edges, star]).drop_duplicates(["ia", "ib"])
                 .sort_values("strength", ascending=False).reset_index(drop=True))
    else:
        edges = nw.select_edges(terms, C, W, min_co, per_node)

    linked = np.unique(np.r_[edges.ia, edges.ib]).astype(int) if len(edges) else np.array([], int)
    if not len(linked):
        st.info("No links with these settings: lower 'Min. sentences together' or add more foods.")
    else:
        # keep only foods with at least one link, re-index the edges
        remap = {old: new for new, old in enumerate(linked)}
        terms, n_t = terms[linked], n_t[linked]
        edges["ia"], edges["ib"] = edges.ia.map(remap), edges.ib.map(remap)
        pos = nw.layout(len(terms), edges)

        if color_by.startswith("groups"):
            g = nw.clusters(len(terms), edges)
            groups = [f"group {i + 1}" for i in g]
            colors = {f"group {i + 1}": nw.PALETTE[i % len(nw.PALETTE)] for i in range(max(g) + 1)}
        elif color_by.startswith("most typical"):
            gen = df["genre"].to_numpy()
            gsize = pd.Series(gen[base]).value_counts()
            groups = []
            for t in terms:
                r = np.asarray(corpus.rows(nrole, t))
                r = r[base[r]]
                share = pd.Series(gen[r]).value_counts().div(gsize).dropna()
                groups.append(gname(share.idxmax()) if len(share) else "–")
            colors = {gname(g_): gcolor(g_) for g_ in corpus.genres}
        else:
            src = cat_source()
            if hasattr(src, "seek"):
                src.seek(0)
            cmap = get_categories(src) if isinstance(src, str) else core.load_categories(src)
            groups = [cmap.get(t, "unclassified") for t in terms]
            colors = dict(CAT_COLORS)

        title = (f"Foods occurring with '{focus}'" if focus != "(whole network)" else "Food network") + \
            f" — {ROLE_NAMES.get(nrole.replace('_lemma', ''), nrole)} ({len(terms)} foods, {len(edges)} links)"
        chart(nw.figure(terms, n_t, edges, pos, groups, colors, title, labels))
        if color_by.startswith("groups"):
            st.caption("Groups are found automatically from the links (foods more linked to each other than to the "
                       "rest): a starting point to interpret, not a classification.")
            members = pd.DataFrame({"group": groups, "food": terms, "n": n_t}).sort_values("n", ascending=False)
            with st.expander("Foods in each group"):
                st.dataframe(members.groupby("group", sort=False)["food"].apply(", ".join)
                             .reindex(sorted(set(groups), key=lambda x: int(x.split()[1]))),
                             width="stretch")

        a, b = st.columns([2, 3])
        with a:
            st.markdown("#### Strongest links")
            st.dataframe(edges[["food A", "food B", "together", "strength"]], width="stretch",
                         hide_index=True, height=360)
            st.download_button("⬇️ Download the links (TSV)",
                               edges[["food A", "food B", "together", "strength"]].to_csv(sep="\t", index=False)
                               .encode(), "food_network.tsv", key="dl_net")
        with b:
            st.markdown("#### Sentences with both foods")
            pair = st.selectbox("Pair", list(range(len(edges))), key="net_pair",
                                format_func=lambda i: f"{edges['food A'][i]} + {edges['food B'][i]}  "
                                                      f"({edges['together'][i]} sentences)")
            m_pair = (corpus.term_mask(edges["food A"][pair], [nrole]) &
                      corpus.term_mask(edges["food B"][pair], [nrole]) & base)
            show = [c for c in ["Book", "genre", "year", "Sentence"] if c in df.columns]
            st.dataframe(df.loc[m_pair, show].sort_values("year"), width="stretch", hide_index=True,
                         height=360, column_config={"Sentence": st.column_config.TextColumn(width="large"),
                                                    "year": st.column_config.NumberColumn(format="%d")})

# ---------------------------------------------------------------- 3. rankings
with t_rank:
    rank_cols = [col(c) for c in ["FOOD_LU", "CURE_Food_Treatment", "PR_Food_Patient", "PR_Medium",
                                  "COOKING_CREATION_Food_Material", "COOKING_CREATION_Food_Product",
                                  "CURE_Affliction", "COOKING_CREATION_LU"] if col(c)]
    rank_cols += [c for c in corpus.labels if c not in rank_cols]
    c1, c2, c3 = st.columns([2, 2, 1])
    lab = c1.selectbox("Label", rank_cols, format_func=lambda c: f"{label_name(c)} — {c}")
    split = c2.radio("Split by", ["nothing", "century", "genre", "period"], horizontal=True)
    n = c3.slider("Top N", 5, 50, 20 if split == "nothing" else 10)
    mode = st.radio("Measure", ["frequency", "characteristic terms (log-odds)"], horizontal=True, key="rank_m")
    color = label_color(lab)

    if split == "nothing":
        if mode == "frequency":
            hbar(corpus.top(lab, base, n), "sentences", color, f"{label_name(lab)} — most frequent")
        else:
            st.caption("Terms most typical of the selection (years + genres) compared with the rest of the corpus.")
            hbar(corpus.log_odds(lab, base, ~base, n), "log_odds", color, f"{label_name(lab)} — characteristic",
                 hover=("here", "reference", "books"))
    else:
        if split == "century":
            key = np.floor(corpus.year / 100) * 100
            groups = [(f"{int(c)}s", base & (key == c)) for c in sorted(set(key[base & ~np.isnan(key)]))]
        elif split == "period":
            key = corpus.bins(width)
            groups = [(f"{int(c)}–{int(c) + width - 1}", base & (key == c))
                      for c in sorted(set(key[base & ~np.isnan(key)]))]
        else:
            groups = [(gname(g), base & corpus.base_mask(genres=[g])) for g in genres]
        groups = [(name, m) for name, m in groups if m.sum() >= max(min_sents, 1)]
        if len(groups) > 12:
            st.warning(f"{len(groups)} groups: showing the first 12. Increase the period width or narrow the years.")
            groups = groups[:12]
        cols_ = st.columns(min(len(groups), 4) or 1)
        tables = {}
        for i, (name, m) in enumerate(groups):
            with cols_[i % len(cols_)]:
                c_ = gcolor(name.split(" ·")[0]) if split == "genre" else color
                if mode == "frequency":
                    t = corpus.top(lab, m, n)
                    hbar(t, "sentences", c_, f"{name} ({int(m.sum()):,} sentences)")
                    tables[name] = [f"{a} ({b} · {k})" for a, b, k in t.itertuples(index=False)]
                else:
                    t = corpus.log_odds(lab, m, base & ~m, n)
                    hbar(t, "log_odds", c_, name, hover=("here", "reference", "books"))
                    tables[name] = [f"{a} ({lo:+.1f} · {h})" for a, h, lo in t[["term", "here", "log_odds"]]
                                    .itertuples(index=False)]
        if tables:
            with st.expander("Table: term (occurrences · books)"):
                st.dataframe(pd.DataFrame({k: pd.Series(v) for k, v in tables.items()}), width="stretch")

# ---------------------------------------------------------------- 4. food x disease
with t_cure:
    ft, af = col("CURE_Food_Treatment"), col("CURE_Affliction")
    if not (ft and af):
        st.info("This needs the CURE_Food_Treatment and CURE_Affliction columns.")
    else:
        c1, c2, c3 = st.columns(3)
        nf = c1.slider("Foods (rows)", 5, 40, 15)
        na = c2.slider("Diseases (columns)", 5, 40, 12)
        norm_rows = c3.toggle("% per row", help="Each row as % of the sentences with that remedy-food")
        pick = st.multiselect("…or pick the foods", [t for t, _ in corpus.term_count[ft].most_common(3000)])
        mat = corpus.cooc(ft, af, base, nf, na, rows_terms=pick or None)
        if norm_rows:
            tot = pd.Series({t: int(base[corpus.rows(ft, t)].sum()) for t in mat.index})
            mat = (mat.div(tot.replace(0, np.nan), axis=0) * 100).round(1)
        heatmap(mat, "Food as remedy × disease (sentences" + (", % of row)" if norm_rows else ")"), "Greens",
                ".1f" if norm_rows else "d", height=140 + 28 * len(mat))
        st.markdown("#### One disease")
        dis = st.selectbox("Disease", [t for t, _ in corpus.term_count[af].most_common(3000)])
        m_d = corpus.term_mask(dis, [af]) & base
        a, b = st.columns(2)
        with a:
            hbar(corpus.top(ft, m_d, 15), "sentences", "#15803d", f"Remedies for '{dis}'")
        with b:
            lines({dis: tr(m_d)}, f"'{dis}' over time", colors={dis: "#b45309"})

# ---------------------------------------------------------------- 4a. cooking
with t_cook:
    fm, fp, cv = (col("COOKING_CREATION_Food_Material"), col("COOKING_CREATION_Food_Product"),
                  col("COOKING_CREATION_LU"))
    if not (fm and fp):
        st.info("This needs the COOKING_CREATION_Food_Material and COOKING_CREATION_Food_Product columns.")
    else:
        st.caption("Which ingredients are used to make which dishes (same sentence), in the current selection.")
        c1, c2, c3 = st.columns(3)
        nr_ = c1.slider("Ingredients (rows)", 5, 40, 15, key="cook_nr")
        nc_ = c2.slider("Products (columns)", 5, 40, 12, key="cook_nc")
        pct = c3.toggle("% per row", key="cook_pct", help="Each row as % of the sentences with that ingredient")
        pick = st.multiselect("…or pick the ingredients", [t for t, _ in corpus.term_count[fm].most_common(3000)],
                              key="cook_pick")
        mat = corpus.cooc(fm, fp, base, nr_, nc_, rows_terms=pick or None)
        if pct:
            tot = pd.Series({t: int(base[corpus.rows(fm, t)].sum()) for t in mat.index})
            mat = (mat.div(tot.replace(0, np.nan), axis=0) * 100).round(1)
        heatmap(mat, "Ingredient × product (sentences" + (", % of row)" if pct else ")"), "Oranges",
                ".1f" if pct else "d", height=140 + 28 * len(mat))

        mode_c = st.radio("Start from", ["an ingredient", "a product"], horizontal=True, key="cook_mode")
        n_c = st.slider("Number of terms", 5, 30, 12, key="cook_n")
        share_c = st.toggle("Heatmaps over time as % of the period's sentences", value=True, key="cook_share")
        if mode_c == "an ingredient":
            this, other, what = fm, fp, "ingredient"
            item = food_picker("Ingredient", "cook_ing", default="flour", voc=corpus.term_count[fm],
                               help="In brackets: sentences where the term is an ingredient.")
        else:
            this, other, what = fp, fm, "product"
            item = food_picker("Product", "cook_prod", default="pudding", voc=corpus.term_count[fp],
                               help="In brackets: sentences where the term is a product.")
        m_c = corpus.term_mask(item, [this]) & base
        k = st.columns(3)
        k[0].metric(f"Sentences as {what}", f"{int(m_c.sum()):,}")
        k[1].metric("Books", df.loc[m_c, "Book"].nunique())
        k[2].metric("Per 1000 sentences", f"{m_c.sum() / max(base.sum(), 1) * 1000:.2f}")
        if not m_c.sum():
            st.info(f"'{item}' is never a {what} in the current selection.")
        else:
            a, b = st.columns(2)
            with a:
                hbar(corpus.top(other, m_c, n_c), "sentences", label_color(other),
                     f"Made with '{item}'" if what == "ingredient" else f"Ingredients of '{item}'")
            with b:
                if cv:
                    hbar(corpus.top(cv, m_c, n_c), "sentences", label_color(cv), f"'{item}' — cooking verbs")
            mat = term_by_period(other, m_c, n_c, share_c)
            if len(mat):
                heatmap(mat.round(1), ("Products made with" if what == "ingredient" else "Ingredients of")
                        + f" '{item}' over time (" + ("% of its sentences in the period)" if share_c else "sentences)"),
                        "Oranges", ".0f", height=140 + 28 * len(mat))
            lines({f"'{item}' as {what}": tr(m_c)}, "Over time", colors={f"'{item}' as {what}": "#c2410c"})
            with st.expander("Sentences"):
                show = [c for c in ["Book", "genre", "year", "Sentence", fm, fp, cv] if c]
                sub = df.loc[m_c, show].sort_values("year")
                st.dataframe(sub, width="stretch", hide_index=True,
                             column_config={"Sentence": st.column_config.TextColumn(width="large"),
                                            "year": st.column_config.NumberColumn(format="%d")})
                st.download_button("⬇️ Download (TSV)", sub.to_csv(sep="\t", index=False).encode(),
                                   f"cooking_{item}.tsv", key="dl_cook")

# ---------------------------------------------------------------- 4b. preservation
with t_pres:
    pp, pm, pv = col("PR_Food_Patient"), col("PR_Medium"), col("PR_LU")
    if not (pp and pm):
        st.info("This needs the PR_Food_Patient and PR_Medium columns.")
    else:
        mode_p = st.radio("Start from", ["a food (PR patient)", "a medium (PR medium)", "overview"],
                          horizontal=True, key="pres_mode")
        share_p = st.toggle("Show as % of the period's sentences", value=True, key="pres_share",
                            help="Heatmaps: share of the selected food's (or medium's) preservation sentences "
                                 "in each period, instead of raw counts.")
        n_p = st.slider("Number of terms", 5, 30, 12, key="pres_n")

        if mode_p.startswith("a food"):
            pfood = food_picker("Food preserved (PR_Food_Patient)", "pres_food", default="meat",
                                voc=corpus.term_count[pp],
                                help="In brackets: sentences where the food is the PR patient.")
            m_pf = corpus.term_mask(pfood, [pp]) & base
            k = st.columns(4)
            k[0].metric("Sentences as PR patient", f"{int(m_pf.sum()):,}")
            k[1].metric("Books", df.loc[m_pf, "Book"].nunique())
            k[2].metric("…with a PR medium", f"{(m_pf & df[pm].notna().to_numpy()).sum() / max(m_pf.sum(), 1) * 100:.0f}%")
            k[3].metric("Per 1000 sentences", f"{m_pf.sum() / max(base.sum(), 1) * 1000:.2f}")
            if not m_pf.sum():
                st.info(f"'{pfood}' is never a PR patient in the current selection.")
            else:
                a, b = st.columns(2)
                with a:
                    hbar(corpus.top(pm, m_pf, n_p), "sentences", label_color(pm), f"'{pfood}' is preserved in / with…")
                with b:
                    if pv:
                        hbar(corpus.top(pv, m_pf, n_p), "sentences", label_color(pv), f"'{pfood}' — preserving verbs")
                mat = term_by_period(pm, m_pf, n_p, share_p)
                if len(mat):
                    heatmap(mat.round(1), f"PR media of '{pfood}' over time ("
                            + ("% of its PR sentences in the period)" if share_p else "sentences)"),
                            "Teal", ".0f", height=140 + 28 * len(mat))
                if pv:
                    mat = term_by_period(pv, m_pf, n_p, share_p)
                    if len(mat):
                        heatmap(mat.round(1), f"Preserving verbs of '{pfood}' over time", "Blues", ".0f",
                                height=140 + 28 * len(mat))
                a, b = st.columns(2)
                with a:
                    lines({f"'{pfood}' as PR patient": tr(m_pf)}, "Over time",
                          colors={f"'{pfood}' as PR patient": "#0f766e"})
                with b:
                    media = corpus.top(pm, m_pf, n_p)["term"].tolist()
                    gm = pd.DataFrame({gname(g): [int((m_pf & corpus.base_mask(genres=[g]))[corpus.rows(pm, t)].sum())
                                                  for t in media] for g in genres}, index=media)
                    gm = gm.loc[:, gm.sum() > 0]
                    if gm.size:
                        heatmap(gm, "PR media by genre (sentences)", "Teal", "d", height=140 + 28 * len(gm))
                with st.expander("Sentences"):
                    show = [c for c in ["Book", "genre", "year", "Sentence", pp, pm, pv] if c]
                    sub = df.loc[m_pf, show].sort_values("year")
                    st.dataframe(sub, width="stretch", hide_index=True,
                                 column_config={"Sentence": st.column_config.TextColumn(width="large"),
                                                "year": st.column_config.NumberColumn(format="%d")})
                    st.download_button("⬇️ Download (TSV)", sub.to_csv(sep="\t", index=False).encode(),
                                       f"preservation_{pfood}.tsv", key="dl_pf")

        elif mode_p.startswith("a medium"):
            med_voc = corpus.term_count[pm]
            pmed = food_picker("PR medium", "pres_med", default="salt", voc=med_voc,
                               help="In brackets: sentences where the term is a PR medium.")
            m_pm = corpus.term_mask(pmed, [pm]) & base
            k = st.columns(3)
            k[0].metric("Sentences as PR medium", f"{int(m_pm.sum()):,}")
            k[1].metric("Books", df.loc[m_pm, "Book"].nunique())
            k[2].metric("Per 1000 sentences", f"{m_pm.sum() / max(base.sum(), 1) * 1000:.2f}")
            if m_pm.sum():
                a, b = st.columns(2)
                with a:
                    hbar(corpus.top(pp, m_pm, n_p), "sentences", label_color(pp), f"Foods preserved in / with '{pmed}'")
                with b:
                    lines({pmed: tr(m_pm)}, f"'{pmed}' as PR medium over time", colors={pmed: "#0e7490"})
                mat = term_by_period(pp, m_pm, n_p, share_p)
                if len(mat):
                    heatmap(mat.round(1), f"Foods preserved with '{pmed}' over time", "Teal", ".0f",
                            height=140 + 28 * len(mat))
                if pv:
                    hbar(corpus.top(pv, m_pm, n_p), "sentences", label_color(pv), f"Preserving verbs with '{pmed}'")

        else:
            st.caption("Which foods are preserved in which media (same sentence), in the current selection.")
            mat = corpus.cooc(pp, pm, base, n_p + 3, n_p)
            heatmap(mat, "PR patient × PR medium (sentences)", "Teal", "d", height=140 + 28 * len(mat))
            a, b = st.columns(2)
            with a:
                mat = term_by_period(pm, base & df[pm].notna().to_numpy(), n_p, share_p)
                if len(mat):
                    heatmap(mat.round(1), "PR media over time" + (" (% of PR-medium sentences)" if share_p else ""),
                            "Teal", ".0f", height=140 + 28 * len(mat))
            with b:
                mat = term_by_period(pp, base & df[pp].notna().to_numpy(), n_p, share_p)
                if len(mat):
                    heatmap(mat.round(1), "Preserved foods over time" + (" (% of PR-patient sentences)" if share_p else ""),
                            "Teal", ".0f", height=140 + 28 * len(mat))

# ---------------------------------------------------------------- 5. genres
with t_gen:
    yb = corpus.base_mask(years) & corpus.cap_mask(cap)
    books = (df[yb].groupby("Book").agg(genre=("genre", "first"), year=("year", "first"),
                                        sentences=("Sentence", "size")).reset_index())
    if "title" in df.columns:
        books["title"] = books["Book"].map(df.groupby("Book")["title"].first())
    books = books[books.genre.isin(genres)]
    ov = books.groupby("genre").agg(books=("Book", "size"), sentences=("sentences", "sum"),
                                    median_sentences_per_book=("sentences", "median"),
                                    min_year=("year", "min"), max_year=("year", "max"),
                                    largest_book=("sentences", "max"))
    ov["largest_book"] = (ov["largest_book"] / ov["sentences"] * 100).round(0).astype(int).astype(str) + "%"
    ov.index = [gname(g) for g in ov.index]
    st.dataframe(ov, width="stretch")
    st.caption("Few books per genre: one long book can outweigh all the others (see "
               "'largest_book', its share of the genre's sentences).")

    books["genre_name"] = books["genre"].map(gname)
    fig = px.scatter(books, x="year", y="genre_name", size="sentences", color="genre_name",
                     color_discrete_map={gname(g): gcolor(g) for g in genres},
                     hover_data=[c for c in ["Book", "title", "sentences"] if c in books], title="Books over time")
    fig.update_layout(height=120 + 60 * len(genres), showlegend=False, margin=dict(l=0, r=0, t=40, b=0))
    chart(fig)

    comp = pd.DataFrame({gname(g): tr(corpus.base_mask(genres=[g]), base, pooled=True) for g in genres}).fillna(0)
    if relative:
        comp = comp.div(comp.sum(axis=1), axis=0) * 100
    fig = px.bar(comp, x=comp.index, y=comp.columns, title="Corpus composition by period",
                 color_discrete_map={gname(g): gcolor(g) for g in genres})
    fig.update_layout(height=360, yaxis_title="% of sentences" if relative else "sentences", xaxis_title=None,
                      legend_title=None, margin=dict(l=0, r=0, t=40, b=0))
    chart(fig)

    fs = corpus.frame_share(base).loc[[g for g in corpus.genres if g in genres]]
    fs.index = [gname(g) for g in fs.index]
    heatmap(fs, "% of the genre's sentences with at least one span of the frame", "Blues")

    st.markdown("#### Characteristic terms of each genre")
    c1, c2 = st.columns([3, 1])
    dl = c1.selectbox("Label", rank_cols, format_func=lambda c: f"{label_name(c)} — {c}", key="dist_l")
    dn = c2.slider("Top N", 5, 30, 10, key="dist_n")
    cols_ = st.columns(min(len(genres), 5))
    for i, g in enumerate(genres):
        mg = base & corpus.base_mask(genres=[g])
        with cols_[i % len(cols_)]:
            hbar(corpus.log_odds(dl, mg, base & ~mg, dn), "log_odds", gcolor(g), gname(g),
                 hover=("here", "reference", "books"))

# ---------------------------------------------------------------- 6. categories
with t_cat:
    src = cat_up if cat_up is not None else (cat_path if Path(cat_path).exists() else None)
    if src is None:
        st.info("Categories need the term → category map produced by the notebook (section 10.1, "
                "`exploration/food_categories_mapping.tsv`). Load it in the sidebar, under **Data**.")
    else:
        cat_map = get_categories(src) if isinstance(src, str) else core.load_categories(src)
        if use_lemma:
            st.caption("Note: the map was built on the normalized terms of the original (non-lemma) columns.")
        crole = st.selectbox("Role", ROLES, format_func=lambda c: ROLE_NAMES.get(c.replace("_lemma", ""), c),
                             key="cat_role")
        cmasks = core.category_masks(corpus, crole, cat_map)
        cats = st.multiselect("Categories", list(cmasks), default=list(cmasks))
        cc = {c: CAT_COLORS.get(c, "#94a3b8") for c in cats}
        if cats:
            ment = core.category_mentions(corpus, crole, cat_map, base).reindex(cats).fillna(0)
            fig = px.bar(x=ment.values[::-1], y=ment.index[::-1], orientation="h", color=ment.index[::-1],
                         color_discrete_map=cc, title="Mentions per category", text=ment.values[::-1])
            fig.update_layout(showlegend=False, height=120 + 26 * len(cats), yaxis_title=None, xaxis_title=None,
                              margin=dict(l=0, r=0, t=40, b=0))
            chart(fig)

            a, b = st.columns(2)
            with a:
                lines({c: tr(cmasks[c]) for c in cats}, "Presence over time (sentences with the category)", colors=cc)
            with b:
                per = corpus.bins(width)
                ok = base & ~np.isnan(per)
                tot = pd.Series(per[ok]).value_counts()
                keep = sorted(tot[tot >= min_sents].index)
                rows = {}
                for p in keep:
                    rows[int(p)] = core.category_mentions(corpus, crole, cat_map, ok & (per == p))
                comp = pd.DataFrame(rows).T.reindex(columns=cats).fillna(0)
                comp = comp.div(comp.sum(axis=1).replace(0, np.nan), axis=0) * 100
                if smooth > 1:
                    comp = comp.rolling(smooth, center=True, min_periods=1).mean()
                fig = px.area(comp, x=comp.index, y=comp.columns, color_discrete_map=cc,
                              title="Composition over time (% of mentions)")
                fig.update_layout(height=380, yaxis_title="%", xaxis_title=None, legend_title=None,
                                  margin=dict(l=0, r=0, t=40, b=0), legend=dict(orientation="h", y=-.2))
                chart(fig)

            gm = pd.DataFrame({gname(g): core.category_mentions(corpus, crole, cat_map,
                                                                base & corpus.base_mask(genres=[g]))
                               for g in genres}).T.reindex(columns=cats).fillna(0)
            gm = gm.div(gm.sum(axis=1).replace(0, np.nan), axis=0) * 100
            heatmap(gm, "Food mix by genre (% of the genre's mentions)", "Oranges")

            pick_c = st.selectbox("Terms of one category", cats)
            terms = [t for t, c in cat_map.items() if c == pick_c]
            t = pd.DataFrame([(t, int(base[corpus.rows(crole, t)].sum())) for t in terms],
                             columns=["term", "sentences"]).query("sentences > 0") \
                .sort_values("sentences", ascending=False).head(25)
            t["books"] = [len(np.unique(corpus.book_code[corpus.rows(crole, x)[base[corpus.rows(crole, x)]]]))
                          for x in t.term]
            hbar(t, "sentences", cc.get(pick_c, "#64748b"), f"{pick_c} — most frequent terms")

# ---------------------------------------------------------------- 7. long tail
with t_tail:
    st.caption("Most terms occur only once or a few times. Here the terms of a label are split into three "
               "zones, by their share of the occurrences (sentences) in the current selection, most frequent "
               "first: **head** (the few terms that make up most occurrences), **mid**, and **tail** (the many "
               "rare terms). Terms with fewer than the minimum number of sentences are always tail. Zones follow "
               "the sidebar filters, including the cap per book.")
    c1, c2, c3, c4 = st.columns([3, 1.3, 1.3, 1])
    lt_col = c1.selectbox("Label", rank_cols, format_func=lambda c: f"{label_name(c)} — {c}", key="lt_col")
    lt_h = c2.slider("Head: up to % of occurrences", 10, 90, 50, step=5, key="lt_h",
                     help="The most frequent terms that together make up this share of the occurrences.")
    lt_m = c3.slider("Head + mid: up to %", 15, 99, 80, step=1, key="lt_m",
                     help="Mid = the next terms, up to this share. 80% is the notebook's head/tail boundary. "
                          "If it is not above the head share, there is no mid.")
    lt_m = max(lt_m, lt_h)
    lt_min = c4.number_input("Min. sentences for head/mid", 1, 100, 5, key="lt_min")
    items_lt = lt.item_table(corpus, lt_col, base, lt_h / 100, lt_m / 100, lt_min)
    if not len(items_lt):
        st.info("This label has no terms in the current selection.")
    else:
        prof = lt.profile(items_lt)
        k = st.columns(3)
        for i, z in enumerate(lt.ZONES):
            k[i].metric(f"{z.capitalize()}: terms · % of occurrences",
                        f"{int(prof.loc[z, 'terms']):,} · {prof.loc[z, '% of occurrences']:.0f}%")
        st.dataframe(prof, width="stretch")
        st.caption("*hapax*: terms in one sentence only. *one_book_terms*: terms that occur in a single book. "
                   "*median_books*: in how many books the typical term of the zone occurs.")

        a, b = st.columns(2)
        with a:
            rk = items_lt.reset_index()
            rk["rank"] = np.arange(1, len(rk) + 1)
            fig = px.scatter(rk, x="rank", y="sentences", color="zone", log_x=True, log_y=True,
                             color_discrete_map=lt.ZONE_COLORS, hover_data=["term", "books"],
                             title="Rank × frequency (log–log): the tail is the long flat end")
            fig.update_traces(marker=dict(size=4))
            fig.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0), legend_title=None)
            chart(fig)
        with b:
            sc = items_lt.reset_index()
            sc["books (jittered)"] = sc["books"] + np.random.default_rng(1).uniform(-.3, .3, len(sc))
            fig = px.scatter(sc, x="sentences", y="books (jittered)", color="zone", log_x=True,
                             color_discrete_map=lt.ZONE_COLORS,
                             hover_data=["term", "books", "main_book", "main_book_share"],
                             title="Frequency × books: shared rarities (rare, many books) vs one-book terms")
            fig.update_traces(marker=dict(size=4, opacity=.6))
            fig.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0), legend_title=None)
            chart(fig)

        a, b = st.columns(2)
        with a:
            per = corpus.bins(width)
            okp = base & ~np.isnan(per)
            tot = pd.Series(per[okp]).value_counts()
            keep_p = set(tot[tot >= max(min_sents, 1)].index.astype(int))
            zs = lt.zone_shares(corpus, lt_col, base, items_lt, "period", width)
            zs = zs[zs.index.isin(keep_p)]
            if len(zs):
                fig = px.area(zs, x=zs.index, y=lt.ZONES, color_discrete_map=lt.ZONE_COLORS,
                              title="Zones over time (% of the label's occurrences)")
                fig.update_layout(height=360, yaxis_title="%", xaxis_title=f"period (start, {width} years)",
                                  legend_title=None, margin=dict(l=0, r=0, t=40, b=0))
                chart(fig)
        with b:
            zg = lt.zone_shares(corpus, lt_col, base, items_lt, "genre")
            zg.index = [gname(g) for g in zg.index]
            fig = px.bar(zg, x=zg.index, y=lt.ZONES, color_discrete_map=lt.ZONE_COLORS,
                         title="Zones by genre (% of the label's occurrences)")
            fig.update_layout(height=360, yaxis_title="%", xaxis_title=None, legend_title=None,
                              margin=dict(l=0, r=0, t=40, b=0))
            chart(fig)
        st.caption("The zones are fixed on the whole selection: a period or genre with a larger tail share uses "
                   "more terms that are rare overall. With few books per period, check the books in the tables below.")

        st.markdown("#### Terms of each zone")
        f1, f2, f3 = st.columns([1, 1, 2])
        lt_sort = f1.selectbox("Sort by", ["sentences", "books", "dispersion", "first_year", "main_book_share"],
                               key="lt_sort")
        lt_kind = f2.selectbox("Show", ["all", "shared rarities (≥ 3 books)", "one-book terms", "hapax"],
                               key="lt_kind")
        lt_grep = f3.text_input("Filter terms (regex)", "", key="lt_grep")
        ztabs = st.tabs([f"{z.capitalize()} ({int(prof.loc[z, 'terms']):,})" for z in lt.ZONES])
        for z, zt in zip(lt.ZONES, ztabs):
            with zt:
                sub = items_lt[items_lt["zone"] == z]
                if lt_kind.startswith("shared"):
                    sub = sub[sub["books"] >= 3]
                elif lt_kind == "one-book terms":
                    sub = sub[sub["main_book_share"] >= 1]
                elif lt_kind == "hapax":
                    sub = sub[sub["hapax"]]
                if lt_grep:
                    sub = sub[sub.index.to_series().str.contains(lt_grep, case=False, regex=True, na=False)]
                sub = sub.sort_values(lt_sort, ascending=lt_sort == "first_year")
                st.caption(f"{len(sub):,} terms")
                st.dataframe(sub.head(2000), width="stretch",
                             column_config={"first_year": st.column_config.NumberColumn(format="%d"),
                                            "last_year": st.column_config.NumberColumn(format="%d")})
                st.download_button("⬇️ Download (TSV)", sub.to_csv(sep="\t").encode(),
                                   f"longtail_{z}_{lt_col}.tsv", key=f"dl_lt_{z}")

        base_food = col("FOOD_LU")
        if lt_col == base_food:
            st.markdown("#### Rare in general, common in a role")
            st.caption("Terms that are tail (or absent) as generic food mentions, but head or mid in a specific "
                       "role: what the corpus rarely names in passing but uses often for something.")
            role_cols = {ROLE_NAMES[r.replace("_lemma", "")]: r for r in ROLES if r != base_food}
            if col("PR_Medium"):
                role_cols["preserving medium"] = col("PR_Medium")
            jumps = lt.role_jumps(corpus, base_food, role_cols, base, lt_h / 100, lt_m / 100, lt_min)
            if len(jumps):
                st.dataframe(jumps, width="stretch", hide_index=True)
                st.download_button("⬇️ Download (TSV)", jumps.to_csv(sep="\t", index=False).encode(),
                                   "longtail_role_jumps.tsv", key="dl_lt_jumps")
            else:
                st.caption("*None in the current selection.*")

        st.markdown("#### Sentences of a term")
        p1, p2 = st.columns([1, 3])
        lt_tz = p1.radio("Zone", lt.ZONES, index=2, horizontal=True, key="lt_tz")
        opts = items_lt[items_lt["zone"] == lt_tz].sort_values("sentences", ascending=lt_tz == "tail")
        if not len(opts):
            st.caption("*No terms in this zone.*")
        else:
            lt_term = p2.selectbox("Term", opts.index.tolist()[:5000], key="lt_term",
                                   format_func=lambda t: f"{t}  ({int(items_lt.loc[t, 'sentences'])} sentences, "
                                                         f"{int(items_lt.loc[t, 'books'])} books)",
                                   help="Tail: rarest first. Head and mid: most frequent first. Type to search.")
            m_t = np.zeros(corpus.n, dtype=bool)
            m_t[corpus.rows(lt_col, lt_term)] = True
            m_t &= base
            show = [c for c in ["Book", "title", "genre", "year", "SentenceBefore", "Sentence", "SentenceAfter", lt_col]
                    if c in df.columns]
            st.dataframe(df.loc[m_t, show].sort_values("year"), width="stretch", hide_index=True,
                         column_config={"Sentence": st.column_config.TextColumn(width="large"),
                                        "year": st.column_config.NumberColumn(format="%d")})
