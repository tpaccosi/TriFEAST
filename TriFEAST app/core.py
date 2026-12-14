"""Data loading and analysis functions for the Food Explorer app.

Same logic as food_genre_exploration_real.ipynb, rewritten around an inverted index
(term -> sentence rows) so that every query in the app is fast.
"""
from collections import Counter, defaultdict
from pathlib import Path
import re

import numpy as np
import pandas as pd

from normalization import items, norm

MIN_YEAR, MAX_YEAR = 1400, 2030

GENRE_NAMES = {"REC": "Recipe books", "HOU": "Household management", "PR": "Preservation",
               "MED": "Medicine", "TRAV": "Travel"}
GENRE_COLORS = {"REC": "#be123c", "HOU": "#b45309", "PR": "#0f766e", "MED": "#15803d", "TRAV": "#4338ca"}

# label -> (readable name, colour)
LABEL_INFO = {
    "FOOD_LU":                        ("Foods (mentions)",          "#be123c"),
    "CURE_Food_Treatment":            ("Food as treatment",         "#15803d"),
    "PR_Food_Patient":                ("Food preserved",            "#0f766e"),
    "PR_Medium":                      ("Preserving medium",         "#0e7490"),
    "PR_LU":                          ("Preserving verbs",          "#0f766e"),
    "COOKING_CREATION_Food_Material": ("Cooking material",          "#1d4ed8"),
    "COOKING_CREATION_Food_Product":  ("Cooking product",           "#4338ca"),
    "COOKING_CREATION_LU":            ("Cooking verbs",             "#6d28d9"),
    "CURE_Affliction":                ("Diseases",                  "#b45309"),
    "CURE_Body_Part":                 ("Body parts",                "#92400e"),
    "CURE_Patient":                   ("Patients",                  "#a16207"),
    "CURE_LU":                        ("Cure verbs",                "#166534"),
    "DESCR_Positive":                 ("Positive descriptors",      "#16a34a"),
    "DESCR_Negative":                 ("Negative descriptors",      "#dc2626"),
    "DESCR_Neutral":                  ("Neutral descriptors",       "#7c3aed"),
    "FOOD_Unit":                      ("Units",                     "#64748b"),
    "FOOD_Count":                     ("Quantities",                "#64748b"),
    "FOOD_Constituent_Part":          ("Food parts",                "#9f1239"),
}

# books with fewer sentences than this (in a period or genre) are left out of the book average
MIN_BOOK_SENTS = 20

FOOD_ROLES = ["FOOD_LU", "CURE_Food_Treatment", "PR_Food_Patient",
              "COOKING_CREATION_Food_Material", "COOKING_CREATION_Food_Product"]
ROLE_NAMES = {"FOOD_LU": "mentioned", "CURE_Food_Treatment": "remedy", "PR_Food_Patient": "preserved",
              "COOKING_CREATION_Food_Material": "ingredient", "COOKING_CREATION_Food_Product": "product"}
ROLE_COLORS = {"FOOD_LU": "#be123c", "CURE_Food_Treatment": "#15803d", "PR_Food_Patient": "#0f766e",
               "COOKING_CREATION_Food_Material": "#1d4ed8", "COOKING_CREATION_Food_Product": "#4338ca"}

ASSOC = ["DESCR_Positive", "DESCR_Negative", "DESCR_Neutral", "COOKING_CREATION_LU", "PR_LU",
         "PR_Medium", "CURE_Affliction", "FOOD_LU"]

NON_LABEL = {"Book", "SentenceBefore", "Sentence", "SentenceAfter", "year", "period", "book_id",
             "genre", "title"}

CAT_COLORS = {
    "Dishes & preparations": "#7c2d12", "Dairy & eggs": "#ca8a04", "Fish & seafood": "#0369a1",
    "Meat & poultry": "#b91c1c", "Legumes, nuts & seeds": "#a16207", "Herbs & spices": "#4d7c0f",
    "Vegetables": "#15803d", "Cereals & baked goods": "#d97706", "Fruit": "#db2777", "Sugars & sweets": "#c026d3",
    "Fats & oils": "#eab308", "Seasonings & condiments": "#0891b2", "Water": "#38bdf8", "Beverages": "#7c3aed",
    "Medicinal preparations": "#0f766e", "Other foods": "#64748b", "Other plants": "#84cc16",
    "Other animals": "#78716c"}
CAT_EXCLUDE = {"Unclassified", "Non-food / noise"}


def gname(g):
    return f"{g} · {GENRE_NAMES.get(g, g)}"


def gcolor(g):
    return GENRE_COLORS.get(g, "#64748b")


def label_name(col):
    base = col[:-6] if col.endswith("_lemma") else col
    name = LABEL_INFO.get(base, (base, None))[0]
    return name + (" (lemma)" if col.endswith("_lemma") else "")


def label_color(col):
    base = col[:-6] if col.endswith("_lemma") else col
    return LABEL_INFO.get(base, (None, "#64748b"))[1]


# ---------------------------------------------------------------- loading

def _book_id(b):
    m = re.search(r"book\d+", str(b), flags=re.I)
    return m.group(0).lower() if m else str(b)


def load_frame(data, metadata=None):
    """data / metadata: path or file-like (TSV). Returns the sentence table with year, genre, title."""
    df = pd.read_csv(data, sep="\t", low_memory=False, on_bad_lines="skip")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df.loc[~df["year"].between(MIN_YEAR, MAX_YEAR), "year"] = np.nan
    df["book_id"] = df["Book"].map(_book_id)
    if "genre" not in df.columns:
        genre = pd.Series(np.nan, index=df.index, dtype=object)
        if metadata is not None:
            meta = pd.read_csv(metadata, sep="\t", dtype=str)
            meta = meta.dropna(subset=["ID"]).assign(ID=lambda m: m["ID"].str.strip().str.lower()).set_index("ID")
            if "genre" in meta:
                genre = df["book_id"].map(meta["genre"].str.strip())
            if "title" in meta:
                df["title"] = df["book_id"].map(meta["title"].str.strip())
        from_name = df["Book"].astype(str).str.extract(r"_([A-Z]{2,5})$")[0]   # e.g. book16__MED
        df["genre"] = genre.fillna(from_name)
    df["genre"] = df["genre"].fillna("?")
    return df.reset_index(drop=True)


def label_columns(df):
    """annotation columns (skips the sentence text columns such as Sentence_norm)."""
    return [c for c in df.columns if c not in NON_LABEL and not c.startswith(("Sentence", "SentenceBefore",
                                                                                "SentenceAfter"))]


class Corpus:
    """Sentence table + an inverted index per label: term -> sorted array of row numbers."""

    def __init__(self, df, labels):
        self.df = df
        self.n = len(df)
        self.labels = labels
        self.year = df["year"].to_numpy(dtype=float)
        genres = df["genre"].astype(str)
        present = list(genres.unique())
        self.genres = [g for g in GENRE_NAMES if g in present] + sorted(set(present) - set(GENRE_NAMES))
        self.genre_code = genres.map({g: i for i, g in enumerate(self.genres)}).to_numpy()
        books = df["Book"].astype(str)
        self.book_names = list(books.unique())
        self.book_code = books.map({b: i for i, b in enumerate(self.book_names)}).to_numpy()
        # random but fixed order of the sentences inside each book: the per-book cap keeps the first N,
        # so the same sentences are kept every time (seed 0) and smaller caps are subsets of larger ones
        rnd = np.random.default_rng(0).random(self.n)
        self.rank_in_book = (pd.Series(rnd).groupby(self.book_code).rank(method="first") - 1).to_numpy()
        self.index = {}       # label -> {term: np.array(rows)}
        self.term_count = {}  # label -> Counter(term -> sentences)
        for col in labels:
            idx = defaultdict(list)
            for i, cell in enumerate(df[col].to_numpy()):
                if isinstance(cell, str) and cell:
                    for t in set(items(cell)):
                        idx[t].append(i)
            self.index[col] = {t: np.asarray(v, dtype=np.int64) for t, v in idx.items()}
            self.term_count[col] = Counter({t: len(v) for t, v in idx.items()})
        # food vocabulary: all terms of the food roles, with total sentences
        voc = Counter()
        for c in FOOD_ROLES:
            if c in self.term_count:
                voc.update(self.term_count[c])
            elif c + "_lemma" in self.term_count:
                voc.update(self.term_count[c + "_lemma"])
        self.food_vocab = voc

    # ------------------------------------------------------------ masks
    def base_mask(self, years=None, genres=None, include_undated=False):
        m = np.ones(self.n, dtype=bool)
        if years is not None:
            lo, hi = years
            inside = (self.year >= lo) & (self.year <= hi)
            m &= inside | (np.isnan(self.year) & include_undated)
        if genres is not None:
            codes = [self.genres.index(g) for g in genres if g in self.genres]
            m &= np.isin(self.genre_code, codes)
        return m

    def cap_mask(self, cap=None):
        """at most `cap` sentences per book (a fixed random sample); None or 0 = no cap."""
        if not cap:
            return np.ones(self.n, dtype=bool)
        return self.rank_in_book < cap

    def rows(self, col, term):
        return self.index.get(col, {}).get(term, np.empty(0, dtype=np.int64))

    def term_mask(self, term, cols):
        term = norm(term)
        m = np.zeros(self.n, dtype=bool)
        for c in cols:
            m[self.rows(c, term)] = True
        return m

    # ------------------------------------------------------------ counts
    def top(self, col, mask, n=20, exclude=None):
        """most frequent terms of `col` in the sentences of `mask` (sentences, books)."""
        c, books = Counter(), defaultdict(set)
        if mask.all():
            c = self.term_count[col].copy()
            if exclude:
                c.pop(exclude, None)
            terms = [t for t, _ in c.most_common(n)]
        else:
            for t, r in self.index[col].items():
                k = int(mask[r].sum())
                if k:
                    c[t] = k
            if exclude:
                c.pop(exclude, None)
            terms = [t for t, _ in c.most_common(n)]
        rows = []
        for t in terms:
            r = self.index[col][t]
            r = r[mask[r]]
            rows.append((t, int(c[t]), len(np.unique(self.book_code[r]))))
        return pd.DataFrame(rows, columns=["term", "sentences", "books"])

    def log_odds(self, col, mask, ref_mask, n=15, min_count=5, min_books=2, alpha=.5, exclude=None):
        """terms of `col` most typical of `mask` compared with `ref_mask` (smoothed log-odds ratio)."""
        a, b, nb_ = {}, {}, {}
        for t, r in self.index[col].items():
            ka = int(mask[r].sum())
            if ka:
                a[t] = ka
                b[t] = int(ref_mask[r].sum())
                nb_[t] = len(np.unique(self.book_code[r[mask[r]]]))
        if exclude:
            a.pop(exclude, None)
        na = sum(a.values()) or 1
        nb = sum(int(ref_mask[r].sum()) for r in self.index[col].values()) or 1
        need = min(min_books, max(1, len(np.unique(self.book_code[mask]))))
        out = []
        for t, ka in a.items():
            if ka < min_count or nb_[t] < need:
                continue
            kb = b[t]
            lo = np.log((ka + alpha) / (na - ka + alpha)) - np.log((kb + alpha) / (nb - kb + alpha))
            out.append((t, ka, kb, nb_[t], lo))
        return (pd.DataFrame(out, columns=["term", "here", "reference", "books", "log_odds"])
                .sort_values("log_odds", ascending=False).head(n).reset_index(drop=True))

    # ------------------------------------------------------------ time
    def bins(self, width):
        return np.floor(self.year / width) * width

    def trend(self, mask, base, width, relative=True, min_sents=30, smooth=1, books_equal=False,
              min_books=1, min_book_sents=MIN_BOOK_SENTS):
        """sentences of `mask` per period (within `base`), optionally per 1000 sentences of the period.

        books_equal: per 1000 sentences computed for each book and then averaged over the books of the period,
                     so that every book weighs the same (books with fewer than `min_book_sents` sentences in the
                     period are left out of the average: their rates are too noisy).
        min_books:   periods with fewer books are dropped (as `min_sents` does for sentences).
        The result carries, in .attrs["books"], the number of books with at least one sentence of `mask`
        in each period, and in .attrs["books_total"] the number of books of the period."""
        per = self.bins(width)
        ok = base & ~np.isnan(per)
        tab = pd.DataFrame({"per": per[ok], "book": self.book_code[ok], "hit": mask[ok]})
        tot = tab.groupby("per").size()
        nbooks = tab.groupby("per")["book"].nunique()
        keep = tot[(tot >= min_sents) & (nbooks >= max(min_books, 1))].index.sort_values()
        tab = tab[tab["per"].isin(keep)]
        if books_equal and relative:
            pb = tab.groupby(["per", "book"])["hit"].agg(["sum", "size"])
            pb = pb[pb["size"] >= min_book_sents]
            k = (pb["sum"] / pb["size"] * 1000).groupby(level="per").mean().reindex(keep).astype(float)
        else:
            k = tab.groupby("per")["hit"].sum().reindex(keep, fill_value=0).astype(float)
            if relative:
                k = k / tot.reindex(keep) * 1000
        if smooth > 1:
            k = k.rolling(smooth, center=True, min_periods=1).mean()
        hit_books = tab[tab["hit"]].groupby("per")["book"].nunique().reindex(keep, fill_value=0)
        k.index = k.index.astype(int)
        k.attrs["books"] = dict(zip(k.index, hit_books.astype(int)))
        k.attrs["books_total"] = dict(zip(k.index, nbooks.reindex(keep).astype(int)))
        return k

    def per_genre(self, mask, base, relative=True, books_equal=False, min_book_sents=MIN_BOOK_SENTS):
        """sentences of `mask` per genre (per 1000 sentences of the genre, or averaged over its books)."""
        if books_equal and relative:
            tab = pd.DataFrame({"g": self.genre_code[base], "book": self.book_code[base], "hit": mask[base]})
            pb = tab.groupby(["g", "book"])["hit"].agg(["sum", "size"])
            pb = pb[pb["size"] >= min_book_sents]
            k = (pb["sum"] / pb["size"] * 1000).groupby(level="g").mean()
            return pd.Series(k.reindex(range(len(self.genres))).to_numpy(), index=self.genres)
        tot = np.bincount(self.genre_code[base], minlength=len(self.genres)).astype(float)
        k = np.bincount(self.genre_code[base & mask], minlength=len(self.genres)).astype(float)
        if relative:
            k = np.divide(k, tot, out=np.full_like(k, np.nan), where=tot > 0) * 1000
        return pd.Series(k, index=self.genres)

    # ------------------------------------------------------------ co-occurrence
    def cooc(self, col_a, col_b, mask, n_a=15, n_b=12, rows_terms=None):
        a_terms = rows_terms or self.top(col_a, mask, n_a)["term"].tolist()
        b_terms = self.top(col_b, mask, n_b)["term"].tolist()
        mat = np.zeros((len(a_terms), len(b_terms)), dtype=int)
        bmasks = []
        for t in b_terms:
            m = np.zeros(self.n, dtype=bool)
            m[self.rows(col_b, t)] = True
            bmasks.append(m & mask)
        for i, ta in enumerate(a_terms):
            r = self.rows(col_a, ta)
            for j, bm in enumerate(bmasks):
                mat[i, j] = int(bm[r].sum())
        return pd.DataFrame(mat, index=a_terms, columns=b_terms)

    def frame_share(self, base):
        """% of each genre's sentences with at least one span of each frame."""
        prefixes = ["FOOD_", "COOKING_CREATION_", "CURE_", "PR_", "DESCR_"]
        out = {}
        for p in prefixes:
            cols = [c for c in self.labels if c.startswith(p) and not c.endswith("_lemma")] or \
                   [c for c in self.labels if c.startswith(p)]
            if not cols:
                continue
            has = self.df[cols].notna().any(axis=1).to_numpy()
            out[p.rstrip("_")] = self.per_genre(has, base) / 10
        return pd.DataFrame(out)


# ---------------------------------------------------------------- categories

def load_categories(path):
    """mapping exported by the notebook (exploration/food_categories_mapping.tsv): term -> category."""
    m = pd.read_csv(path, sep="\t", dtype=str)
    term_col = "term" if "term" in m.columns else m.columns[0]
    return dict(zip(m[term_col].astype(str), m["category"].astype(str)))


def category_masks(corpus, col, cat_map):
    """category -> boolean mask of the sentences with at least one food of that category in `col`."""
    out = {}
    for t, r in corpus.index.get(col, {}).items():
        c = cat_map.get(t)
        if not c or c in CAT_EXCLUDE:
            continue
        if c not in out:
            out[c] = np.zeros(corpus.n, dtype=bool)
        out[c][r] = True
    order = [c for c in CAT_COLORS if c in out] + sorted(set(out) - set(CAT_COLORS))
    return {c: out[c] for c in order}


def category_mentions(corpus, col, cat_map, mask):
    """category -> food mentions (distinct terms per sentence) inside `mask`."""
    c = Counter()
    for t, r in corpus.index.get(col, {}).items():
        cat = cat_map.get(t)
        if cat and cat not in CAT_EXCLUDE:
            c[cat] += int(mask[r].sum())
    return pd.Series(c, dtype=float)
