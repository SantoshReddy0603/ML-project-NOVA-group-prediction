"""Feature matrix shared by training, analysis and the app.

Five information groups, which the ablation switches on and off:
  N  nutrition per 100 g (+ ratios, missingness flags)
  A  additives (count, E-number multi-hot, functional classes)
  I  ingredients (counts, canonical ingredient multi-hot, processing flags, text SVD)
  C  category (OFF category hierarchy, food groups)
  M  metadata (countries, labels, packaging, brand frequency, product-name SVD)

Everything learned from data (vocabularies, TF-IDF, SVD, brand counts) is fitted on
training rows only. Columns produced by the NOVA computation never enter here.
"""
import re

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from nova.config import LEAKY_TAG_PREFIXES, SEED

GROUPS = ("N", "A", "I", "C", "M")
NUTR = ["energy_kcal_100g", "fat_100g", "saturated_fat_100g", "carbohydrates_100g",
        "sugars_100g", "fiber_100g", "proteins_100g", "salt_100g"]
E_CLASSES = [  # by E-number hundreds, the EU numbering scheme
    ("colour", 100, 199), ("preservative", 200, 299), ("antioxidant_acidity", 300, 399),
    ("thickener_emulsifier", 400, 499), ("acidity_anticaking", 500, 599),
    ("flavour_enhancer", 600, 699), ("glazing_gas", 900, 949), ("sweetener", 950, 969),
    ("misc_900", 970, 999), ("modified_starch_other", 1000, 1999),
]
PROCESSING = ["en:hydrolysed", "en:hydrogenated", "en:partially-hydrogenated",
              "en:fully-hydrogenated", "en:modified", "en:textured", "en:processed-with-alkali"]
LIST_COLS = ["additives_tags", "ingredients_tags", "ingredients_ordered", "ingredients_processing",
             "ingredients_analysis_tags", "categories_tags", "food_groups_tags",
             "countries_tags", "labels_tags", "packaging_tags", "brands_tags"]


def as_list(x):
    if x is None or x is pd.NA or (isinstance(x, float) and np.isnan(x)):
        return []
    if isinstance(x, str):
        return [x]
    return list(x)


def e_number(tag):
    m = re.match(r"en:e(\d{3,4})", tag)
    return int(m.group(1)) if m else None


def is_leaky(tag):
    t = str(tag).lower()
    return t.startswith(LEAKY_TAG_PREFIXES) or ":nova-" in t


def first_k(ordered, k):
    return ordered if k is None else ordered[:k]


class Vocab:
    def __init__(self, prefix, top):
        self.prefix, self.top = prefix, top

    def fit(self, lists, min_count=20):
        counts = pd.Series([t for l in lists for t in l if not is_leaky(t)]).value_counts()
        counts = counts[counts >= min_count].head(self.top)
        self.index = {t: i for i, t in enumerate(counts.index)}
        return self

    def transform(self, lists):
        rows, cols = [], []
        for r, l in enumerate(lists):
            for t in set(l):
                j = self.index.get(t)
                if j is not None:
                    rows.append(r)
                    cols.append(j)
        data = np.ones(len(rows), dtype=np.float32)
        return sp.csr_matrix((data, (rows, cols)), shape=(len(lists), len(self.index)))

    @property
    def names(self):
        return [f"{self.prefix}={t}" for t in self.index]


class FeatureBuilder:
    def __init__(self, n_additives=300, n_ingredients=1500, n_categories=400,
                 n_countries=40, n_labels=60, n_packaging=60, text_dims=64, name_dims=32):
        self.vocabs = {
            "additives_tags": Vocab("add", n_additives),
            "ingredients_tags": Vocab("ing", n_ingredients),
            "ingredients_analysis_tags": Vocab("ana", 30),
            "categories_tags": Vocab("cat", n_categories),
            "food_groups_tags": Vocab("fg", 60),
            "countries_tags": Vocab("ctry", n_countries),
            "labels_tags": Vocab("lab", n_labels),
            "packaging_tags": Vocab("pack", n_packaging),
        }
        self.text_dims, self.name_dims = text_dims, name_dims

    @staticmethod
    def prepare(df):
        df = df.copy()
        for c in LIST_COLS:
            if c in df:
                df[c] = df[c].map(as_list)
            else:
                df[c] = [[] for _ in range(len(df))]
        for c in NUTR + ["additives_n", "ingredients_n", "ingredients_from_palm_oil_n",
                         "unknown_ingredients_n", "known_ingredients_n"]:
            df[c] = pd.to_numeric(df.get(c), errors="coerce")
        for c in ("ingredients_text", "product_name"):
            df[c] = df.get(c, pd.Series([""] * len(df), index=df.index)).fillna("").astype(str)
        return df

    def fit(self, df):
        df = self.prepare(df)
        for col, v in self.vocabs.items():
            v.fit(df[col])
        self.brand_counts = pd.Series([b[0] for b in df["brands_tags"] if b]).value_counts()
        self.text_tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=50_000,
                                          sublinear_tf=True, dtype=np.float32)
        self.text_svd = TruncatedSVD(self.text_dims, random_state=SEED)
        self.text_svd.fit(self.text_tfidf.fit_transform(df["ingredients_text"]))
        self.name_tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=20_000,
                                          sublinear_tf=True, dtype=np.float32)
        self.name_svd = TruncatedSVD(self.name_dims, random_state=SEED)
        self.name_svd.fit(self.name_tfidf.fit_transform(df["product_name"]))
        return self

    def _nutrition(self, df):
        x = df[NUTR].astype(np.float32)
        out = {c.removesuffix("_100g"): x[c] for c in NUTR}
        eps = 1e-3
        out["sugar_share_of_carbs"] = x["sugars_100g"] / (x["carbohydrates_100g"] + eps)
        out["satfat_share_of_fat"] = x["saturated_fat_100g"] / (x["fat_100g"] + eps)
        out["protein_per_100kcal"] = 100 * x["proteins_100g"] / (x["energy_kcal_100g"] + eps)
        out["fiber_per_100kcal"] = 100 * x["fiber_100g"] / (x["energy_kcal_100g"] + eps)
        out["n_nutrients_present"] = x.notna().sum(axis=1).astype(np.float32)
        for c in NUTR:
            out[f"missing_{c.removesuffix('_100g')}"] = x[c].isna().astype(np.float32)
        n = pd.DataFrame(out)
        return sp.csr_matrix(n.to_numpy(np.float32)), list(n.columns)

    def _additives(self, df):
        tags = df["additives_tags"]
        dense = {"additives_n": df["additives_n"].fillna(tags.map(len)).astype(np.float32)}
        nums = tags.map(lambda l: [e for e in map(e_number, l) if e is not None])
        for name, lo, hi in E_CLASSES:
            dense[f"n_{name}"] = nums.map(lambda l: sum(lo <= e <= hi for e in l)).astype(np.float32)
        d = pd.DataFrame(dense)
        v = self.vocabs["additives_tags"]
        return sp.hstack([sp.csr_matrix(d.to_numpy(np.float32)), v.transform(tags)]), list(d.columns) + v.names

    def _ingredients(self, df, depth=None):
        if depth is None:
            tags = df["ingredients_tags"]
            n = df["ingredients_n"].fillna(df["ingredients_ordered"].map(len))
            text = df["ingredients_text"]
            proc = df["ingredients_processing"]
        else:
            tags = df["ingredients_ordered"].map(lambda l: first_k(l, depth))
            n = tags.map(len)
            text = None
            proc = pd.Series([[] for _ in range(len(df))], index=df.index)
        dense = {
            "ingredients_n": n.astype(np.float32),
            "unknown_share": (df["unknown_ingredients_n"] / df["ingredients_n"].replace(0, np.nan)).astype(np.float32),
            "palm_oil_n": df["ingredients_from_palm_oil_n"].astype(np.float32),
            "has_ingredients_text": (df["ingredients_text"].str.len() > 0).astype(np.float32),
        }
        procs = proc.map(lambda l: {p for x in l for p in str(x).split(",")})
        for p in PROCESSING:
            dense[f"proc_{p[3:]}"] = procs.map(lambda s, p=p: p in s).astype(np.float32)
        d = pd.DataFrame(dense)
        if depth is not None:
            d[["unknown_share", "palm_oil_n", "has_ingredients_text"]] = np.nan
        blocks = [sp.csr_matrix(d.to_numpy(np.float32)),
                  self.vocabs["ingredients_tags"].transform(tags),
                  self.vocabs["ingredients_analysis_tags"].transform(df["ingredients_analysis_tags"])]
        names = list(d.columns) + self.vocabs["ingredients_tags"].names + self.vocabs["ingredients_analysis_tags"].names
        svd_names = [f"ingtext_svd{i}" for i in range(self.text_dims)]
        if text is not None:
            blocks.append(sp.csr_matrix(self.text_svd.transform(self.text_tfidf.transform(text)).astype(np.float32)))
        else:
            blocks.append(sp.csr_matrix((len(df), self.text_dims), dtype=np.float32))
        return sp.hstack(blocks), names + svd_names

    def _category(self, df):
        a, b = self.vocabs["categories_tags"], self.vocabs["food_groups_tags"]
        dense = pd.DataFrame({"n_categories": df["categories_tags"].map(len).astype(np.float32)})
        m = sp.hstack([sp.csr_matrix(dense.to_numpy()), a.transform(df["categories_tags"]),
                       b.transform(df["food_groups_tags"])])
        return m, ["n_categories"] + a.names + b.names

    def _metadata(self, df):
        brand = df["brands_tags"].map(lambda l: l[0] if l else None)
        freq = brand.map(self.brand_counts).fillna(0).astype(np.float32)
        dense = pd.DataFrame({"brand_log_count": np.log1p(freq), "has_brand": brand.notna().astype(np.float32)})
        name = self.name_svd.transform(self.name_tfidf.transform(df["product_name"])).astype(np.float32)
        vs = [self.vocabs[c] for c in ("countries_tags", "labels_tags", "packaging_tags")]
        m = sp.hstack([sp.csr_matrix(dense.to_numpy()), sp.csr_matrix(name)]
                      + [v.transform(df[c]) for v, c in zip(vs, ("countries_tags", "labels_tags", "packaging_tags"))])
        names = list(dense.columns) + [f"name_svd{i}" for i in range(self.name_dims)] + [n for v in vs for n in v.names]
        return m, names

    def transform(self, df, groups=GROUPS, depth=None):
        df = self.prepare(df)
        parts = {"N": lambda: self._nutrition(df), "A": lambda: self._additives(df),
                 "I": lambda: self._ingredients(df, depth), "C": lambda: self._category(df),
                 "M": lambda: self._metadata(df)}
        mats, names, group_of = [], [], []
        for g in GROUPS:
            if g in groups:
                m, n = parts[g]()
                mats.append(m)
                names += n
                group_of += [g] * len(n)
        X = sp.hstack(mats, format="csr", dtype=np.float32)
        return X, names, np.array(group_of)

    def save(self, path):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path):
        return joblib.load(path)


def featurize(product, builder, groups=GROUPS):
    """One product (a dict shaped like a cleaned row) -> a 1-row feature matrix."""
    X, names, _ = builder.transform(pd.DataFrame([product]), groups)
    return X, names
