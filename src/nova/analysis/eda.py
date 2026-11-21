"""Exploratory analysis on every cleaned product outside the frozen test set.

Figures go to results/figures/eda/, numbers to results/tables/eda_*.csv.
"""
import json

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nova.analysis import style
from nova.config import CLEAN, DATA, FIGURES, SPLIT, TABLES
from nova.rules.agreement import OUT as REPLICA
from nova.rules.off_nova import load_markers

OUT = FIGURES / "eda"
OUT.mkdir(parents=True, exist_ok=True)


def connect():
    con = duckdb.connect()
    con.execute("SET memory_limit = '2500MB'; SET threads TO 8;")
    con.execute(f"""CREATE VIEW p AS SELECT c.* FROM '{CLEAN}' c
                    ANTI JOIN (SELECT code FROM '{SPLIT}' WHERE split = 'test') t USING (code)""")
    return con


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def class_prior(con):
    d = con.sql("SELECT nova_group g, count(*) n FROM p GROUP BY 1 ORDER BY 1").df()
    d["share"] = d.n / d.n.sum()
    fig, ax = plt.subplots(figsize=(6, 2.2))
    y = np.arange(len(d))
    ax.barh(y, d.share, color=[style.NOVA_COLORS[g] for g in d.g], height=0.62)
    for i, (share, n) in enumerate(zip(d.share, d.n)):
        ax.text(share + 0.008, i, f"{share:.1%}  ({n:,})", va="center", color=style.INK_2)
    ax.set_yticks(y, d.g.astype(str))
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_ylabel("NOVA group")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Class prior, {d.n.sum():,} products (test set excluded)")
    save(fig, "class_prior")
    return d


def coverage(con):
    d = con.sql("""
    SELECT nova_group g,
      avg((ingredients_text IS NOT NULL)::int)                         AS "ingredient list",
      avg((coalesce(len(categories_tags), 0) > 0)::int)                AS "category",
      avg((energy_kcal_100g IS NOT NULL)::int)                         AS "energy value",
      avg((sugars_100g IS NOT NULL AND salt_100g IS NOT NULL)::int)    AS "sugar and salt",
      avg((coalesce(additives_n, 0) > 0)::int)                         AS "≥1 additive",
      avg((coalesce(len(brands_tags), 0) > 0)::int)                    AS "brand",
      avg((coalesce(len(labels_tags), 0) > 0)::int)                    AS "any label (organic, …)"
    FROM p GROUP BY 1 ORDER BY 1""").df().set_index("g")
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    im = ax.imshow(d.to_numpy(), cmap=style.SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(d.shape[1]), d.columns, rotation=20, ha="right")
    ax.set_yticks(range(4), [f"NOVA {g}" for g in d.index])
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            v = d.iat[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.55 else style.INK)
    ax.grid(False)
    ax.set_title("Share of products carrying each kind of information")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, format=plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    save(fig, "information_coverage")
    return d


def nutrients(con):
    cols = ["sugars_100g", "fat_100g", "saturated_fat_100g", "salt_100g", "fiber_100g", "proteins_100g"]
    d = con.sql(f"SELECT nova_group g, {', '.join(cols)} FROM p USING SAMPLE 200000 ROWS (reservoir, 42)").df()
    fig, axes = plt.subplots(2, 3, figsize=(8, 4.6), sharey=True)
    for ax, c in zip(axes.flat, cols):
        for g in (1, 2, 3, 4):
            x = np.sort(d.loc[d.g == g, c].dropna().to_numpy())
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=style.NOVA_COLORS[g], lw=1.8)
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlim(0, 100)
        ax.set_title(c.removesuffix("_100g").replace("_", " ") + " (g/100 g)", fontsize=9.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("share of products ≤ x")
    style.nova_legend(axes[0, 2], loc="lower right", fontsize=8)
    fig.suptitle("Nutrient distributions by NOVA group (ECDF, log-scaled above 1 g)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "nutrient_ecdf")
    summary = d.groupby("g")[cols].median().round(2)
    summary.to_csv(TABLES / "eda_nutrient_medians.csv")
    return summary


def counts(con):
    d = con.sql("""SELECT nova_group g, coalesce(additives_n, 0) additives, ingredients_n ingredients
                   FROM p WHERE ingredients_text IS NOT NULL""").df()
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
    for ax, c, cap in zip(axes, ("additives", "ingredients"), (12, 30)):
        for g in (1, 2, 3, 4):
            v = d.loc[d.g == g, c].clip(upper=cap)
            share = v.value_counts(normalize=True).sort_index()
            ax.plot(share.index, share.values, color=style.NOVA_COLORS[g], lw=1.8, marker="o", ms=3)
        ticks = list(range(0, cap + 1, cap // 6))
        ax.set_xticks(ticks, [str(t) for t in ticks[:-1]] + [f"{cap}+"])
        ax.set_xlabel(f"number of {c}")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].set_title("Additives per product")
    axes[1].set_title("Ingredients per product")
    axes[0].set_ylabel("share of products")
    style.nova_legend(axes[1], loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, "count_distributions")


def marker_set(kind):
    """NOVA-4 markers OFF checks against this tag list. An E-number that also appears as an
    ingredient tag counts only through additives_tags, so it is not an ingredient marker."""
    m = load_markers()
    out = {k.split("/", 1)[1] for k, g in m["config"].items() if k.startswith(kind + "/") and g == 4}
    return out | {t for t, g in m["taxonomy"].get(kind, {}).items() if g == 4}


def tag_stats(con, column, min_n=500):
    """P(NOVA 4 | tag) for every tag on at least min_n products, and how the tag relates to the rules.

    with_marker is the share of products with the tag on which the rule replica finds some NOVA-4
    marker. Child tags of a marker sit near 1, because OFF tag lists include every parent.
    """
    d = con.sql(f"""
    WITH t AS (SELECT code, nova_group, unnest(list_distinct({column})) tag FROM p)
    SELECT tag, count(*) n, avg((t.nova_group = 4)::int) p4, avg((r.replica = 4)::int) with_marker
    FROM t JOIN '{REPLICA}' r USING (code)
    GROUP BY tag HAVING count(*) >= {min_n}""").df()
    kind = column.removesuffix("_tags")
    d["relation"] = np.select([d.tag.isin(marker_set(kind)), d.with_marker >= 0.995],
                              ["OFF marker", "co-occurs with a marker"], "not a marker")
    return d.sort_values(["p4", "n"], ascending=False)


RELATION_COLORS = {"OFF marker": style.NOVA_COLORS[4], "co-occurs with a marker": style.NOVA_COLORS[2],
                   "not a marker": "#c3c2b7"}


def lift_chart(con):
    tables = {c: tag_stats(con, c) for c in ("additives_tags", "ingredients_tags")}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (c, d) in zip(axes, tables.items()):
        for rel in ("not a marker", "co-occurs with a marker", "OFF marker"):
            q = d[d.relation == rel]
            ax.scatter(q.n, q.p4, s=14, color=RELATION_COLORS[rel], label=f"{rel} ({len(q)})",
                       edgecolor="white", linewidth=0.5, zorder=3 if rel != "not a marker" else 2)
        ax.set_xscale("log")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.set_xlabel("products carrying the tag (log)")
        ax.set_title(c.removesuffix("_tags").capitalize() + f" on ≥500 products ({len(d)})")
        ax.legend(loc="lower left", fontsize=8)
        d.to_csv(TABLES / f"eda_tag_nova4_{c.removesuffix('_tags')}.csv", index=False)
    axes[0].set_ylabel("share that are NOVA 4")
    fig.suptitle("Marker tags are NOVA 4 by rule; every other tag is only a probabilistic hint",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "nova4_by_tag")
    return tables


def over_time(con):
    d = con.sql("""SELECT year(to_timestamp(created_t)) y, nova_group g, count(*) n FROM p
                   WHERE created_t IS NOT NULL GROUP BY 1, 2""").df()
    t = d.pivot(index="y", columns="g", values="n").fillna(0)
    t = t[t.sum(axis=1) >= 1000]
    share = t.div(t.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(7.5, 3))
    bottom = np.zeros(len(share))
    for g in (1, 2, 3, 4):
        ax.bar(share.index, share[g], bottom=bottom, color=style.NOVA_COLORS[g], width=0.8,
               edgecolor="white", linewidth=1)
        bottom += share[g].to_numpy()
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("year the product was added to Open Food Facts")
    ax.set_title("NOVA mix by year added")
    style.nova_legend(ax, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    save(fig, "nova_by_year")
    t.to_csv(TABLES / "eda_nova_by_year.csv")
    return share


def countries(con, top=10):
    d = con.sql(f"""
    WITH c AS (SELECT * FROM (SELECT nova_group g, unnest(countries_tags) country FROM p) WHERE country <> 'en:world'),
         topc AS (SELECT country FROM c GROUP BY 1 ORDER BY count(*) DESC LIMIT {top})
    SELECT country, g, count(*) n FROM c WHERE country IN (SELECT country FROM topc) GROUP BY 1, 2""").df()
    t = d.pivot(index="country", columns="g", values="n").fillna(0)
    t = t.loc[t.sum(axis=1).sort_values(ascending=False).index]
    share = t.div(t.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    left = np.zeros(len(share))
    labels = [c.removeprefix("en:").replace("-", " ") for c in share.index]
    for g in (1, 2, 3, 4):
        ax.barh(labels, share[g], left=left, color=style.NOVA_COLORS[g], height=0.7, edgecolor="white", linewidth=1)
        left += share[g].to_numpy()
    for i, n in enumerate(t.sum(axis=1)):
        ax.text(1.01, i, f"{int(n):,}", va="center", fontsize=8, color=style.INK_2)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.set_title(f"NOVA mix in the {top} best-covered countries (product count at right)")
    style.nova_legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, fontsize=8)
    save(fig, "nova_by_country")
    t.to_csv(TABLES / "eda_nova_by_country.csv")
    return share


def decided_by(con):
    """Which information source supplies the markers that set each label, per the rule replica."""
    d = con.sql(f"""
    SELECT r.nova_group g,
           avg(list_contains(deciding_sources, 'additives')::int) additives,
           avg((list_contains(deciding_sources, 'ingredients')
                OR list_contains(deciding_sources, 'ingredients_processing'))::int) ingredients,
           avg(list_contains(deciding_sources, 'categories')::int) categories,
           avg((len(list_filter(deciding_sources, lambda x: x <> 'ingredients_processing')) = 1)::int) single_source,
           count(*) n
    FROM '{REPLICA}' r SEMI JOIN p USING (code) WHERE r.nova_group > 1 GROUP BY 1 ORDER BY 1""").df()
    d.round(4).to_csv(TABLES / "eda_decided_by.csv", index=False)
    sources = ["additives", "ingredients", "categories"]
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    x, w = np.arange(len(sources)), 0.26
    for k, g in enumerate(d.g):
        vals = d.loc[d.g == g, sources].to_numpy().ravel()
        bars = ax.bar(x + (k - 1) * w, vals, w - 0.02, color=style.NOVA_COLORS[g], label=f"NOVA {g}")
        for b, v in zip(bars, vals):
            if v >= 0.01:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.0%}", ha="center", fontsize=7.5,
                        color=style.INK_2)
    ax.set_xticks(x, sources)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("share of products")
    ax.set_title("Source of the markers that set the label (NOVA 1 has none)")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "decided_by_source")
    return d


def funnel(con, cleaning, split):
    rows = []
    dump = DATA / "food.parquet"
    if dump.exists():
        rows.append(("Open Food Facts products", con.execute(
            f"SELECT sum(row_group_num_rows) FROM (SELECT DISTINCT row_group_id, row_group_num_rows "
            f"FROM parquet_metadata('{dump}'))").fetchall()[0][0]))
    rows += [("with a NOVA label 1-4", cleaning["raw_rows"]),
             ("one row per barcode", cleaning["after_code_dedup"]),
             ("near-duplicates removed (cleaned pool)", cleaning["rows"]),
             ("working set, sampled by recipe group", split["working_rows"]),
             ("train", split["rows_by_split"]["train"]),
             ("test (frozen)", split["rows_by_split"]["test"])]
    d = pd.DataFrame(rows, columns=["stage", "products"])
    d.to_csv(TABLES / "eda_funnel.csv", index=False)
    return d


def replica_table():
    rep = json.loads((TABLES / "replica_agreement.json").read_text())
    conf = pd.DataFrame(rep["confusion_label_by_replica"]).fillna(0).astype(int).T.sort_index()
    conf.index.name = "replica"
    conf = conf.T.sort_index()
    conf.index.name = "label"
    conf = conf.rename(columns={"0": "no group"})
    conf.to_csv(TABLES / "eda_replica_confusion.csv")
    return conf


def main():
    style.apply()
    con = connect()
    prior = class_prior(con)
    cov = coverage(con)
    cov.round(4).to_csv(TABLES / "eda_information_coverage.csv")
    print(prior.to_string(index=False), "\n", cov.round(3).to_string())
    print(nutrients(con).to_string())
    counts(con)
    for c, d in lift_chart(con).items():
        print(c, d.groupby("relation").p4.describe().round(3).to_string())
        print(d[d.relation == "not a marker"].head(12).to_string(index=False))
    over_time(con)
    countries(con)
    print(decided_by(con).to_string(index=False))
    cleaning = json.loads((TABLES / "cleaning_log.json").read_text())
    split = json.loads((TABLES / "split_summary.json").read_text())
    print(funnel(con, cleaning, split).to_string(index=False))
    print(replica_table().to_string())


if __name__ == "__main__":
    main()
