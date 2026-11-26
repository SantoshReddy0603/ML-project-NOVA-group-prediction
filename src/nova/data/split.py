"""Freeze the working set, the train/test split and the CV folds.

The working set is a uniform sample of recipe groups, so the natural class prior is
kept and test metrics mean what they say.

Fold assignment works on groups: each group gets the label held by most of its
products, groups are shuffled, and within each label they are dealt round-robin
to folds. Groups never straddle folds, and because almost every group is a single
product the class mix per fold matches the overall mix. (sklearn's
StratifiedGroupKFold gives the same guarantee but is far too slow for 250k groups.)
Fold 0 of five is the test set; the rest are split again into five CV folds.
"""
import json
import sys

import numpy as np
import pandas as pd

from nova.config import CLEAN, SEED, SPLIT, TABLES

WORKING_ROWS = 300_000


def group_folds(df, n_folds, rng):
    label = df.groupby("group_id")["nova_group"].agg(lambda s: s.value_counts().index[0])
    order = rng.permutation(len(label))
    label = label.iloc[order]
    fold = label.groupby(label).cumcount() % n_folds
    return df["group_id"].map(fold).to_numpy()


def main(working_rows=WORKING_ROWS):
    df = pd.read_parquet(CLEAN, columns=["code", "group_id", "nova_group"])
    rng = np.random.default_rng(SEED)

    groups = df["group_id"].unique().to_numpy(dtype=object)
    groups = groups[rng.permutation(len(groups))]
    sizes = df.groupby("group_id").size().reindex(groups)
    keep = set(sizes.index[sizes.cumsum() <= working_rows])
    work = df[df["group_id"].isin(keep)].reset_index(drop=True)

    outer = group_folds(work, 5, rng)
    work["split"] = np.where(outer == 0, "test", "train")
    work["fold"] = -1
    tr = work["split"] == "train"
    work.loc[tr, "fold"] = group_folds(work[tr], 5, rng)

    leak = set(work.loc[tr, "group_id"]) & set(work.loc[~tr, "group_id"])
    assert not leak, f"{len(leak)} groups in both train and test"
    assert work.groupby("group_id")["fold"].nunique().max() == 1

    work[["code", "group_id", "split", "fold"]].to_parquet(SPLIT, index=False)
    prior = lambda s: {int(k): round(float(v), 4) for k, v in s.value_counts(normalize=True).sort_index().items()}
    summary = {
        "working_rows": len(work),
        "working_groups": int(work["group_id"].nunique()),
        "pool_rows": len(df),
        "rows_by_split": work["split"].value_counts().to_dict(),
        "prior_pool": prior(df["nova_group"]),
        "prior_by_split": {s: prior(g["nova_group"]) for s, g in work.groupby("split")},
        "rows_by_fold": {int(k): int(v) for k, v in work.loc[tr, "fold"].value_counts().sort_index().items()},
    }
    (TABLES / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else WORKING_ROWS)
