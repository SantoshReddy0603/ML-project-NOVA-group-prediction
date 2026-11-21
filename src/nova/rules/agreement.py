"""Run the OFF rule replica over every cleaned product.

Writes, per product: the replica's group (ungated and with OFF's abstention rules),
the abstention reason, and the markers that set the group. The marker detail feeds
the label-provenance part of the error analysis; it is never used as a model feature.
"""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from nova.config import CLEAN, DATA, TABLES
from nova.rules.off_nova import OffNova

OUT = DATA / "replica.parquet"
COLS = ["code", "categories_tags", "ingredients_tags", "additives_tags", "ingredients_processing",
        "ingredients_text", "ingredients_n", "unknown_ingredients_n",
        "data_quality_warnings_tags", "data_quality_info_tags", "nova_group"]


def run(path=CLEAN, out=OUT, batch_size=100_000):
    rule = OffNova()
    parts = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size, columns=COLS):
        df = batch.to_pandas()
        rows = []
        for p in df.drop(columns=["code", "nova_group"]).to_dict("records"):
            raw = rule.assign(p, gate=False)
            gated = rule.assign(p)
            top = raw.markers.get(raw.group, []) if raw.group else []
            rows.append((raw.group or 0, gated.group or 0, gated.reason,
                         len(top), sorted({t for t, _ in top}), [f"{t}/{i}" for t, i in top]))
        r = pd.DataFrame(rows, columns=["replica", "replica_gated", "abstain_reason",
                                        "n_deciding_markers", "deciding_sources", "deciding_markers"])
        r.insert(0, "code", df["code"].to_numpy())
        r.insert(1, "nova_group", df["nova_group"].to_numpy())
        parts.append(r)
    res = pd.concat(parts, ignore_index=True)
    res.to_parquet(out, index=False)
    return res


def summarise(res):
    y, rep, gated = res["nova_group"].to_numpy(), res["replica"].to_numpy(), res["replica_gated"].to_numpy()
    assigned = gated > 0
    disagree = res[rep != y]
    s = {
        "products": len(res),
        "agreement_ungated": round(float((rep == y).mean()), 5),
        "abstain_rate_gated": round(float((~assigned).mean()), 5),
        "agreement_gated_where_assigned": round(float((gated[assigned] == y[assigned]).mean()), 5),
        "abstain_reasons": res.loc[~assigned, "abstain_reason"].value_counts().to_dict(),
        "confusion_label_by_replica": pd.crosstab(res["nova_group"], res["replica"]).to_dict(),
        "single_marker_share_of_nova4": round(float((res.loc[res.replica == 4, "n_deciding_markers"] == 1).mean()), 4),
        "disagreements": len(disagree),
        "top_disagreement_pairs": {f"label {a} / replica {b}": n for (a, b), n in
                                   disagree.groupby(["nova_group", "replica"]).size()
                                           .sort_values(ascending=False).head(10).items()},
    }
    return json.loads(json.dumps(s, default=lambda o: int(o) if isinstance(o, np.integer) else str(o)))


if __name__ == "__main__":
    import sys
    res = pd.read_parquet(OUT) if "--summary-only" in sys.argv and OUT.exists() else run()
    summary = summarise(res)
    (TABLES / "replica_agreement.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
